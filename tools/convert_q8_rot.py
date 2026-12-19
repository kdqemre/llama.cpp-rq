#!/usr/bin/env python3
"""Convert BF16/F16 GGUF tensors to the rotated-Q8 (Q8R) model profile.

Selected 2-D F16/BF16 tensors (by default all of them, including token_embd and
output) are stored as RQ8 tensor type: byte-identical Q8_0 blocks whose rows
are rotated with the RQ4 H32/sign transform:
    w_rot = H32 @ diag(signs) @ w
The tensor type carries the rotation semantics per tensor (no model-level flag),
so RQ8 can be mixed with Q8_0/BF16/F16 tensors and selected per layer with
--include/--exclude.  An RQ-enabled runtime rotates activations into the same
basis inside MUL_MAT and applies the inverse transform in GET_ROWS.  The
legacy Q8_0 + ``rq.q8_rot=true`` profile remains available via --legacy-q8r.
With ``--cov`` the quantiser also refines Q8_0 codes
against per-32-group activation covariances (rqcov dense format from the
phase26/phase44 collector):

    min_q (d*q - w_rot)^T H_shrunk (d*q - w_rot)
    H_shrunk = (1-beta) H_rot + beta * mean(diag(H_rot)) * I

A bounded, strictly monotone coordinate descent (<= --max-flips integer code
changes per 32-block) improves output-weighted error while keeping the fp16
block scale fixed.  The final GGUF is 100% Q8_0-block compatible; only the
rotation is new.
"""
import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path

# Match the HF converter: prefer the in-tree gguf-py package unless disabled.
if os.environ.get('NO_LOCAL_GGUF') is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'gguf-py'))

import numpy as np
import gguf
from gguf.constants import GGMLQuantizationType, LlamaFileType

DEFAULT_SIGNS = np.array([
    -1, 1, 1, -1, -1, 1, -1, 1,
    -1, 1, -1, 1, 1, 1, 1, 1,
    1, 1, -1, -1, -1, -1, 1, 1,
    1, -1, -1, -1, 1, 1, 1, -1,
], dtype=np.float32)


def hadamard32():
    H = np.eye(32, dtype=np.float32)
    h = 1
    while h < 32:
        for i in range(0, 32, 2 * h):
            for j in range(h):
                a = H[i + j].copy()
                b = H[i + j + h].copy()
                H[i + j] = a + b
                H[i + j + h] = a - b
        h *= 2
    return (H / np.float32(np.sqrt(32.0))).astype(np.float32)


H32 = hadamard32()


def get_signs():
    env = None
    try:
        import os
        env = os.environ.get('RQ4_SIGNS')
    except Exception:
        pass
    if env is not None:
        if len(env) == 32 and all(c in '+-' for c in env):
            return np.array([1.0 if c == '+' else -1.0 for c in env], dtype=np.float32)
        raise SystemExit('RQ4_SIGNS must be exactly 32 chars of + / -')
    return DEFAULT_SIGNS


SIGNS = get_signs()
RMAT = (H32 * SIGNS[None, :]).astype(np.float32)  # R x = H (S x)


def load_cov_rot(path):
    out = {}
    if not path:
        return out
    f = open(path, 'rb')
    magic = f.read(8)
    if magic[:6] != b'RQCOV1':
        raise SystemExit(f'unexpected rqcov magic: {magic!r}')
    mode = magic[6:7]
    if mode != b'D':
        raise SystemExit('only dense RQCOV1D covariance files are supported')
    ns = struct.unpack('<I', f.read(4))[0]
    for _ in range(ns):
        nl = struct.unpack('<I', f.read(4))[0]
        name = f.read(nl).decode()
        K = struct.unpack('<q', f.read(8))[0]
        _ntok = struct.unpack('<Q', f.read(8))[0]
        _rms = struct.unpack('<f', f.read(4))[0]
        ng = K // 32
        ut = np.frombuffer(f.read(ng * 528 * 4), dtype=np.float32).reshape(ng, 528)
        f.seek(ng * 32 * 4 + ng * 32 * 4 + ng * 4 + 128 * K * 2, 1)
        M = np.zeros((ng, 32, 32), dtype=np.float32)
        for i in range(32):
            for j in range(i, 32):
                idx = i * 32 - i * (i - 1) // 2 + (j - i)
                v = ut[:, idx]
                M[:, i, j] = v
                if i != j:
                    M[:, j, i] = v
        Hrot = np.einsum('ai,gij,bj->gab', RMAT, M, RMAT, optimize=True).astype(np.float32)
        out[name] = Hrot
    f.close()
    return out


def pack_q8(d16, q):
    nrows, nb = d16.shape
    dbytes = d16.astype('<f2').view(np.uint8).reshape(nrows, nb, 2)
    qbytes = q.astype(np.int8).view(np.uint8)
    out = np.empty((nrows, nb, 34), dtype=np.uint8)
    out[:, :, 0:2] = dbytes
    out[:, :, 2:34] = qbytes
    return out.reshape(nrows, nb * 34)


def quantize_standard(wr):
    nrows, nb, _ = wr.shape
    flat = wr.reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    d = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    d16 = d.astype(np.float16)
    df = d16.astype(np.float32)
    inv = np.where(df > 0, 1.0 / df, 0.0).astype(np.float32)
    q = np.clip(np.rint(flat * inv[:, None]), -127, 127).astype(np.int8)
    return pack_q8(d16.reshape(nrows, nb), q.reshape(nrows, nb, 32))


def optimize_weights_gpu(wr, Hrot, beta, maxflips, passes, device):
    import torch
    N, ng, _ = wr.shape
    if N * ng == 0:
        return np.ones((N, ng), dtype=np.float16), np.zeros((N, ng, 32), dtype=np.int8), 0, 0
    wt = torch.from_numpy(wr).to(device=device, dtype=torch.float32)
    Ho = torch.from_numpy(Hrot).to(device=device, dtype=torch.float32)
    tr = Ho.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    eye = torch.eye(32, device=device, dtype=torch.float32).unsqueeze(0)
    Ho = Ho * (1.0 - beta) + (beta * tr)[:, None, None] * eye
    amax = wt.abs().amax(dim=-1)
    d = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax)).to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round(wt / d.unsqueeze(-1)), -127.0, 127.0)
    flips = torch.zeros((N, ng), dtype=torch.int16, device=device)
    inf = torch.full((), float('inf'), device=device, dtype=torch.float32)
    for _p in range(passes):
        e = d.unsqueeze(-1) * q - wt
        g = torch.bmm(e.permute(1, 0, 2).contiguous(), Ho).permute(1, 0, 2)
        for j in range(32):
            gj = g[:, :, j]
            Hjj = Ho[:, j, j].unsqueeze(0)
            s2h = d * d * Hjj
            dL_pos = 2.0 * d * gj + s2h
            dL_neg = -2.0 * d * gj + s2h
            qj = q[:, :, j]
            dpos = torch.where(qj < 127.0, dL_pos, inf)
            dneg = torch.where(qj > -127.0, dL_neg, inf)
            use_pos = dpos <= dneg
            dL = torch.where(use_pos, dpos, dneg)
            delta = torch.where(use_pos, 1.0, -1.0)
            valid = (dL < -1e-12) & (flips < maxflips)
            if valid.any():
                delta = torch.where(valid, delta, 0.0)
                q[:, :, j] += delta
                flips += valid.to(flips.dtype)
                g += (delta * d).unsqueeze(-1) * Ho[:, j, :].unsqueeze(0)
    q_cpu = torch.clamp(q, -127.0, 127.0).round().to(torch.int8).cpu().numpy()
    d_cpu = d.to(torch.float16).cpu().numpy()
    return d_cpu, q_cpu, int((flips > 0).sum().item()), int(flips.sum().item())


def main():
    global SIGNS, RMAT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--cov', default=None, help='dense RQCOV1D covariance file for covariance-aware rounding')
    ap.add_argument('--beta', type=float, default=0.5, help='isotropic shrinkage fraction in [0,1]')
    ap.add_argument('--max-flips', type=int, default=3, help='max integer code flips per 32-block')
    ap.add_argument('--passes', type=int, default=2, help='coordinate-descent passes')
    ap.add_argument('--device', default=None, help='torch device (default: cuda if available else cpu)')
    ap.add_argument('--include', action='append', default=[], metavar='REGEX',
                    help='convert only tensor names matching this regex (repeatable)')
    ap.add_argument('--exclude', action='append', default=[], metavar='REGEX',
                    help='preserve tensor names matching this regex (repeatable)')
    ap.add_argument('--legacy-q8r', action='store_true',
                    help='emit legacy Q8_0 blocks + rq.q8_rot=true instead of native RQ8 tensor type')
    args = ap.parse_args()

    include_re = [re.compile(p) for p in args.include]
    exclude_re = [re.compile(p) for p in args.exclude]

    def tensor_selected(name):
        if include_re and not any(r.search(name) for r in include_re):
            return False
        if any(r.search(name) for r in exclude_re):
            return False
        return True

    reader = gguf.GGUFReader(args.input)

    for field in reader.fields.values():
        if field.name == 'split.count':
            try:
                if int(field.contents()) > 1:
                    raise SystemExit('split GGUF inputs are not supported; merge shards before conversion')
            except SystemExit:
                raise
            except Exception:
                pass

    input_signs = None
    input_q8_rot = False
    for field in reader.fields.values():
        if field.name == 'rq.signs.rq4':
            try:
                pat = field.contents()
            except Exception:
                pat = None
            if not isinstance(pat, str) or len(pat) != 32 or any(c not in '+-' for c in pat):
                raise SystemExit('invalid rq.signs.rq4 metadata in input')
            input_signs = np.array([1.0 if c == '+' else -1.0 for c in pat], dtype=np.float32)
        elif field.name == 'rq.q8_rot':
            try:
                input_q8_rot = bool(field.contents())
            except Exception:
                input_q8_rot = False

    env_signs = os.environ.get('RQ4_SIGNS')
    signs = get_signs()
    if env_signs is not None:
        if input_signs is not None and not np.array_equal(signs, input_signs):
            raise SystemExit('RQ4_SIGNS conflicts with input rq.signs.rq4 metadata')
    elif input_signs is not None:
        signs = input_signs
    SIGNS = signs
    RMAT = (H32 * SIGNS[None, :]).astype(np.float32)

    cov = load_cov_rot(args.cov) if args.cov else {}
    if args.cov:
        import torch
        device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        print(f'loaded cov streams={len(cov)} device={device}', flush=True)
    else:
        device = None

    arch = reader.fields['general.architecture'].contents()
    writer = gguf.GGUFWriter(args.output, arch=arch, endianess=reader.endianess)
    if reader.alignment != 32:
        writer.add_custom_alignment(int(reader.alignment))
    out_type = GGMLQuantizationType.Q8_0 if args.legacy_q8r else GGMLQuantizationType.RQ8
    orig_file_type = None
    for field in reader.fields.values():
        if field.name == 'general.file_type':
            try:
                orig_file_type = int(field.contents())
            except Exception:
                orig_file_type = None
            continue
        if field.name in ('general.architecture', 'rq.q8_rot', 'rq.signs.rq4', 'general.alignment') or field.name.startswith('GGUF.') or field.name.startswith('split.'):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vt, sub_type=st)

    payloads = []
    converted = 0
    cov_used = 0
    flipped_blocks = 0
    total_flips = 0
    unselected_2d_16 = False
    unselected_2d_non_rq8 = False
    for t in reader.tensors:
        raw = t.data
        selected = tensor_selected(t.name)
        if len(t.shape) == 2 and t.tensor_type.name != 'RQ8' and not (selected and t.tensor_type.name in ('BF16', 'F16')):
            unselected_2d_non_rq8 = True
            if not selected and t.tensor_type.name in ('BF16', 'F16'):
                unselected_2d_16 = True
        if selected and t.tensor_type.name in ('Q8_0', 'RQ8') and len(t.shape) == 2:
            raise SystemExit(f'input already contains {t.tensor_type.name} tensor {t.name}; convert selected tensors from BF16/F16 instead')
        eligible = selected and t.tensor_type.name in ('BF16', 'F16') and len(t.shape) == 2
        if eligible:
            nrows = int(raw.shape[0])
            k = int(raw.shape[1]) // 2 if t.tensor_type.name == 'BF16' else int(raw.shape[1])
            if k % 32 != 0:
                raise SystemExit(f'tensor {t.name} row size {k} is not a multiple of 32')
            if t.tensor_type.name == 'BF16':
                words = np.asarray(raw).view(np.uint16)
                W = ((words.astype(np.uint32) << 16).view(np.float32)).reshape(nrows, k)
            else:
                W = np.asarray(raw, dtype=np.float32).reshape(nrows, k)
            nb = k // 32
            wb = W.reshape(nrows, nb, 32) * SIGNS[None, None, :]
            wr = np.einsum('ji,ngi->ngj', H32, wb, optimize=True)
            if t.name in cov and cov[t.name].shape[0] == nb:
                d16, q, fb, fl = optimize_weights_gpu(wr, cov[t.name], args.beta, args.max_flips, args.passes, device)
                out = pack_q8(d16, q)
                cov_used += 1
                flipped_blocks += fb
                total_flips += fl
            else:
                out = quantize_standard(wr)
            payloads.append((t.name, out_type, out.shape, np.dtype(np.uint8), out.reshape(-1)))
            converted += 1
            if converted % 32 == 0:
                print(f'converted {converted} tensors cov_used={cov_used} flipped_blocks={flipped_blocks} flips={total_flips}', flush=True)
            continue
        payloads.append((t.name, int(t.tensor_type), raw.shape, raw.dtype, raw.reshape(-1)))

    if args.include and converted == 0:
        raise SystemExit('--include did not match any eligible BF16/F16 2D tensor')
    if args.legacy_q8r:
        writer.add_bool('rq.q8_rot', True)
        if orig_file_type is not None:
            writer.add_uint32('general.file_type', orig_file_type)
    else:
        if input_q8_rot and any(int(p[1]) == int(GGMLQuantizationType.Q8_0) for p in payloads):
            writer.add_bool('rq.q8_rot', True)
        writer.add_uint32('general.file_type',
                          int(LlamaFileType.MOSTLY_RQ8) if (converted > 0 and not unselected_2d_16 and not unselected_2d_non_rq8)
                          else (orig_file_type if orig_file_type is not None else int(LlamaFileType.MOSTLY_BF16)))
    if input_signs is not None or not np.array_equal(SIGNS, DEFAULT_SIGNS):
        pat = ''.join('+' if v > 0 else '-' for v in SIGNS)
        writer.add_key_value('rq.signs.rq4', pat, gguf.GGUFValueType.STRING)

    for name, typ, shape, dtype, data in payloads:
        writer.add_tensor_info(name, shape, dtype, data.nbytes, raw_dtype=typ)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, _, _, _, data in payloads:
        writer.write_tensor_data(data)
    writer.close()
    print(json.dumps({
        'out': args.output,
        'format': 'legacy_q8r' if args.legacy_q8r else 'rq8',
        'out_type': int(out_type),
        'include': args.include,
        'exclude': args.exclude,
        'converted': converted,
        'cov_used': cov_used,
        'beta': args.beta if args.cov else None,
        'max_flips': args.max_flips if args.cov else None,
        'flipped_blocks': flipped_blocks,
        'flips': total_flips,
        'bytes': int(sum(p[4].nbytes for p in payloads)),
    }, indent=2))


if __name__ == '__main__':
    main()
