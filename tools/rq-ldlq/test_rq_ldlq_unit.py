#!/usr/bin/env python3
"""Self-contained unit tests for the rq-ldlq Col-1 optimizer (all 7 RQ types).

Tested per format:
  1. codec unpack -> pack round-trip (0 changed bytes),
  2. C dequantize_row_rq* vs Python dequant (max abs < 1e-5),
  3. identity CLI (0 changed bytes + parity PASS),
  4. lazy-128 vs pure per-column Col-1 (0 differing bytes),
  5. 2x2 d_refit row-level monotonicity (0 increasing rows).
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import rq_series_codec as rc
import rq_multi_codec as old
import col_ldlq_rq as col

FORMATS = {
    'rq2': 'RQ2_K_L',
    'rq3': 'RQ3_K_L',
    'rq3p16': 'RQ3P16_K_L',
    'rq4': 'RQ4_K_L',
    'rqfp4': 'RQFP4',
    'rq6': 'RQ6_K_L',
    'rq8': 'RQ8',
}


def run_quantize(quantize_bin, source, out, preset, work):
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = str(Path(quantize_bin).resolve().parent)
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['TMPDIR'] = str(work / 'tmp')
    (work / 'tmp').mkdir(parents=True, exist_ok=True)
    cmd = [str(quantize_bin), str(source), str(out), preset, '4']
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f'llama-quantize failed for {preset} rc={p.returncode}\n{p.stdout[-2000:]}')


def make_synthetic_hessian(hdir, name, K, seed=1234):
    hdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    d = np.linspace(0.5, 2.0, K).astype(np.float64)
    v = rng.normal(size=K).astype(np.float64)
    H = np.diag(d) + 0.01 * np.outer(v, v)
    H = (H + H.T) * 0.5
    H32 = H.astype('<f4')
    assert np.array_equal(H32, H32.T)
    fn = 'h.f32'
    H32.tofile(hdir / fn)
    (hdir / 'metadata.tsv').write_text(f'{name}\t{K}\t1\t{fn}\n')
    return H32.astype(np.float64)


def decode_rot(fmt, raw, N, K):
    return rc.dequant_rotated(fmt, raw).reshape(N, K).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--llama-quantize', required=True)
    ap.add_argument('--ggml-lib', required=True)
    ap.add_argument('--blockfit-lib', required=True)
    ap.add_argument('--work', default='')
    ap.add_argument('--keep-work', action='store_true')
    ap.add_argument('--report', default='')
    a = ap.parse_args()

    source = Path(a.source)
    quantize_bin = Path(a.llama_quantize).resolve()
    ggml_lib = Path(a.ggml_lib).resolve()
    blockfit_lib = Path(a.blockfit_lib).resolve()
    assert source.is_file(), source
    assert quantize_bin.is_file(), quantize_bin
    assert ggml_lib.is_file(), ggml_lib
    assert blockfit_lib.is_file(), blockfit_lib
    os.environ['TQ_GGML_BASE_SO'] = str(ggml_lib)
    os.environ['RQ_BLOCKFIT_SO'] = str(blockfit_lib)

    if a.work:
        work = Path(a.work).resolve()
    else:
        work = Path(tempfile.mkdtemp(prefix='rq_ldlq_unit_'))
    work.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if col.torch.cuda.is_available() else 'cpu'
    dev = col.torch.device(device)
    results = {}
    t_all = time.time()
    try:
        src_r = rc.gguf.GGUFReader(str(source))
        smap = {rc.tn(t): t for t in src_r.tensors}
        for fmt, preset in FORMATS.items():
            t0 = time.time()
            spec = rc.get_spec(fmt)
            base = work / f'base_{preset}.gguf'
            print(f'[{fmt}] quantizing {preset} ...', flush=True)
            run_quantize(quantize_bin, source, base, preset, work)
            br = rc.gguf.GGUFReader(str(base))
            bmap = {rc.tn(t): t for t in br.tensors}
            cands = []
            for t in br.tensors:
                if t.tensor_type != spec['type_enum']:
                    continue
                name = rc.tn(t)
                ls = rc.logical_shape(t.shape)
                if name.startswith('token_embd') or not name.startswith('blk.') or len(ls) != 2:
                    continue
                cols, rows = int(ls[0]), int(ls[1])
                if cols % spec['dynamic_block'] or name not in smap:
                    continue
                cands.append((cols * cols + rows * cols, name, rows, cols, t))
            assert cands, f'{fmt}: no 2D target tensor in {preset}'
            _, tname, rows, cols, bt = min(cands, key=lambda x: (x[0], x[1]))

            # 1) codec unpack -> pack on all target-type tensors
            tested = 0; blocks = 0; changed = 0
            for t in br.tensors:
                if t.tensor_type != spec['type_enum']:
                    continue
                raw = np.ascontiguousarray(t.data, dtype=np.uint8).reshape(-1)
                comp = rc.unpack_blocks(fmt, raw)
                rep = rc.pack_blocks(fmt, comp).reshape(-1)
                changed += int(np.sum(rep != raw))
                blocks += raw.size // spec['block_bytes']
                tested += 1
            assert tested > 0 and changed == 0, (fmt, tested, changed)

            # 2) C dequant vs Python dequant on chosen real tensor
            signs = rc.read_rq_signs(br, fmt)
            raw0 = np.ascontiguousarray(bmap[tname].data, dtype=np.uint8).reshape(-1)
            c_out = rc.dequantize_c(fmt, raw0, rows, cols)
            py_out = rc.dequant_natural(fmt, raw0, signs).reshape(rows, cols)
            max_abs = float(np.max(np.abs(c_out - py_out)))
            assert np.isfinite(c_out).all() and max_abs < 1e-5, (fmt, max_abs)

            # synthetic full-K Hessian for this target
            hdir = work / f'hess_{fmt}'
            H = make_synthetic_hessian(hdir, tname, cols, seed=100 + len(fmt))
            meta = {tname: (cols, 1, 'h.f32')}

            # 3) identity CLI
            out_id = work / f'ident_{fmt}.gguf'
            rep_id = work / f'ident_{fmt}.json'
            cmd = [sys.executable, str(SCRIPTS / 'col_ldlq_rq.py'),
                   '--base', str(base), '--source', str(source), '--out', str(out_id),
                   '--hess-dir', str(hdir), '--hess-meta', str(hdir / 'metadata.tsv'),
                   '--only', tname, '--identity', '--fast-patch',
                   '--ggml-lib', str(ggml_lib), '--blockfit-lib', str(blockfit_lib),
                   '--report', str(rep_id)]
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if p.returncode != 0:
                raise RuntimeError(f'{fmt}: identity CLI failed rc={p.returncode}\n{p.stdout[-2000:]}')
            rid = json.loads(rep_id.read_text())
            assert rid['parity']['ok'] and rid['total_changed_bytes'] == 0, (fmt, rid['parity'], rid['total_changed_bytes'])
            out_id.unlink(missing_ok=True)

            # 4) lazy-128 vs pure Col-1
            W = old.load_source_f32(smap[tname], rows, cols)
            cache1 = OrderedDict()
            raw_l, _ = col.encode_tensor(W, H, fmt, signs, 'col_plain', 0.05, 0.02, 1.0, 0.0,
                                         128, False, False, dev, cache=cache1, want_proxy=False,
                                         base_raw=raw0)
            cache2 = OrderedDict()
            raw_p, _ = col.encode_tensor(W, H, fmt, signs, 'col_plain', 0.05, 0.02, 1.0, 0.0,
                                         128, True, False, dev, cache=cache2, want_proxy=False,
                                         base_raw=raw0)
            diff_lp = int(np.sum(np.ascontiguousarray(raw_l, dtype=np.uint8).reshape(-1) !=
                                 np.ascontiguousarray(raw_p, dtype=np.uint8).reshape(-1)))
            assert diff_lp == 0, (fmt, diff_lp)

            # 5) 2x2/1x1 d_refit row monotonicity
            cache3 = OrderedDict()
            raw_r0, _ = col.encode_tensor(W, H, fmt, signs, 'col_plain', 0.05, 0.02, 1.0, 0.0,
                                          128, False, False, dev, cache=cache3, want_proxy=False,
                                          base_raw=raw0, d_refit_sweeps=0)
            cache4 = OrderedDict()
            raw_r2, st_r2 = col.encode_tensor(W, H, fmt, signs, 'col_plain', 0.05, 0.02, 1.0, 0.0,
                                              128, False, False, dev, cache=cache4, want_proxy=False,
                                              base_raw=raw0, d_refit_sweeps=2)
            Z0 = col.rht_forward_torch(np.ascontiguousarray(W, dtype=np.float32), signs, dev)
            Hrot = col.rotate_hessian_gpu(H, signs, dev).float()
            Eb = col.torch.from_numpy(decode_rot(fmt, raw_r0, rows, cols)).to(dev) - col.torch.from_numpy(Z0).to(dev)
            Er = col.torch.from_numpy(decode_rot(fmt, raw_r2, rows, cols)).to(dev) - col.torch.from_numpy(Z0).to(dev)
            lb = (Eb * (Eb @ Hrot)).sum(1).double().cpu().numpy()
            lr = (Er * (Er @ Hrot)).sum(1).double().cpu().numpy()
            increased = int(np.sum(lr > lb + np.maximum(np.abs(lb), 1.0) * 1e-12))
            assert increased == 0, (fmt, increased, float(np.max(lr - lb)))
            results[fmt] = {
                'preset': preset, 'tensor': tname, 'rows': rows, 'cols': cols,
                'codec_tensors': tested, 'codec_blocks': blocks, 'codec_changed_bytes': changed,
                'c_dequant_max_abs': max_abs, 'identity_changed_bytes': rid['total_changed_bytes'],
                'identity_parity': rid['parity']['ok'], 'lazy_pure_diff_bytes': diff_lp,
                'd_refit_increased_rows': increased, 'd_refit_rows': rows,
                'd_refit_rejected_rows': (st_r2.get('d_refit') or {}).get('rejected_rows'),
                'wall_s': round(time.time() - t0, 2), 'pass': True,
            }
            print(f'[{fmt}] PASS rows={rows} K={cols} tensor={tname} '
                  f'dequant={max_abs:.2e} lazy_pure=0 drefit_inc=0 ({results[fmt]["wall_s"]}s)', flush=True)
            base.unlink(missing_ok=True)
            shutil.rmtree(hdir, ignore_errors=True)
        summary = {'device': device, 'source': str(source), 'formats': results,
                   'all_pass': True, 'wall_s': round(time.time() - t_all, 2)}
        print(f'RQ_LDLQ_UNIT PASS 7/7 wall_s={summary["wall_s"]}', flush=True)
        if a.report:
            Path(a.report).write_text(json.dumps(summary, indent=2) + '\n')
    finally:
        if not a.keep_work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
