#!/usr/bin/env python3
"""Tüm 7 yerel RQ formatı için GPU/CPU-hızlandırılmış sütun-1 tam-K LDLQ eniyileyicisi.

RQ2/RQ3/RQ4 eski formatları ile RQ3P16, RQFP4, RQ6 ve RQ8 desteklenir.
Format korumalıdır: yalnızca hedef RQ tensör yükleri değişir; başlıklar,
üstveriler ve tüm hedef-dışı tensörler bayt-özdeş kalır.
"""
import argparse, ctypes, hashlib, json, os, re, shutil, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))
import rq_series_codec as rc
import rq_multi_codec as old
import torch

os.environ.setdefault('OMP_NUM_THREADS', '16')
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
torch.set_float32_matmul_precision('highest')

_CACHE_MAX = 4


def _cache_get(cache, key):
    if cache is None:
        return None
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _cache_put(cache, key, val, maxn=None):
    if cache is None:
        return
    mn = int(maxn if maxn is not None else _CACHE_MAX)
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > max(1, mn):
        cache.popitem(last=False)


_BLOCKFIT_LIB = None


def blockfit_lib():
    """librq_blockfit.so'yu RQ_BLOCKFIT_SO / repo build*/bin üzerinden yükler."""
    global _BLOCKFIT_LIB
    if _BLOCKFIT_LIB is None:
        lib = ctypes.CDLL(str(rc.find_blockfit_lib()))
        lib.rq_fit_block_batch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.rq_fit_rq3p16_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.rq_fit_rqfp4_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.rq_fit_rq6_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.rq_fit_rq8_batch.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _BLOCKFIT_LIB = lib
    return _BLOCKFIT_LIB


def _hp(hdiag, alpha):
    if hdiag is not None and alpha > 0.0:
        hd = np.ascontiguousarray(hdiag, dtype=np.float32)
        return hd.ctypes.data
    return None


def fit_block_batch(fmt, Zblock, hdiag=None, alpha=0.0):
    """Fit dynamic-block scales/min for a batch of rows [N, dynamic_block]."""
    spec = rc.get_spec(fmt)
    f = spec['fmt']
    Z = np.ascontiguousarray(Zblock, dtype=np.float32)
    N = Z.shape[0]
    assert Z.shape[1] == spec['dynamic_block'], (fmt, Z.shape)
    hp = _hp(hdiag, alpha)
    if f in ('rq2', 'rq3', 'rq4'):
        nmax = spec['nmax']
        db = np.empty(N, dtype=np.uint16); dmb = np.empty(N, dtype=np.uint16)
        sc = np.empty((N, 8), dtype=np.uint8); mn = np.empty((N, 8), dtype=np.uint8)
        step = np.empty((N, 8), dtype=np.float32); off = np.empty((N, 8), dtype=np.float32)
        blockfit_lib().rq_fit_block_batch(
            int(nmax), int(N), Z.ctypes.data, hp, float(alpha),
            db.ctypes.data, dmb.ctypes.data, sc.ctypes.data, mn.ctypes.data,
            step.ctypes.data, off.ctypes.data)
        return dict(d_bits=db, dm_bits=dmb, sc=sc, mn=mn, step=step, off=off)
    if f == 'rq3p16':
        db = np.empty(N, dtype=np.uint16); dmb = np.empty(N, dtype=np.uint16)
        sc = np.empty((N, 16), dtype=np.uint8); mn = np.empty((N, 16), dtype=np.uint8)
        step = np.empty((N, 16), dtype=np.float32); off = np.empty((N, 16), dtype=np.float32)
        blockfit_lib().rq_fit_rq3p16_batch(
            int(N), Z.ctypes.data, hp, float(alpha),
            db.ctypes.data, dmb.ctypes.data, sc.ctypes.data, mn.ctypes.data,
            step.ctypes.data, off.ctypes.data)
        return dict(d_bits=db, dm_bits=dmb, sc=sc, mn=mn, step=step, off=off)
    if f == 'rqfp4':
        db = np.empty(N, dtype=np.uint16); dmb = np.empty(N, dtype=np.uint16)
        step = np.empty(N, dtype=np.float32); off = np.empty(N, dtype=np.float32)
        blockfit_lib().rq_fit_rqfp4_batch(
            int(N), Z.ctypes.data, hp, float(alpha),
            db.ctypes.data, dmb.ctypes.data, step.ctypes.data, off.ctypes.data)
        return dict(d_bits=db, dm_bits=dmb,
                    step=step[:, None], off=off[:, None])
    if f == 'rq6':
        db = np.empty(N, dtype=np.uint16)
        sc = np.empty((N, 16), dtype=np.int8)
        step = np.empty((N, 16), dtype=np.float32)
        blockfit_lib().rq_fit_rq6_batch(
            int(N), Z.ctypes.data, db.ctypes.data, sc.ctypes.data, step.ctypes.data)
        return dict(d_bits=db, scales=sc, step=step)
    if f == 'rq8':
        db = np.empty(N, dtype=np.uint16)
        step = np.empty(N, dtype=np.float32)
        blockfit_lib().rq_fit_rq8_batch(
            int(N), Z.ctypes.data, db.ctypes.data, step.ctypes.data)
        return dict(d_bits=db, step=step[:, None])
    raise KeyError(fmt)


def fast_patch_gguf(base_reader, base_path, out_payloads, out_path):
    base_map = {rc.tn(t): t for t in base_reader.tensors}
    tmp = str(out_path) + '.fastpatch.tmp'
    shutil.copyfile(base_path, tmp)
    ranges = []
    with open(tmp, 'r+b') as f:
        for name, payload in out_payloads.items():
            t = base_map[name]
            p = np.ascontiguousarray(payload, dtype=np.uint8).reshape(-1)
            if p.nbytes != int(t.n_bytes):
                raise RuntimeError(f'payload size mismatch {name}: {p.nbytes} != {t.n_bytes}')
            off = int(t.data_offset)
            f.seek(off)
            f.write(p.tobytes())
            ranges.append((off, off + p.nbytes, name))
    os.replace(tmp, str(out_path))
    return ranges


def verify_fast_parity(base_path, out_path, target_payloads, ranges):
    base_path = Path(base_path); out_path = Path(out_path)
    sz_b = os.path.getsize(base_path); sz_o = os.path.getsize(out_path)
    ranges_sorted = sorted(ranges)
    non_target_ok = True; target_ok = True; prev_end = 0
    with open(out_path, 'rb') as fo:
        for (s, e, name) in ranges_sorted:
            if s < prev_end or e > sz_b:
                non_target_ok = False; break
            fo.seek(s)
            if fo.read(e - s) != np.ascontiguousarray(target_payloads[name], dtype=np.uint8).reshape(-1).tobytes():
                target_ok = False; break
            prev_end = e
    return dict(ok=bool(sz_b == sz_o and non_target_ok and target_ok),
                baseline_bytes=sz_b, output_bytes=sz_o, size_equal=sz_b == sz_o,
                non_target_identical=non_target_ok, target_payloads_matched=target_ok,
                fast_patch=True)


def load_meta(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split('\t')
        if parts[0] == 'name':
            continue
        name, K, count, fn = parts[:4]
        d[name] = (int(K), int(count), fn)
    return d


def load_h(outdir, meta, name):
    K, count, fn = meta[name]
    a = np.fromfile(Path(outdir) / fn, dtype=np.float32)
    if a.size != K * K:
        raise RuntimeError(f'H shape mismatch {name}: {a.size} != {K*K}')
    return a.reshape(K, K).astype(np.float64) / max(count, 1)


def rotate_hessian_gpu(Hnat, signs, device):
    F = rc.build_rotation_matrix(signs).astype(np.float64)
    K = Hnat.shape[0]; ng = K // 32
    Fg = torch.from_numpy(F).to(device=device, dtype=torch.float64)
    H4 = torch.from_numpy(np.ascontiguousarray(Hnat, dtype=np.float64)).to(device=device)
    B = H4.reshape(ng, 32, ng, 32).permute(0, 2, 1, 3).contiguous()
    T = torch.matmul(Fg[None, None], B) @ Fg.T[None, None]
    Hrot = T.permute(0, 2, 1, 3).reshape(K, K)
    Hrot = 0.5 * (Hrot + Hrot.T)
    return Hrot


def chol_ldl_factor(Hrot, lam, lam_rel):
    K = Hrot.shape[0]
    Hr = Hrot.float()
    diag = torch.diagonal(Hr)
    mean_diag = diag.mean()
    Hd = Hr.clone()
    idx = torch.arange(K, device=Hr.device)
    Hd[idx, idx] += float(lam) * mean_diag
    if lam_rel:
        Hd[idx, idx] += float(lam_rel) * diag
    torch.linalg.cholesky(Hd)
    Hinv = torch.linalg.inv(Hd)
    Hinv = 0.5 * (Hinv + Hinv.T)
    U = torch.linalg.cholesky(Hinv, upper=True).contiguous().float()
    return U


def rht_forward_torch(W, signs, device):
    x = torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32)).to(device=device, dtype=torch.float32).reshape(-1, 32)
    sg = torch.from_numpy(old._signs_f32(signs)).to(device=device, dtype=torch.float32)
    x = x * sg
    for step in (1, 2, 4, 8, 16):
        v = x.reshape(x.shape[0], 32 // (2 * step), 2, step)
        a = v[:, :, 0, :]; b = v[:, :, 1, :]
        nv = torch.empty_like(v)
        nv[:, :, 0, :] = a + b
        nv[:, :, 1, :] = a - b
        x = nv.reshape(-1, 32)
    x = x * np.float32(1.0 / np.sqrt(np.float32(32.0)))
    return x.cpu().numpy().reshape(W.shape)


def unpack_z(fmt, raw, N, K):
    spec = rc.get_spec(fmt)
    z = rc.dequant_rotated(fmt, raw).reshape(N, K)
    return z.astype(np.float32)


def tensor_proxy_stats(fmt, raw, N, K, Hrot, Z0, device):
    Z = rc.dequant_rotated(fmt, raw).reshape(N, K).astype(np.float32)
    Eh = torch.from_numpy(Z).to(device) - torch.from_numpy(Z0.astype(np.float32)).to(device)
    Hg = Hrot.float()
    EH = Eh @ Hg
    loss = float((Eh.double() * EH.double()).sum().item())
    last = Eh[:, -256:] if K >= 256 else Eh
    return dict(proxy_loss=loss, proxy_per_weight=loss / max(1, N * K),
                last_linf=float(last.abs().max().item()),
                last_mse=float((last.double() ** 2).mean().item()))


def _bits_to_f32(bits, device):
    a = np.ascontiguousarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)
    return torch.from_numpy(a).to(device=device)


def _f32_to_bits(t, n):
    arr = t.detach().float().cpu().numpy().astype(np.float16)
    return np.ascontiguousarray(arr).view(np.uint16).reshape(n)


def apply_d_refit(fmt, qnat, d_bits, dm_bits, sc_all, mn_all, rq6_scales,
                  Z0, Hrot, device, sweeps):
    """2x2 (d, dmin) veya 1x1 (d) global-Hessian FP16 refit; yalnızca kaybı azaltan satırları kabul eder."""
    spec = rc.get_spec(fmt)
    f = spec['fmt']
    B = int(spec['dynamic_block']); GS = int(spec['group_size']); NG = int(spec['n_groups'])
    N, K = Z0.shape
    nblk = K // B
    affine = f in ('rq2', 'rq3', 'rq4', 'rq3p16', 'rqfp4')
    Hf = Hrot.float()
    Z0g = torch.from_numpy(np.ascontiguousarray(Z0, dtype=np.float32)).to(device)
    qnat_t = torch.from_numpy(np.ascontiguousarray(qnat, dtype=np.float32)).to(device)
    d_dec = _bits_to_f32(d_bits, device).float()
    dm_dec = _bits_to_f32(dm_bits, device).float() if affine and dm_bits is not None else None
    d_bits_new = d_bits.copy()
    dm_bits_new = dm_bits.copy() if affine and dm_bits is not None else None

    def block_parts(b):
        s = b * B; e = s + B
        if affine:
            if f == 'rqfp4':
                A = qnat_t[:, s:e].reshape(N, B)
                Bmat = torch.ones((N, B), dtype=torch.float32, device=device)
            else:
                q3 = qnat_t[:, s:e].reshape(N, NG, GS)
                sc = torch.from_numpy(np.ascontiguousarray(sc_all[:, b, :], dtype=np.float32)).to(device)
                mn = torch.from_numpy(np.ascontiguousarray(mn_all[:, b, :], dtype=np.float32)).to(device)
                A = (sc[:, :, None] * q3).reshape(N, B)
                Bmat = mn[:, :, None].expand(N, NG, GS).reshape(N, B)
            F = d_dec[:, b:b + 1] * A - dm_dec[:, b:b + 1] * Bmat
            return A, Bmat, F
        if f == 'rq6':
            q3 = qnat_t[:, s:e].reshape(N, NG, GS) - 32.0
            sc = torch.from_numpy(np.ascontiguousarray(rq6_scales[:, b, :], dtype=np.float32)).to(device)
            A = (sc[:, :, None] * q3).reshape(N, B)
            return A, None, d_dec[:, b:b + 1] * A
        if f == 'rq8':
            A = qnat_t[:, s:e].reshape(N, B)
            return A, None, d_dec[:, b:b + 1] * A
        raise KeyError(f)

    E = torch.empty((N, K), dtype=torch.float32, device=device)
    for b in range(nblk):
        s = b * B; e = s + B
        _, _, F = block_parts(b)
        E[:, s:e] = F - Z0g[:, s:e]
    g = E @ Hf
    before = float((E.double() * g.double()).sum().item())
    accepted_total = 0
    rejected_total = 0
    for _ in range(int(sweeps)):
        for b in range(nblk):
            s = b * B; e = s + B
            A, Bmat, F_old = block_parts(b)
            Zin = Z0g[:, s:e]
            Hb = Hf[s:e, s:e]
            gb = g[:, s:e]
            r_old = F_old - Zin
            c = gb - r_old @ Hb
            rhs = Zin @ Hb - c
            P = A
            if affine:
                Q = -Bmat
                HP = P @ Hb; HQ = Q @ Hb
                a11 = (P * HP).sum(1) + 1e-12
                a12 = (P * HQ).sum(1)
                a22 = (Q * HQ).sum(1) + 1e-12
                b1 = (P * rhs).sum(1); b2 = (Q * rhs).sum(1)
                det = a11 * a22 - a12 * a12
                valid = torch.isfinite(det) & (det > 1e-14) & torch.isfinite(b1) & torch.isfinite(b2)
                det_safe = torch.where(valid, det, torch.ones_like(det))
                d_new = (b1 * a22 - b2 * a12) / det_safe
                dm_new = (a11 * b2 - a12 * b1) / det_safe
                neg_d = d_new < 0
                if neg_d.any():
                    dm_b = torch.where(a22 > 1e-14, b2 / a22.clamp_min(1e-14), torch.zeros_like(b2))
                    d_new = torch.where(neg_d, torch.zeros_like(d_new), d_new)
                    dm_new = torch.where(neg_d, dm_b, dm_new)
                neg_m = dm_new < 0
                if neg_m.any():
                    d_b = torch.where(a11 > 1e-14, b1 / a11.clamp_min(1e-14), torch.zeros_like(b1))
                    dm_new = torch.where(neg_m, torch.zeros_like(dm_new), dm_new)
                    d_new = torch.where(neg_m, d_b, d_new)
                valid = valid & torch.isfinite(d_new) & torch.isfinite(dm_new) & (d_new >= 0) & (dm_new >= 0)
                d_new = torch.where(valid, d_new, torch.zeros_like(d_new))
                dm_new = torch.where(valid, dm_new, torch.zeros_like(dm_new))
                d_bits_c = _f32_to_bits(d_new, N)
                dm_bits_c = _f32_to_bits(dm_new, N)
                d_c = _bits_to_f32(d_bits_c, device)
                dm_c = _bits_to_f32(dm_bits_c, device)
                F_new = d_c[:, None] * P + dm_c[:, None] * Q
                Delta = F_new - F_old
                delta_loss = (Delta * (Delta @ Hb)).sum(1) + 2.0 * (Delta * gb).sum(1)
                accept = valid & torch.isfinite(delta_loss) & (delta_loss < -1e-12)
                acc_np = accept.cpu().numpy()
                nacc = int(accept.sum().item())
                accepted_total += nacc
                rejected_total += int((~accept).sum().item())
                if nacc > 0:
                    d_dec[:, b] = torch.where(accept, d_c, d_dec[:, b])
                    dm_dec[:, b] = torch.where(accept, dm_c, dm_dec[:, b])
                    d_bits_new[:, b] = np.where(acc_np, d_bits_c, d_bits_new[:, b])
                    dm_bits_new[:, b] = np.where(acc_np, dm_bits_c, dm_bits_new[:, b])
                    Dacc = torch.where(accept[:, None], Delta, torch.zeros_like(Delta))
                    E[:, s:e].add_(Dacc)
                    g.addmm_(Dacc, Hf[s:e, :])
            else:
                HP = P @ Hb
                a11 = (P * HP).sum(1) + 1e-12
                b1 = (P * rhs).sum(1)
                valid = torch.isfinite(a11) & (a11 > 1e-14) & torch.isfinite(b1)
                d_new = torch.where(valid, b1 / a11.clamp_min(1e-14), torch.zeros_like(b1))
                valid = valid & torch.isfinite(d_new) & (d_new >= 0)
                d_new = torch.where(valid, d_new, torch.zeros_like(d_new))
                d_bits_c = _f32_to_bits(d_new, N)
                d_c = _bits_to_f32(d_bits_c, device)
                F_new = d_c[:, None] * P
                Delta = F_new - F_old
                delta_loss = (Delta * (Delta @ Hb)).sum(1) + 2.0 * (Delta * gb).sum(1)
                accept = valid & torch.isfinite(delta_loss) & (delta_loss < -1e-12)
                acc_np = accept.cpu().numpy()
                nacc = int(accept.sum().item())
                accepted_total += nacc
                rejected_total += int((~accept).sum().item())
                if nacc > 0:
                    d_dec[:, b] = torch.where(accept, d_c, d_dec[:, b])
                    d_bits_new[:, b] = np.where(acc_np, d_bits_c, d_bits_new[:, b])
                    Dacc = torch.where(accept[:, None], Delta, torch.zeros_like(Delta))
                    E[:, s:e].add_(Dacc)
                    g.addmm_(Dacc, Hf[s:e, :])
    after = float((E.double() * g.double()).sum().item())
    return d_bits_new, dm_bits_new, dict(sweeps=int(sweeps), accepted_rows=accepted_total,
                                         rejected_rows=rejected_total,
                                         proxy_before=before, proxy_after=after)


def encode_tensor(Wnat, Hnat, fmt, signs, mode, lam, lam_rel, eta, h_alpha,
                  lazy_block, pure_col, identity, device, cache=None,
                  want_proxy=False, base_raw=None, hkey='', d_refit_sweeps=0):
    spec = rc.get_spec(fmt)
    f = spec['fmt']
    B = int(spec['dynamic_block'])
    GS = int(spec['group_size'])
    NG = int(spec['n_groups'])
    nmax = int(spec['nmax'])
    nblk = Wnat.shape[1] // B
    N, K = Wnat.shape
    cam = f'{f}:{signs}:{lam}:{lam_rel}:{hkey}'
    cached = _cache_get(cache, cam)
    if cached is not None:
        Hrot, diagH_cpu = cached
    else:
        Hrot64 = rotate_hessian_gpu(Hnat, signs, device)
        diagH_cpu = Hrot64.diagonal().double().cpu().numpy()
        Hrot = Hrot64.float()
        _cache_put(cache, cam, (Hrot, diagH_cpu))
    Wnat32 = np.ascontiguousarray(Wnat, dtype=np.float32)
    if torch.cuda.is_available():
        Z0 = rht_forward_torch(Wnat32, signs, device)
    else:
        Z0 = old.rht_forward_rows(Wnat32.reshape(-1, 32), signs).reshape(N, K)

    ident = bool(identity or (eta == 0.0 and h_alpha == 0.0 and mode == 'col_plain' and base_raw is not None))
    if ident:
        raw = np.ascontiguousarray(base_raw, dtype=np.uint8).reshape(-1)
        stats = dict(identity=True, changed_bytes=0, scale_fits=0)
        if want_proxy:
            stats.update(tensor_proxy_stats(f, raw, N, K, Hrot, Z0, device))
        return raw, stats

    if mode == 'col_plain':
        perm = np.arange(K, dtype=np.int64)
        orders = None; invs = None
    elif mode == 'col_intra_act':
        orders = []; invs = []
        for b in range(nblk):
            d = diagH_cpu[b * B:(b + 1) * B]
            o = np.argsort(-d, kind='stable').astype(np.int64)
            orders.append(o)
            inv = np.empty(B, dtype=np.int64)
            inv[o] = np.arange(B)
            invs.append(inv)
        perm = np.concatenate([b * B + orders[b] for b in range(nblk)]).astype(np.int64)
    elif mode == 'col_global_act':
        # Global aktivasyon sırası: her sütun kendi doğal bloğunun ölçeğini kullanır.
        perm = np.argsort(-diagH_cpu, kind='stable').astype(np.int64)
        orders = None; invs = None
    else:
        raise ValueError(mode)

    perm_key = None
    if cache is not None:
        sig = hashlib.sha1(perm.astype(np.int32).tobytes()).hexdigest()[:12]
        perm_key = f'U:{cam}:{sig}'
        U_cached = _cache_get(cache, perm_key)
    else:
        U_cached = None
    if U_cached is None:
        Hg = Hrot.float()
        perm_g = torch.from_numpy(perm).to(device)
        Hp = Hg.index_select(0, perm_g).index_select(1, perm_g).contiguous()
        U = chol_ldl_factor(Hp, lam, lam_rel)
        _cache_put(cache, perm_key, U)
    else:
        U = U_cached

    Zp = Z0[:, perm]
    Zwork = torch.from_numpy(np.ascontiguousarray(Zp.T, dtype=np.float32)).to(device=device, dtype=torch.float64).contiguous()
    assert Zwork.shape == (K, N)
    q_cols = torch.empty((K, N), dtype=torch.int16, device=device)

    d_bits = np.zeros((N, nblk), dtype=np.uint16)
    need_dm = f in ('rq2', 'rq3', 'rq4', 'rq3p16', 'rqfp4')
    dm_bits = np.zeros((N, nblk), dtype=np.uint16) if need_dm else None
    sc_all = np.zeros((N, nblk, NG), dtype=np.uint8) if f in ('rq2', 'rq3', 'rq4', 'rq3p16') else None
    mn_all = np.zeros((N, nblk, NG), dtype=np.uint8) if f in ('rq2', 'rq3', 'rq4', 'rq3p16') else None
    rq6_scales = np.zeros((N, nblk, 16), dtype=np.int8) if f == 'rq6' else None
    scale_fits = 0

    cur_step = cur_off = None
    cur_block = -1
    static_step = None
    static_off = None
    if mode == 'col_global_act':
        static_step = [None] * nblk
        static_off = [None] * nblk
        for bi in range(nblk):
            Zb = np.ascontiguousarray(Z0[:, bi * B:(bi + 1) * B], dtype=np.float32)
            hdiag = diagH_cpu[bi * B:(bi + 1) * B] if h_alpha > 0 else None
            fit = fit_block_batch(f, Zb, hdiag, h_alpha)
            d_bits[:, bi] = fit['d_bits']
            if need_dm:
                dm_bits[:, bi] = fit['dm_bits']
            if f in ('rq2', 'rq3', 'rq4', 'rq3p16'):
                sc_all[:, bi, :] = fit['sc']
                mn_all[:, bi, :] = fit['mn']
            if f == 'rq6':
                rq6_scales[:, bi, :] = fit['scales']
            static_step[bi] = torch.from_numpy(
                np.ascontiguousarray(fit['step'].T, dtype=np.float32)).to(device)
            if 'off' in fit:
                static_off[bi] = torch.from_numpy(
                    np.ascontiguousarray(fit['off'].T, dtype=np.float32)).to(device)
            scale_fits += 1

    def ensure_block(bi, Zwork_cur):
        nonlocal cur_step, cur_off, cur_block, scale_fits
        if cur_block == bi:
            return
        s = bi * B; e = s + B
        if mode == 'col_intra_act':
            inv = invs[bi]
            idx = torch.from_numpy((s + inv).astype(np.int64)).to(device)
            Zb_T = Zwork_cur.index_select(0, idx)
        else:
            Zb_T = Zwork_cur[s:e]
        Zb = Zb_T.T.contiguous().cpu().numpy()
        hdiag = diagH_cpu[bi * B:(bi + 1) * B] if h_alpha > 0 else None
        fit = fit_block_batch(f, Zb, hdiag, h_alpha)
        d_bits[:, bi] = fit['d_bits']
        if need_dm:
            dm_bits[:, bi] = fit['dm_bits']
        if f in ('rq2', 'rq3', 'rq4', 'rq3p16'):
            sc_all[:, bi, :] = fit['sc']
            mn_all[:, bi, :] = fit['mn']
        if f == 'rq6':
            rq6_scales[:, bi, :] = fit['scales']
        cur_step = torch.from_numpy(np.ascontiguousarray(fit['step'].T, dtype=np.float32)).to(device)  # [NG,N]
        cur_off = torch.from_numpy(np.ascontiguousarray(fit['off'].T, dtype=np.float32)).to(device) if 'off' in fit else None
        cur_block = bi
        scale_fits += 1

    def quantize_col(j, z):
        nat = int(perm[j])
        bi = nat // B
        nat_in = nat % B
        g = nat_in // GS
        if static_step is not None:
            st = static_step[bi][g]
            off = static_off[bi][g] if static_off is not None else None
        else:
            if bi != cur_block:
                ensure_block(bi, Zwork)
            st = cur_step[g]
            off = cur_off[g] if cur_off is not None else None
        if f == 'rq6':
            st_safe = torch.where(st != 0, st, torch.ones_like(st))
            q = torch.where(st != 0, torch.round(z / st_safe).clamp(-32, 31) + 32, torch.full_like(z, 32))
            shat = st * (q - 32)
            q_store = q
        elif f == 'rq8':
            st_safe = torch.where(st != 0, st, torch.ones_like(st))
            q = torch.where(st != 0, torch.round(z / st_safe).clamp(-127, 127), torch.zeros_like(z))
            shat = st * q
            q_store = q
        else:
            st_safe = torch.where(st > 0, st, torch.ones_like(st))
            q = torch.where(st > 0, torch.round((z + off) / st_safe).clamp(0, nmax), torch.zeros_like(z))
            shat = st * q - off
            q_store = q
        return nat, q_store, shat

    bs = int(lazy_block if lazy_block and lazy_block > 0 else 128)
    if pure_col:
        bs = 1
    # Pure per-column feedback (matches phase73 structure)
    if pure_col:
        for j in range(K):
            z = Zwork[j].to(torch.float32)
            nat, q, shat = quantize_col(j, z)
            q_cols[nat] = q.to(torch.int16)
            e = shat.to(torch.float64) - z.to(torch.float64)
            ujj = U[j, j].to(torch.float64)
            et = e / ujj
            if eta != 0.0 and j + 1 < K:
                Zwork[j + 1:].add_(U[j, j + 1:].to(torch.float64).unsqueeze(1) * et.unsqueeze(0), alpha=float(eta))
    else:
        for chunk_start in range(0, K, bs):
            chunk_end = min(chunk_start + bs, K)
            used = chunk_end - chunk_start
            Et = torch.empty((used, N), dtype=torch.float64, device=device)
            for j in range(chunk_start, chunk_end):
                z = Zwork[j].to(torch.float32)
                nat, q, shat = quantize_col(j, z)
                q_cols[nat] = q.to(torch.int16)
                e = shat.to(torch.float64) - z.to(torch.float64)
                ujj = U[j, j].to(torch.float64)
                et = e / ujj
                Et[j - chunk_start, :] = et
                if eta != 0.0 and j + 1 < chunk_end:
                    Zwork[j + 1:chunk_end].add_(
                        U[j, j + 1:chunk_end].to(torch.float64).unsqueeze(1) * et.unsqueeze(0),
                        alpha=float(eta))
            if eta != 0.0 and chunk_end < K:
                Upart = U[chunk_start:chunk_end, chunk_end:].to(torch.float64).T.contiguous()
                torch.addmm(Zwork[chunk_end:], Upart, Et, beta=1.0, alpha=float(eta),
                            out=Zwork[chunk_end:])
    qnat = q_cols.T.contiguous().cpu().numpy().astype(np.int32)

    refit_stats = None
    if d_refit_sweeps and d_refit_sweeps > 0:
        d_bits, dm_bits, refit_stats = apply_d_refit(
            f, qnat, d_bits, dm_bits, sc_all, mn_all, rq6_scales,
            Z0, Hrot, device, int(d_refit_sweeps))

    # Pack payload in natural row-major order.
    if f in ('rq2', 'rq3', 'rq4'):
        q_arr = np.ascontiguousarray(qnat.astype(np.uint8).reshape(N, nblk, NG, GS))
        raw = rc.pack_blocks(f, dict(
            d_bits=np.ascontiguousarray(d_bits.reshape(-1)),
            dm_bits=np.ascontiguousarray(dm_bits.reshape(-1)),
            sc=np.ascontiguousarray(sc_all.reshape(-1, NG)),
            mn=np.ascontiguousarray(mn_all.reshape(-1, NG)),
            q=q_arr.reshape(-1, NG, GS)))
    elif f == 'rq3p16':
        q_arr = np.ascontiguousarray(qnat.astype(np.uint8).reshape(N * nblk, 256))
        raw = rc.pack_rq3p16(d_bits.reshape(-1), dm_bits.reshape(-1),
                             sc_all.reshape(-1, 16), mn_all.reshape(-1, 16), q_arr)
    elif f == 'rq6':
        q_arr = np.ascontiguousarray(qnat.astype(np.uint8).reshape(N * nblk, 256))
        raw = rc.pack_rq6(d_bits.reshape(-1), rq6_scales.reshape(-1, 16), q_arr)
    elif f == 'rqfp4':
        # dynamic blocks are 32; storage pair is 64
        q_arr = np.ascontiguousarray(qnat.astype(np.uint8).reshape(N, nblk // 2, 2, 32))
        raw = rc.pack_rqfp4(np.ascontiguousarray(d_bits.reshape(N, nblk // 2, 2)).reshape(-1, 2),
                            np.ascontiguousarray(dm_bits.reshape(N, nblk // 2, 2)).reshape(-1, 2),
                            q_arr.reshape(-1, 2, 32))
    elif f == 'rq8':
        q_arr = np.ascontiguousarray(qnat.reshape(N, nblk, 32))
        raw = rc.pack_rq8(d_bits.reshape(-1), q_arr.reshape(-1, 32))
    else:
        raise KeyError(f)
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
    stats = dict(identity=False, changed_bytes=None, scale_fits=scale_fits,
                 mode=mode, h_alpha=h_alpha, rows=N, cols=K,
                 d_refit=refit_stats)
    if want_proxy:
        stats.update(tensor_proxy_stats(f, raw, N, K, Hrot, Z0, device))
    return raw, stats


def resolve_hname(name, hmeta, auto_aliases):
    if name in hmeta:
        return name
    if not auto_aliases:
        return None
    for old, new in (('.attn_k.weight', '.attn_q.weight'),
                     ('.attn_v.weight', '.attn_q.weight'),
                     ('.ffn_gate.weight', '.ffn_up.weight')):
        if old in name:
            cand = name.replace(old, new)
            if cand in hmeta:
                return cand
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--hess-dir', required=True)
    ap.add_argument('--hess-meta', required=True)
    ap.add_argument('--mode', choices=['col_plain', 'col_intra_act', 'col_global_act'], default='col_plain')
    ap.add_argument('--lam', type=float, default=0.05)
    ap.add_argument('--lam-rel', type=float, default=0.02)
    ap.add_argument('--eta', type=float, default=1.0)
    ap.add_argument('--h-scale', type=float, default=0.0)
    for fmt in ['rq2', 'rq3', 'rq4', 'rq3p16', 'rqfp4', 'rq6', 'rq8']:
        ap.add_argument(f'--lam-{fmt}', type=float, default=None)
        ap.add_argument(f'--lam-rel-{fmt}', type=float, default=None)
        ap.add_argument(f'--eta-{fmt}', type=float, default=None)
        ap.add_argument(f'--h-scale-{fmt}', type=float, default=None)
    ap.add_argument('--lazy-block', type=int, default=128)
    ap.add_argument('--pure-col', action='store_true')
    ap.add_argument('--d-refit-sweeps', type=int, default=0)
    ap.add_argument('--auto-aliases', action='store_true')
    ap.add_argument('--ggml-lib', default='')
    ap.add_argument('--blockfit-lib', default='')
    ap.add_argument('--identity', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--only-fmt', choices=['all', 'rq2', 'rq3', 'rq4', 'rq3p16', 'rqfp4', 'rq6', 'rq8'], default='all')
    ap.add_argument('--include-regex', default='')
    ap.add_argument('--expect-n-targets', type=int, default=-1)
    ap.add_argument('--fast-patch', action='store_true')
    ap.add_argument('--proxy-stats', action='store_true')
    ap.add_argument('--report', default='')
    ap.add_argument('--max-targets', type=int, default=-1)
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.ggml_lib:
        os.environ['TQ_GGML_BASE_SO'] = a.ggml_lib
    if a.blockfit_lib:
        os.environ['RQ_BLOCKFIT_SO'] = a.blockfit_lib
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_r = rc.gguf.GGUFReader(a.base)
    src_r = rc.gguf.GGUFReader(a.source)
    src_map = {rc.tn(t): t for t in src_r.tensors}
    hmeta = load_meta(a.hess_meta)
    fmt_by_enum = {}
    for fnm in ['rq2', 'rq3', 'rq4', 'rq3p16', 'rqfp4', 'rq6', 'rq8']:
        sp = rc.get_spec(fnm)
        fmt_by_enum[sp['type_enum']] = fnm

    targets = []; skipped_no_h = []; skipped_other = []
    for t in base_r.tensors:
        name = rc.tn(t)
        if t.tensor_type not in fmt_by_enum:
            continue
        if name == 'token_embd.weight' or name.startswith('token_embd.') or not name.startswith('blk.'):
            skipped_other.append({'name': name, 'reason': 'embd_or_non_blk'}); continue
        ls = rc.logical_shape(t.shape)
        if len(ls) != 2:
            skipped_other.append({'name': name, 'reason': 'not_2d'}); continue
        cols, rows = int(ls[0]), int(ls[1])
        fmt0 = fmt_by_enum[t.tensor_type]
        spec = rc.get_spec(fmt0)
        if cols % spec['dynamic_block']:
            skipped_other.append({'name': name, 'reason': f"cols_not_{spec['dynamic_block']}", 'cols': cols}); continue
        if a.only_fmt != 'all' and fmt0 != a.only_fmt:
            continue
        if a.include_regex and not re.search(a.include_regex, name):
            continue
        if a.only and name != a.only:
            continue
        hname = resolve_hname(name, hmeta, a.auto_aliases)
        if hname is None:
            skipped_no_h.append({'name': name, 'fmt': fmt0, 'cols': cols}); continue
        if name not in src_map:
            skipped_other.append({'name': name, 'reason': 'missing_source'}); continue
        targets.append(dict(name=name, hname=hname, rows=rows, cols=cols, fmt=fmt0, base_t=t))
    if a.only and not targets:
        raise SystemExit(f'--only {a.only} not found in selected targets')
    if a.max_targets > 0:
        targets = targets[:a.max_targets]
    if a.expect_n_targets >= 0 and len(targets) != a.expect_n_targets:
        raise SystemExit(f"target count {len(targets)} != expected {a.expect_n_targets}; skipped_no_h={skipped_no_h[:10]}")
    targets.sort(key=lambda t: (hmeta[t['hname']][2], t['fmt'], t['name']))
    payloads = {}; per = []; gpu_cache = OrderedDict()
    for i, t in enumerate(targets):
        name = t['name']; hname = t['hname']; rows = t['rows']; cols = t['cols']; fmt = t['fmt']
        signs = rc.read_rq_signs(base_r, fmt)
        base_raw = np.ascontiguousarray(t['base_t'].data, dtype=np.uint8).reshape(-1)
        lam_use = getattr(a, f'lam_{fmt}') if getattr(a, f'lam_{fmt}', None) is not None else a.lam
        lr_use = getattr(a, f'lam_rel_{fmt}') if getattr(a, f'lam_rel_{fmt}', None) is not None else a.lam_rel
        eta_use = getattr(a, f'eta_{fmt}') if getattr(a, f'eta_{fmt}', None) is not None else a.eta
        hs_use = getattr(a, f'h_scale_{fmt}') if getattr(a, f'h_scale_{fmt}', None) is not None else a.h_scale
        if a.identity:
            raw = base_raw.copy()
            st = dict(identity=True, changed_bytes=0, scale_fits=0)
        else:
            Wnat = old.load_source_f32(src_map[name], rows, cols)
            Hnat = load_h(a.hess_dir, hmeta, hname)
            if Hnat.shape[0] != cols:
                raise RuntimeError(f'H K mismatch {name}: {Hnat.shape[0]} vs {cols}')
            raw, st = encode_tensor(
                Wnat, Hnat, fmt, signs, a.mode, lam_use, lr_use, eta_use, hs_use,
                a.lazy_block, a.pure_col, a.identity, device, cache=gpu_cache,
                want_proxy=a.proxy_stats, base_raw=base_raw,
                hkey=f"{hmeta[hname][2]}:{hmeta[hname][0]}:{hmeta[hname][1]}",
                d_refit_sweeps=a.d_refit_sweeps)
        payload = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1)
        if payload.size != base_raw.size:
            raise RuntimeError(f'payload size mismatch {name}: {payload.size} != {base_raw.size}')
        changed = int(np.sum(payload != base_raw))
        payloads[name] = payload
        rec = dict(name=name, hname=hname, fmt=fmt, rows=rows, cols=cols, bytes=int(payload.size),
                   changed_bytes=changed)
        rec.update({k: v for k, v in st.items() if k not in ('changed_bytes', 'rows', 'cols')})
        per.append(rec)
        if (i + 1) % 5 == 0 or i == len(targets) - 1:
            print(f'[{i+1}/{len(targets)}] {name} {fmt} K={cols} changed={changed} elapsed={time.perf_counter()-t0:.1f}s', flush=True)
    if a.fast_patch:
        ranges = fast_patch_gguf(base_r, a.base, payloads, a.out)
        parity = verify_fast_parity(a.base, a.out, payloads, ranges)
    else:
        rc.write_patched_gguf(base_r, payloads, a.out)
        parity = rc.verify_gguf_parity(a.base, a.out, set(payloads.keys()))
    rep = dict(base=a.base, source=a.source, out=a.out, mode=a.mode,
               lam=a.lam, lam_rel=a.lam_rel, eta=a.eta, h_scale=a.h_scale,
               lam_by_fmt={f: getattr(a, f'lam_{f}') for f in ['rq2','rq3','rq4','rq3p16','rqfp4','rq6','rq8']},
               lam_rel_by_fmt={f: getattr(a, f'lam_rel_{f}') for f in ['rq2','rq3','rq4','rq3p16','rqfp4','rq6','rq8']},
               eta_by_fmt={f: getattr(a, f'eta_{f}') for f in ['rq2','rq3','rq4','rq3p16','rqfp4','rq6','rq8']},
               d_refit_sweeps=int(a.d_refit_sweeps), lazy_block=a.lazy_block, pure_col=bool(a.pure_col),
               auto_aliases=bool(a.auto_aliases),
               ggml_lib=rc.find_ggml_lib(), blockfit_lib=rc.find_blockfit_lib(),
               only_fmt=a.only_fmt, only=a.only, include_regex=a.include_regex,
               identity=bool(a.identity), fast_patch=bool(a.fast_patch),
               n_targets=len(targets), skipped_no_h=skipped_no_h, skipped_other=skipped_other,
               total_changed_bytes=int(sum(x['changed_bytes'] for x in per)),
               parity=parity, per_tensor=per, wall_s=round(time.perf_counter()-t0, 2))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=2) + '\n')
    print('DONE', len(targets), 'targets changed_bytes', rep['total_changed_bytes'], 'parity_ok', parity['ok'], 'wall_s', rep['wall_s'], flush=True)
    if not parity['ok']:
        raise SystemExit('PARITY FAILED')


if __name__ == '__main__':
    main()
