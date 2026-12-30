#!/usr/bin/env python3
"""Bit-exact generic codec for TurboQuant rotated RQ2/RQ3/RQ4 block formats.

Formats (all 256-weight superblocks, 8 x 32-element sub-blocks, shared 6-bit
k4-style scale/min packing):
  RQ2: GGML_TYPE_RQ2 (49),  80 B/256, 2-bit levels 0..3  (nmax=3)
  RQ3: GGML_TYPE_RQ3 (48), 112 B/256, 3-bit levels 0..7  (nmax=7)
  RQ4: GGML_TYPE_RQ4 (47), 144 B/256, 4-bit levels 0..15 (nmax=15)

All functions are read-only with respect to source models, covariances and
reference files. The module is a superset of the phase59 RQ4 codec helpers.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
W_ROOT = REPO_ROOT


def _setup_gguf_import():
    """Import gguf-py from this repository (repo/gguf-py) or TQ_GGUF_PY."""
    global gguf, GGMLQuantizationType, GGUFValueType
    cands = [
        os.environ.get("TQ_GGUF_PY", ""),
        str(REPO_ROOT / "gguf-py"),
    ]
    errors = []
    for cand in cands:
        if not cand or not (Path(cand) / "gguf").is_dir():
            continue
        if cand not in sys.path:
            sys.path.insert(0, cand)
        try:
            import gguf as _gguf
            from gguf.constants import GGMLQuantizationType as _QT, GGUFValueType as _VT
            gguf, GGMLQuantizationType, GGUFValueType = _gguf, _QT, _VT
            return cand
        except Exception as exc:  # pragma: no cover - defensive path fallback
            errors.append((cand, repr(exc)))
            if cand in sys.path:
                sys.path.remove(cand)
            for mod in list(sys.modules):
                if mod == "gguf" or mod.startswith("gguf."):
                    del sys.modules[mod]
    raise RuntimeError(f"gguf-py bulunamadi: {errors}")


GGUF_PY_PATH = _setup_gguf_import()

QK_BLOCK = 256
SUB = 32
NSUB = 8
K_SCALE_SIZE = 12

DEFAULT_SIGNS = {
    "rq2": "-+---+-+-+-++-++++----+++---+++-",
    "rq3": "--++-+-+-+-++-++++----+++---+++-",
    "rq4": "-++--+-+-+-+++++++----+++---+++-",
}

FORMAT_SPECS = {
    "rq2": {
        "fmt": "rq2",
        "type_id": 49,
        "type_enum": GGMLQuantizationType.RQ2,
        "type_name": "RQ2",
        "block_elems": 256,
        "block_bytes": 80,
        "nmax": 3,
        "signs": DEFAULT_SIGNS["rq2"],
    },
    "rq3": {
        "fmt": "rq3",
        "type_id": 48,
        "type_enum": GGMLQuantizationType.RQ3,
        "type_name": "RQ3",
        "block_elems": 256,
        "block_bytes": 112,
        "nmax": 7,
        "signs": DEFAULT_SIGNS["rq3"],
    },
    "rq4": {
        "fmt": "rq4",
        "type_id": 47,
        "type_enum": GGMLQuantizationType.RQ4,
        "type_name": "RQ4",
        "block_elems": 256,
        "block_bytes": 144,
        "nmax": 15,
        "signs": DEFAULT_SIGNS["rq4"],
    },
}


def get_spec(fmt) -> dict:
    """Return the format spec for 'rq2'/'rq3'/'rq4' (or its numeric type id/name)."""
    if isinstance(fmt, dict):
        return fmt
    if isinstance(fmt, (int, np.integer)):
        for s in FORMAT_SPECS.values():
            if int(s["type_id"]) == int(fmt):
                return s
        raise KeyError(f"Bilinmeyen RQ tip id: {fmt}")
    key = str(fmt).strip().lower()
    if key.startswith("ggml_type_"):
        key = key[10:]
    if key in FORMAT_SPECS:
        return FORMAT_SPECS[key]
    for s in FORMAT_SPECS.values():
        if key == s["type_name"].lower():
            return s
    raise KeyError(f"Bilinmeyen RQ formati: {fmt!r}")


# ---------------------------------------------------------------------------
# GGUF helpers
# ---------------------------------------------------------------------------

def tn(tensor) -> str:
    """GGUF tensor adini UTF-8 dizesi olarak dondurur."""
    n = tensor.name
    return n.decode("utf-8") if isinstance(n, (bytes, bytearray)) else str(n)


tensor_name = tn


def logical_shape(shape):
    """Sondaki 1 boyutlarini kirparak 2B mantiksal [cols(ne0), rows(ne1)] seklini dondurur."""
    dims = [int(x) for x in shape]
    while len(dims) > 2 and dims[-1] == 1:
        dims.pop()
    return dims


def read_rq_signs(reader, fmt) -> str:
    """GGUF basligindan rq.signs.rqN maskesini okur; yoksa varsayilan maskeyi dondurur."""
    spec = get_spec(fmt)
    key = f"rq.signs.{spec['fmt']}"
    for f in reader.fields.values():
        if f.name == key:
            val = f.contents()
            if isinstance(val, (bytes, bytearray)):
                val = val.decode("utf-8", errors="strict")
            if isinstance(val, str) and len(val) == 32 and all(c in "+-" for c in val):
                return val
            raise RuntimeError(f"Gecersiz {key} ustverisi: {val!r}")
    return spec["signs"]


def build_rotation_matrix(signs_str: str) -> np.ndarray:
    """Ortonormal WHT-32 + isaret dondurme matrisi F (32x32, float32).

    Ileri: w_rot = w_nat @ F.T   (F[a,i] = H[a,i] * signs[i])
    Ters:  w_nat = w_rot @ F     (F ortonormal: F^T F = I)
    """
    if len(signs_str) != 32 or any(c not in "+-" for c in signs_str):
        raise ValueError(f"Gecersiz isaret maskesi: {signs_str!r}")
    sg = np.array([1.0 if c == "+" else -1.0 for c in signs_str], dtype=np.float64)
    idx = np.arange(32, dtype=np.uint32)
    pop = np.zeros((32, 32), dtype=np.int32)
    for b in range(5):
        pop += (((idx[:, None] & idx[None, :]) >> b) & 1).astype(np.int32)
    H = np.where((pop & 1) != 0, -1.0, 1.0) / np.sqrt(32.0)
    F = H * sg[None, :]
    return F.astype(np.float32)


def _signs_f32(signs_str: str) -> np.ndarray:
    return np.array([1.0 if c == "+" else -1.0 for c in signs_str], dtype=np.float32)


# ---------------------------------------------------------------------------
# RQCOV1D covariance reader (natural-domain S -> format-rotated M = F S F^T)
# ---------------------------------------------------------------------------

def load_rqcov_rotated(rqcov_path, F: np.ndarray, selected=None) -> dict:
    """RQCOV1D yogun kovaryans dosyasini okuyup dondurulmus M = F S F^T matrislerini doner.

    Donen sozluk: {tensor_name: np.ndarray[(ng, 32, 32), float32]}
    selected verilirse yalnizca o tensor adlari hesaplanir (digerleri atlanir).
    """
    out = {}
    F64 = np.asarray(F, dtype=np.float64)
    tri_i, tri_j = np.triu_indices(32)
    with open(rqcov_path, "rb") as f:
        magic = f.read(8)
        if magic[:7] != b"RQCOV1D":
            raise RuntimeError(f"Beklenmeyen rqcov basligi: {magic!r}")
        n_tensors = struct.unpack("<I", f.read(4))[0]
        for _ in range(n_tensors):
            nl = struct.unpack("<I", f.read(4))[0]
            name = f.read(nl).decode("utf-8")
            K = struct.unpack("<q", f.read(8))[0]
            _ntok = struct.unpack("<Q", f.read(8))[0]
            _rms = struct.unpack("<f", f.read(4))[0]
            ng = K // 32
            tail_skip = ng * 32 * 4 + ng * 32 * 4 + ng * 4 + 128 * K * 2
            if selected is not None and name not in selected:
                f.seek(ng * 528 * 4 + tail_skip, 1)
                continue
            ut = np.frombuffer(f.read(ng * 528 * 4), dtype="<f4").reshape(ng, 528)
            f.seek(tail_skip, 1)
            S = np.zeros((ng, 32, 32), dtype=np.float64)
            S[:, tri_i, tri_j] = ut
            S[:, tri_j, tri_i] = ut
            M = np.matmul(np.matmul(F64, S), F64.T)
            M = 0.5 * (M + np.swapaxes(M, 1, 2))
            out[name] = M.astype(np.float32)
    return out


def damp_and_normalize_cov(M: np.ndarray, lambda_rel: float = 0.25) -> np.ndarray:
    """32x32 dondurulmus kovaryans matrisini sonumler ve ortalama ozdegerini 1.0 yapar."""
    M64 = np.asarray(M, dtype=np.float64)
    tr = np.trace(M64, axis1=-2, axis2=-1) / 32.0
    eye = np.eye(32, dtype=np.float64)
    valid = np.isfinite(tr) & (tr > 1e-30)
    tr_safe = np.where(valid, tr, 1.0)
    M_clean = np.where(valid[..., None, None], M64, eye)
    M_damp = M_clean + (lambda_rel * tr_safe)[..., None, None] * eye
    norm_tr = np.trace(M_damp, axis1=-2, axis2=-1) / 32.0
    M_norm = M_damp / np.maximum(norm_tr, 1e-30)[..., None, None]
    M_norm = 0.5 * (M_norm + np.swapaxes(M_norm, -1, -2))
    return M_norm.astype(np.float32)


def unit_normalize_M(M_raw: np.ndarray) -> np.ndarray:
    """Trace/32 = 1.0 olacak sekilde ham M matrisini normalize eder (gecersizde birime duser)."""
    M_raw = np.asarray(M_raw)
    if M_raw.ndim == 2:
        M_raw = M_raw[None, :, :]
    tr = np.trace(M_raw.astype(np.float64), axis1=1, axis2=2) / 32.0
    valid = np.isfinite(tr) & (tr > 1e-30)
    out = np.where(
        valid[:, None, None],
        M_raw.astype(np.float64) / np.where(valid, tr, 1.0)[:, None, None],
        np.eye(32, dtype=np.float64)[None, :, :],
    )
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Source GGUF tensor row loader (BF16 / F16 / F32 -> float32 [rows, cols])
# ---------------------------------------------------------------------------

def _source_kind(t) -> str:
    tt = getattr(t, "tensor_type", None)
    if tt is not None and hasattr(tt, "name"):
        return tt.name
    # Fallback for raw numpy-backed tensor descriptors
    dt = np.dtype(t.data.dtype)
    if dt == np.float32:
        return "F32"
    if dt == np.float16:
        return "F16"
    if dt == np.uint16:
        return "BF16"
    raise RuntimeError(f"Desteklenmeyen kaynak tensor tipi: {dt}")


def load_source_f32_rows(src_tensor, rows_idx, total_rows: int, cols: int) -> np.ndarray:
    """Kaynak GGUF tensorunun secili satirlarini (BF16/F16/F32) [n, cols] float32 okur."""
    idx = np.asarray(rows_idx, dtype=np.int64).reshape(-1)
    if idx.size and (idx.min() < 0 or idx.max() >= total_rows):
        raise IndexError("rows_idx aralik disi")
    n = idx.size
    kind = _source_kind(src_tensor)
    raw = src_tensor.data
    if kind == "BF16":
        if raw.dtype == np.uint8:
            arr = np.ascontiguousarray(raw).reshape(total_rows, cols * 2)
            sel = np.ascontiguousarray(arr[idx])
            u = np.frombuffer(sel.tobytes(), dtype="<u2").reshape(n, cols)
        else:
            arr = np.asarray(raw).reshape(total_rows, cols)
            u = np.ascontiguousarray(arr[idx]).view("<u2").reshape(n, cols)
        return np.ascontiguousarray((u.astype(np.uint32) << 16).view(np.float32), dtype=np.float32)
    if kind == "F16":
        if raw.dtype == np.uint8:
            arr = np.ascontiguousarray(raw).reshape(total_rows, cols * 2)
            sel = np.ascontiguousarray(arr[idx])
            a = np.frombuffer(sel.tobytes(), dtype="<f2").reshape(n, cols)
        else:
            arr = np.asarray(raw).reshape(total_rows, cols)
            a = np.ascontiguousarray(arr[idx])
        return np.ascontiguousarray(a.astype(np.float32), dtype=np.float32)
    if kind == "F32":
        if raw.dtype == np.uint8:
            arr = np.ascontiguousarray(raw).reshape(total_rows, cols * 4)
            sel = np.ascontiguousarray(arr[idx])
            a = np.frombuffer(sel.tobytes(), dtype="<f4").reshape(n, cols)
        else:
            arr = np.asarray(raw).reshape(total_rows, cols)
            a = np.ascontiguousarray(arr[idx])
        return np.ascontiguousarray(a, dtype=np.float32)
    raise RuntimeError(f"Desteklenmeyen kaynak tensor tipi: {kind}")


def load_source_f32(src_tensor, rows: int = None, cols: int = None) -> np.ndarray:
    """Kaynak GGUF tensorunu (BF16/F16/F32) [rows, cols] float32 olarak butunuyle okur."""
    if rows is None or cols is None:
        ls = logical_shape(src_tensor.shape)
        if len(ls) != 2:
            raise RuntimeError(f"2B olmayan kaynak tensor: {ls}")
        cols, rows = int(ls[0]), int(ls[1])
    kind = _source_kind(src_tensor)
    raw = src_tensor.data
    if kind == "BF16":
        if raw.dtype == np.uint8:
            u = np.frombuffer(np.ascontiguousarray(raw).tobytes(), dtype="<u2").reshape(rows, cols)
        else:
            u = np.asarray(raw).reshape(rows, cols).view("<u2")
        return np.ascontiguousarray((u.astype(np.uint32) << 16).view(np.float32), dtype=np.float32)
    if kind == "F16":
        if raw.dtype == np.uint8:
            a = np.frombuffer(np.ascontiguousarray(raw).tobytes(), dtype="<f2").reshape(rows, cols)
        else:
            a = np.asarray(raw).reshape(rows, cols)
        return np.ascontiguousarray(a.astype(np.float32), dtype=np.float32)
    if kind == "F32":
        if raw.dtype == np.uint8:
            a = np.frombuffer(np.ascontiguousarray(raw).tobytes(), dtype="<f4").reshape(rows, cols)
        else:
            a = np.asarray(raw).reshape(rows, cols)
        return np.ascontiguousarray(a, dtype=np.float32)
    raise RuntimeError(f"Desteklenmeyen kaynak tensor tipi: {kind}")


# ---------------------------------------------------------------------------
# Shared 6-bit scale/min (k4 layout) pack/unpack
# ---------------------------------------------------------------------------

def unpack_scales(scales_bytes) -> tuple:
    """12 B k4-style 6-bit scale/min -> (sc[nb,8], mn[nb,8]) uint8."""
    s = np.ascontiguousarray(scales_bytes, dtype=np.uint8).reshape(-1, K_SCALE_SIZE)
    nb = s.shape[0]
    sc = np.empty((nb, 8), dtype=np.uint8)
    mn = np.empty((nb, 8), dtype=np.uint8)
    sc[:, 0:4] = s[:, 0:4] & 63
    mn[:, 0:4] = s[:, 4:8] & 63
    sc[:, 4:8] = (s[:, 8:12] & 0x0F) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def pack_scales(sc, mn) -> np.ndarray:
    """(sc[nb,8], mn[nb,8]) uint8 -> 12 B k4-style 6-bit scale/min."""
    sc_u = np.clip(np.asarray(sc), 0, 63).astype(np.uint8).reshape(-1, 8)
    mn_u = np.clip(np.asarray(mn), 0, 63).astype(np.uint8).reshape(-1, 8)
    nb = sc_u.shape[0]
    s = np.zeros((nb, K_SCALE_SIZE), dtype=np.uint8)
    s[:, 0:4] = (sc_u[:, 0:4] & 63) | ((sc_u[:, 4:8] >> 4) << 6)
    s[:, 4:8] = (mn_u[:, 0:4] & 63) | ((mn_u[:, 4:8] >> 4) << 6)
    s[:, 8:12] = (sc_u[:, 4:8] & 0x0F) | ((mn_u[:, 4:8] & 0x0F) << 4)
    return s


def _unpack_dm(raw: np.ndarray, nb: int):
    d_f16 = raw[:, 0:2].copy().view("<f2").reshape(nb)
    dmin_f16 = raw[:, 2:4].copy().view("<f2").reshape(nb)
    return d_f16, dmin_f16


def _pack_dm(out: np.ndarray, d_f16, dmin_f16, nb: int):
    d = np.ascontiguousarray(np.asarray(d_f16).reshape(nb), dtype="<f2")
    dm = np.ascontiguousarray(np.asarray(dmin_f16).reshape(nb), dtype="<f2")
    out[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = dm.view(np.uint8).reshape(nb, 2)


# ---------------------------------------------------------------------------
# Generic block unpack / pack
# ---------------------------------------------------------------------------

def unpack_blocks(fmt, raw_u8: np.ndarray):
    """Raw blok baytlarini (NB, block_bytes) -> (d_f16, dmin_f16, sc, mn, q[NB,8,32]) acar."""
    spec = get_spec(fmt)
    bb = spec["block_bytes"]
    raw = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1, bb)
    nb = raw.shape[0]
    d_f16, dmin_f16 = _unpack_dm(raw, nb)
    sc, mn = unpack_scales(raw[:, 4:16])

    if spec["fmt"] == "rq4":
        qs = raw[:, 16:144].reshape(nb, 4, 32)
        q = np.empty((nb, 8, 32), dtype=np.uint8)
        q[:, 0::2, :] = qs & 0x0F
        q[:, 1::2, :] = qs >> 4
    elif spec["fmt"] == "rq3":
        hm = raw[:, 16:48]   # (nb, 32)
        qs = raw[:, 48:112]  # (nb, 64)
        q_flat = np.empty((nb, 256), dtype=np.uint8)
        for k in range(4):
            q_flat[:, k::4] = (qs >> np.uint8(2 * k)) & 3
        hi = np.empty((nb, 256), dtype=np.uint8)
        for k in range(8):
            hi[:, k::8] = (hm >> np.uint8(k)) & 1
        q_flat |= (hi << 2).astype(np.uint8)
        q = q_flat.reshape(nb, 8, 32)
    elif spec["fmt"] == "rq2":
        qs = raw[:, 16:80]  # (nb, 64)
        q_flat = np.empty((nb, 256), dtype=np.uint8)
        for k in range(4):
            q_flat[:, k::4] = (qs >> np.uint8(2 * k)) & 3
        q = q_flat.reshape(nb, 8, 32)
    else:  # pragma: no cover
        raise RuntimeError(f"Desteklenmeyen format: {spec['fmt']}")
    return d_f16, dmin_f16, sc, mn, q


def pack_blocks(fmt, d_f16, dmin_f16, sc, mn, q) -> np.ndarray:
    """Aciklamis bilesenleri (NB, block_bytes) uint8 ham baytlara bit-kesin paketler."""
    spec = get_spec(fmt)
    bb = spec["block_bytes"]
    q_arr = np.asarray(q)
    nb = int(q_arr.shape[0])
    out = np.zeros((nb, bb), dtype=np.uint8)
    _pack_dm(out, d_f16, dmin_f16, nb)
    out[:, 4:16] = pack_scales(sc, mn)
    q_u = np.clip(q_arr, 0, spec["nmax"]).astype(np.uint8).reshape(nb, 256)

    if spec["fmt"] == "rq4":
        q3 = q_u.reshape(nb, 8, 32)
        qs = (q3[:, 0::2, :] & 0x0F) | ((q3[:, 1::2, :] & 0x0F) << 4)
        out[:, 16:144] = qs.reshape(nb, 128)
    elif spec["fmt"] == "rq3":
        qs = np.zeros((nb, 64), dtype=np.uint8)
        hm = np.zeros((nb, 32), dtype=np.uint8)
        for k in range(4):
            qs |= ((q_u[:, k::4] & 3) << np.uint8(2 * k)).astype(np.uint8)
        for k in range(8):
            hm |= (((q_u[:, k::8] >> 2) & 1) << np.uint8(k)).astype(np.uint8)
        out[:, 16:48] = hm
        out[:, 48:112] = qs
    elif spec["fmt"] == "rq2":
        qs = np.zeros((nb, 64), dtype=np.uint8)
        for k in range(4):
            qs |= ((q_u[:, k::4] & 3) << np.uint8(2 * k)).astype(np.uint8)
        out[:, 16:80] = qs
    else:  # pragma: no cover
        raise RuntimeError(f"Desteklenmeyen format: {spec['fmt']}")
    return out


def dequant_rotated(d_f16, dmin_f16, sc, mn, q) -> np.ndarray:
    """Bloklari dondurulmus uzayda [NB, 8, 32] float32 olarak geri acar."""
    step = np.asarray(d_f16, dtype=np.float32).reshape(-1, 1) * np.asarray(sc, dtype=np.float32)
    off = np.asarray(dmin_f16, dtype=np.float32).reshape(-1, 1) * np.asarray(mn, dtype=np.float32)
    return step[:, :, None] * np.asarray(q, dtype=np.float32) - off[:, :, None]


def rht_inverse_rows(rot: np.ndarray, signs_str: str) -> np.ndarray:
    """C rq*_rht_inverse ile ayni float32 islem sirasinda FWHT tersini uygular.

    rot: (..., 32) dondurulmus degerler -> (..., 32) dogal uzay.
    """
    x = np.ascontiguousarray(rot, dtype=np.float32).reshape(-1, 32).copy()
    for step in (1, 2, 4, 8, 16):
        v = x.reshape(x.shape[0], 32 // (2 * step), 2, step)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        nv = np.empty_like(v)
        nv[:, :, 0, :] = a + b
        nv[:, :, 1, :] = a - b
        x = nv.reshape(-1, 32)
    norm = np.float32(1.0) / np.sqrt(np.float32(32.0))
    sg = _signs_f32(signs_str)
    x = x * (norm * sg)
    return x.astype(np.float32, copy=False)


def rht_forward_rows(nat: np.ndarray, signs_str: str) -> np.ndarray:
    """C rq*_rht_forward ile ayni float32 islem sirasinda FWHT ileri donusumu."""
    x = np.ascontiguousarray(nat, dtype=np.float32).reshape(-1, 32).copy()
    sg = _signs_f32(signs_str)
    x = x * sg
    for step in (1, 2, 4, 8, 16):
        v = x.reshape(x.shape[0], 32 // (2 * step), 2, step)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        nv = np.empty_like(v)
        nv[:, :, 0, :] = a + b
        nv[:, :, 1, :] = a - b
        x = nv.reshape(-1, 32)
    norm = np.float32(1.0) / np.sqrt(np.float32(32.0))
    return (x * norm).astype(np.float32, copy=False)


def dequant_natural_blocks(fmt, raw_u8: np.ndarray, signs_str: str = None) -> np.ndarray:
    """Raw bloklari dogal uzaya ([NB, 8, 32] float32) cevirir (C dequant ile ayni formul)."""
    spec = get_spec(fmt)
    if signs_str is None:
        signs_str = spec["signs"]
    d_f16, dmin_f16, sc, mn, q = unpack_blocks(fmt, raw_u8)
    rot = dequant_rotated(d_f16, dmin_f16, sc, mn, q)
    nb = rot.shape[0]
    nat = rht_inverse_rows(rot.reshape(nb * 8, 32), signs_str).reshape(nb, 8, 32)
    return nat


# ---------------------------------------------------------------------------
# C libggml-base quantizer / dequantizer bindings
# ---------------------------------------------------------------------------

_LIB_CACHE = {}


def find_ggml_lib(explicit=None) -> str:
    """libggml-base.so dosyasını explicit > env > repo veya kardeş build*/bin sırasıyla bulur."""
    cands = []
    if explicit:
        cands.append(str(explicit))
    for k in ("TQ_GGML_BASE_SO", "TQ_GGML_LIB"):
        v = os.environ.get(k)
        if v:
            cands.append(v)
    for base in (REPO_ROOT, REPO_ROOT.parent):
        for p in sorted(base.glob("build*/bin/libggml-base.so")):
            cands.append(str(p))
    for c in cands:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(f"libggml-base.so bulunamadi; denenen: {cands}")


def _load_lib(explicit=None):
    path = find_ggml_lib(explicit)
    key = str(Path(path).resolve())
    if key in _LIB_CACHE:
        return _LIB_CACHE[key], path
    last = None
    for p in [path]:
        try:
            lib = ctypes.CDLL(p)
            q = lib.ggml_quantize_chunk
            q.argtypes = [
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ]
            q.restype = ctypes.c_size_t
            for fmt in ("rq2", "rq3", "rq4"):
                fn = getattr(lib, f"dequantize_row_{fmt}")
                fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
                fn.restype = None
            _LIB_CACHE[key] = lib
            return lib, p
        except Exception as exc:  # pragma: no cover
            last = exc
    raise RuntimeError(f"libggml-base yuklenemedi ({path}): {last!r}")


def quantize_f32(fmt, W_f32: np.ndarray, lib_path=None) -> np.ndarray:
    """(nrows, cols) float32 agirliklari C ggml_quantize_chunk ile bloklara nicemler."""
    spec = get_spec(fmt)
    W = np.ascontiguousarray(W_f32, dtype=np.float32)
    if W.ndim != 2:
        raise ValueError(f"W_f32 2B olmali: {W.shape}")
    nrows, cols = W.shape
    if cols % QK_BLOCK != 0:
        raise ValueError(f"cols % 256 != 0: {cols}")
    nb_tot = nrows * (cols // QK_BLOCK)
    dst = np.empty((nb_tot, spec["block_bytes"]), dtype=np.uint8)
    lib, _ = _load_lib(lib_path)
    nbytes = lib.ggml_quantize_chunk(
        int(spec["type_id"]), W.ctypes.data, dst.ctypes.data, 0, nrows, cols, None
    )
    if int(nbytes) != dst.nbytes:
        raise RuntimeError(f"ggml_quantize_chunk beklenmeyen boyut: {nbytes} != {dst.nbytes}")
    return dst


def dequantize_c(fmt, raw_u8: np.ndarray, nrows: int, cols: int, lib_path=None) -> np.ndarray:
    """C dequantize_row_rqN ile dogal uzayda [nrows, cols] float32 geri acar (dogrulama icin)."""
    spec = get_spec(fmt)
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1)
    expect = nrows * (cols // QK_BLOCK) * spec["block_bytes"]
    if src.nbytes != expect:
        raise ValueError(f"Blok boyutu uyusmazligi: {src.nbytes} != {expect}")
    out = np.empty(nrows * cols, dtype=np.float32)
    lib, _ = _load_lib(lib_path)
    fn = getattr(lib, f"dequantize_row_{spec['fmt']}")
    fn(src.ctypes.data, out.ctypes.data, int(nrows * cols))
    return out.reshape(nrows, cols)


def c_signs_string(fmt, lib_path=None) -> str:
    """C kutuphanesindeki etkin rqN isaret maskesini 32 karakterlik dizge olarak doner."""
    spec = get_spec(fmt)
    lib, _ = _load_lib(lib_path)
    fn = getattr(lib, f"{spec['fmt']}_signs_ptr")
    fn.restype = ctypes.POINTER(ctypes.c_float)
    fn.argtypes = []
    arr = np.ctypeslib.as_array(fn(), shape=(32,)).copy()
    return "".join("+" if float(v) > 0.0 else "-" for v in arr)


# ---------------------------------------------------------------------------
# Generic GGUF target selection / patched writer / parity verifier
# ---------------------------------------------------------------------------

def select_targets(base_reader, fmt, cov_names=None, skip_embedding: bool = True):
    """Baz GGUF icindeki 2B hedef RQ tipi tensorsleri listeler."""
    spec = get_spec(fmt)
    out = []
    for t in base_reader.tensors:
        if t.tensor_type != spec["type_enum"]:
            continue
        name = tn(t)
        if not name.endswith(".weight"):
            continue
        if skip_embedding and (name == "token_embd.weight" or name.startswith("token_embd.")):
            continue
        ls = logical_shape(t.shape)
        if len(ls) != 2:
            continue
        cols, rows = ls[0], ls[1]
        if cols % QK_BLOCK != 0:
            continue
        if cov_names is not None and name not in cov_names:
            continue
        out.append({"name": name, "rows": int(rows), "cols": int(cols), "base_t": t})
    return out


def write_patched_gguf(base_reader, out_payloads: dict, out_path):
    """Baz GGUF ustverisini, sirasini ve hedef-disi tensorleri bayt-birebir koruyarak yeni GGUF yazar."""
    out_path = Path(out_path)
    arch = base_reader.fields["general.architecture"].contents()
    if isinstance(arch, bytes):
        arch = arch.decode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    writer = gguf.GGUFWriter(str(tmp_path), arch=str(arch), endianess=base_reader.endianess)
    writer.data_alignment = int(base_reader.alignment)
    for f in base_reader.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        st = f.types[-1] if vt == GGUFValueType.ARRAY else None
        writer.add_key_value(f.name, f.contents(), vt, sub_type=st)
    for t in base_reader.tensors:
        writer.add_tensor_info(
            tn(t),
            tuple(int(x) for x in t.data.shape),
            t.data.dtype,
            int(t.n_bytes),
            raw_dtype=t.tensor_type,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in base_reader.tensors:
        name = tn(t)
        if name in out_payloads:
            payload = np.ascontiguousarray(out_payloads[name], dtype=np.uint8).reshape(-1)
            if payload.nbytes != int(t.n_bytes):
                raise RuntimeError(f"Boyut uyusmazligi ({name}): {payload.nbytes} != {int(t.n_bytes)}")
            writer.write_tensor_data(payload)
        else:
            writer.write_tensor_data(np.ascontiguousarray(t.data).reshape(-1))
    writer.close()
    os.replace(tmp_path, out_path)


def verify_gguf_parity(base_path, out_path, target_names: set) -> dict:
    """Uretilen GGUF dosyasinin boyut, ustveri, tensor sirasi ve hedef-disi bayt ozdesligini dogrular."""
    base_path = Path(base_path)
    out_path = Path(out_path)
    sz_b = os.path.getsize(base_path)
    sz_o = os.path.getsize(out_path)
    rb = gguf.GGUFReader(str(base_path))
    ro = gguf.GGUFReader(str(out_path))
    names_b = [tn(t) for t in rb.tensors]
    names_o = [tn(t) for t in ro.tensors]
    non_target_ok = True
    types_ok = True
    for bt, ot in zip(rb.tensors, ro.tensors):
        if bt.tensor_type != ot.tensor_type or list(bt.shape) != list(ot.shape) or int(bt.n_bytes) != int(ot.n_bytes):
            types_ok = False
        if tn(bt) not in target_names:
            b = np.ascontiguousarray(bt.data).reshape(-1).view(np.uint8)
            o = np.ascontiguousarray(ot.data).reshape(-1).view(np.uint8)
            if not np.array_equal(b, o):
                non_target_ok = False
    meta_ok = True
    for k, f in rb.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        if k not in ro.fields or ro.fields[k].contents() != f.contents():
            meta_ok = False
            break
    ok = (sz_b == sz_o) and (names_b == names_o) and types_ok and non_target_ok and meta_ok
    return {
        "ok": bool(ok),
        "baseline_bytes": sz_b,
        "output_bytes": sz_o,
        "size_equal": sz_b == sz_o,
        "tensor_order_equal": names_b == names_o,
        "types_shapes_equal": types_ok,
        "non_target_identical": non_target_ok,
        "metadata_equal": meta_ok,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _build_synthetic_gguf(path: Path, fmt: str, rng: np.random.Generator):
    """Create a tiny GGUF with one target RQ tensor and one F32 non-target tensor."""
    spec = get_spec(fmt)
    tname = "blk.0.toy.weight"
    rows, cols = 2, 256
    W = rng.standard_normal((rows, cols)).astype(np.float32)
    raw = quantize_f32(fmt, W).reshape(-1)
    other = rng.standard_normal((2, 32)).astype(np.float32)
    writer = gguf.GGUFWriter(str(path), arch="rqtest")
    writer.add_key_value("rqtest.note", "codec-selftest", GGUFValueType.STRING)
    writer.add_key_value(f"rq.signs.{fmt}", spec["signs"], GGUFValueType.STRING)
    # add_tensor_info expects the byte shape for quantized uint8 payloads: (rows, row_bytes)
    row_bytes = (cols // spec["block_elems"]) * spec["block_bytes"]
    writer.add_tensor_info(tname, (rows, row_bytes), np.dtype(np.uint8), int(raw.nbytes), raw_dtype=spec["type_enum"])
    writer.add_tensor_info("blk.0.other.weight", (32, 2), np.dtype(np.float32), int(other.nbytes), raw_dtype=GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_tensor_data(raw)
    writer.write_tensor_data(np.ascontiguousarray(other).reshape(-1))
    writer.close()
    return tname, raw, other


def self_test(verbose: bool = True) -> bool:
    import shutil
    import tempfile

    rng = np.random.default_rng(20261227)
    lib_path = find_ggml_lib()
    if verbose:
        print(f"[codec] gguf_py={GGUF_PY_PATH}")
        print(f"[codec] lib={lib_path}")

    # Optional real-model check when RQ_LDLQ_TEST_MODEL is provided.
    qwen_path = os.environ.get("RQ_LDLQ_TEST_MODEL", "")
    real_rows = None
    if qwen_path and Path(qwen_path).exists():
        src_r = gguf.GGUFReader(qwen_path)
        src_map = {tn(t): t for t in src_r.tensors}
        t_real = src_map.get("blk.0.ffn_up.weight")
        if t_real is not None:
            ls = logical_shape(t_real.shape)
            cols, rows = int(ls[0]), int(ls[1])
            assert cols % 256 == 0 and rows >= 4
            idx = np.array([0, 1, 2, rows - 1], dtype=np.int64)
            rows_slice = load_source_f32_rows(t_real, idx, rows, cols)
            full = load_source_f32(t_real, rows, cols)
            assert np.array_equal(rows_slice, full[idx]), "load_source_f32_rows != full[idx]"
            real_rows = (t_real, idx, rows, cols, rows_slice)
            del src_r, src_map
    if real_rows is None:
        if verbose:
            print("[codec] real-model check skipped: set RQ_LDLQ_TEST_MODEL to a quantized GGUF")

    for fmt in ("rq2", "rq3", "rq4"):
        spec = get_spec(fmt)
        assert spec["block_elems"] == 256 and spec["block_bytes"] in (80, 112, 144)
        assert spec["nmax"] in (3, 7, 15)
        assert spec["type_id"] in (49, 48, 47)
        # signs metadata vs C
        c_signs = c_signs_string(fmt, lib_path)
        assert c_signs == spec["signs"], f"{fmt} C signs mismatch: {c_signs} != {spec['signs']}"
        # rotation matrix orthonormal
        F = build_rotation_matrix(spec["signs"])
        err_orth = float(np.max(np.abs(F.T.astype(np.float64) @ F.astype(np.float64) - np.eye(32))))
        assert err_orth < 1e-6, f"{fmt} F orth err {err_orth}"

        # 1) raw byte roundtrip (bit-exact) and code/sc range invariants
        raw_rand = rng.integers(0, 256, size=(96, spec["block_bytes"]), dtype=np.uint8)
        d, dm, sc, mn, q = unpack_blocks(fmt, raw_rand)
        assert d.shape == (96,) and dm.shape == (96,)
        assert sc.shape == (96, 8) and mn.shape == (96, 8) and q.shape == (96, 8, 32)
        assert int(sc.max()) <= 63 and int(mn.max()) <= 63 and int(q.max()) <= spec["nmax"]
        rep = pack_blocks(fmt, d, dm, sc, mn, q)
        assert np.array_equal(raw_rand, rep), f"{fmt} raw byte roundtrip mismatch"
        # 6-bit scale/min roundtrip independent of blocks
        sbytes = rng.integers(0, 256, size=(64, 12), dtype=np.uint8)
        sc2, mn2 = unpack_scales(sbytes)
        assert np.array_equal(sbytes, pack_scales(sc2, mn2)), f"{fmt} scale roundtrip mismatch"

        # 2) synthetic component dequant vs explicit formula (float64 reference)
        nb = 32
        d_s = rng.uniform(0.01, 2.0, size=nb).astype(np.float16)
        dm_s = rng.uniform(0.0, 1.0, size=nb).astype(np.float16)
        sc_s = rng.integers(0, 64, size=(nb, 8), dtype=np.uint8)
        mn_s = rng.integers(0, 64, size=(nb, 8), dtype=np.uint8)
        q_s = rng.integers(0, spec["nmax"] + 1, size=(nb, 8, 32), dtype=np.uint8)
        raw_syn = pack_blocks(fmt, d_s, dm_s, sc_s, mn_s, q_s)
        d_u, dm_u, sc_u, mn_u, q_u = unpack_blocks(fmt, raw_syn)
        assert np.array_equal(d_u.view(np.uint16), d_s.view(np.uint16))
        assert np.array_equal(dm_u.view(np.uint16), dm_s.view(np.uint16))
        assert np.array_equal(sc_u, sc_s) and np.array_equal(mn_u, mn_s) and np.array_equal(q_u, q_s)
        rot = dequant_rotated(d_u, dm_u, sc_u, mn_u, q_u)
        ref_rot = (
            d_u.astype(np.float64)[:, None, None]
            * sc_u.astype(np.float64)[:, :, None]
            * q_u.astype(np.float64)
            - dm_u.astype(np.float64)[:, None, None]
            * mn_u.astype(np.float64)[:, :, None]
        )
        err_syn = float(np.max(np.abs(rot.astype(np.float64) - ref_rot)))
        assert np.allclose(rot, ref_rot, rtol=1e-6, atol=1e-4), f"{fmt} synthetic dequant formula err {err_syn}"
        # inverse RHT vs explicit F matrix: w_nat = w_rot @ F (row-wise, F^T F = I)
        nat = rht_inverse_rows(rot.reshape(nb * 8, 32), spec["signs"]).reshape(nb, 8, 32)
        nat_f = np.einsum("nga,ai->ngi", rot, F)
        err_f = float(np.max(np.abs(nat - nat_f)))
        assert np.allclose(nat, nat_f, rtol=1e-5, atol=1e-4), f"{fmt} inverse RHT vs F err {err_f}"
        # forward RHT must invert it (roundtrip tolerance on synthetic magnitudes)
        back = rht_forward_rows(nat.reshape(nb * 8, 32), spec["signs"]).reshape(nb, 8, 32)
        assert np.allclose(back, rot, rtol=1e-4, atol=1e-3), f"{fmt} RHT roundtrip err"

        # 3) C quantize -> C dequant vs Python dequant on synthetic random rows
        W = rng.standard_normal((8, 512)).astype(np.float32)
        blocks = quantize_f32(fmt, W, lib_path)
        assert blocks.nbytes == 8 * (512 // 256) * spec["block_bytes"]
        # raw C blocks pack/unpack must be bit-exact
        comp = unpack_blocks(fmt, blocks)
        assert np.array_equal(pack_blocks(fmt, *comp), blocks), f"{fmt} C-block pack mismatch"
        c_out = dequantize_c(fmt, blocks, 8, 512, lib_path)
        py_nat = dequant_natural_blocks(fmt, blocks, spec["signs"]).reshape(8, 512)
        err_c = float(np.max(np.abs(c_out - py_nat)))
        assert np.isfinite(c_out).all()
        assert err_c < 1e-5, f"{fmt} C dequant synthetic mismatch {err_c}"

        # 4) real source rows -> C quantize -> C dequant vs Python dequant (isteğe bağlı model)
        err_real = float("nan")
        if real_rows is not None:
            t_real, idx, rows, cols, rows_slice = real_rows
            real_blocks = quantize_f32(fmt, rows_slice, lib_path)
            c_real = dequantize_c(fmt, real_blocks, len(idx), cols, lib_path)
            py_real = dequant_natural_blocks(fmt, real_blocks, spec["signs"]).reshape(len(idx), cols)
            err_real = float(np.max(np.abs(c_real - py_real)))
            assert np.isfinite(c_real).all()
            assert err_real < 1e-5, f"{fmt} C dequant real mismatch {err_real}"
            assert np.isfinite(py_real).all()
        if verbose:
            print(
                f"[codec] {spec['type_name']}: bytes={spec['block_bytes']} nmax={spec['nmax']} "
                f"orth={err_orth:.2e} syn_err={err_syn:.2e} rht_vs_F={err_f:.2e} "
                f"c_syn_maxabs={err_c:.2e} c_real_maxabs={err_real:.2e}"
            )

        # 5) patched GGUF writer/verifier roundtrip (tiny synthetic GGUF)
        tmpdir = Path(tempfile.mkdtemp(prefix=f"codec_selftest_{fmt}_"))
        try:
            base_gguf = tmpdir / "base.gguf"
            out_gguf = tmpdir / "patched.gguf"
            tname, raw_old, _other = _build_synthetic_gguf(base_gguf, fmt, rng)
            rbase = gguf.GGUFReader(str(base_gguf))
            assert read_rq_signs(rbase, fmt) == spec["signs"], f"{fmt} rq.signs metadata read mismatch"
            # new payload: different blocks of the same byte length (2 rows x 256 -> 2 blocks)
            W2 = rng.standard_normal((2, 256)).astype(np.float32)
            new_payload = quantize_f32(fmt, W2, lib_path).reshape(-1)
            assert new_payload.nbytes == raw_old.nbytes
            write_patched_gguf(rbase, {tname: new_payload}, out_gguf)
            par = verify_gguf_parity(base_gguf, out_gguf, {tname})
            assert par["ok"], f"{fmt} patched GGUF parity failed: {par}"
            rout = gguf.GGUFReader(str(out_gguf))
            out_map = {tn(t): t for t in rout.tensors}
            got = np.ascontiguousarray(out_map[tname].data).reshape(-1).view(np.uint8)
            assert np.array_equal(got, new_payload), f"{fmt} patched payload mismatch"
            assert out_map[tname].tensor_type == spec["type_enum"]
            assert "rqtest.note" in rout.fields
            del rbase, rout, out_map
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    # 6) RQCOV1D loader + rotated covariance invariants on the real dense covariance file
    cov_path = REPO_ROOT / "data" / "cov_08b_dense.rqcov"
    if cov_path.is_file():
        sel = {"blk.0.attn_gate.weight"}
        for fmt in ("rq2", "rq3", "rq4"):
            spec = get_spec(fmt)
            F = build_rotation_matrix(spec["signs"])
            cm = load_rqcov_rotated(str(cov_path), F, selected=sel)
            assert set(cm.keys()) == sel
            M = cm["blk.0.attn_gate.weight"]
            assert M.shape == (32, 32, 32), f"beklenmeyen cov sekli: {M.shape}"
            assert np.isfinite(M).all()
            assert float(np.max(np.abs(M - np.swapaxes(M, 1, 2)))) < 1e-5, "M simetrik degil"
            M_unit = unit_normalize_M(M)
            tr = np.trace(M_unit.astype(np.float64), axis1=1, axis2=2) / 32.0
            assert np.allclose(tr, 1.0, rtol=1e-5, atol=1e-5), "unit_normalize_M trace != 1"
            Md = damp_and_normalize_cov(M_unit, 0.25)
            assert Md.shape == M.shape and np.isfinite(Md).all()
        if verbose:
            print("[codec] RQCOV1D loader test pass (cov_08b_dense.rqcov, blk.0.attn_gate.weight)")

    if verbose:
        print("rq_multi_codec SELF-TEST PASS")
    return True


def main():
    import argparse
    ap = argparse.ArgumentParser(description="RQ2/RQ3/RQ4 bit-exact generic codec")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(verbose=True)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
