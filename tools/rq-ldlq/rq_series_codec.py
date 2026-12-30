#!/usr/bin/env python3
"""Bit-exact unified codec for the RQ family (RQ2/RQ3/RQ3P16/RQ4/RQFP4/RQ6/RQ8).

Supports legacy RQ2/RQ3/RQ4 (via rq_multi_codec.py) plus:
  RQ3P16 (type 148, 124 B/256, 16x16 affine 0..7, 6-bit sc/min),
  RQFP4  (type  50,  40 B/64, 2x32 FP16 affine 0..15),
  RQ6    (type 154, 210 B/256, Q6_K layout, 16x16 symmetric -32..31),
  RQ8    (type 153,  34 B/32,  Q8_0 layout, 32 symmetric -127..127).
"""
from __future__ import annotations
import ctypes, os, sys
from pathlib import Path
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS))
import rq_multi_codec as old

gguf = old.gguf
GGMLQuantizationType = old.GGMLQuantizationType
GGUFValueType = old.GGUFValueType
tn = old.tn
logical_shape = old.logical_shape
build_rotation_matrix = old.build_rotation_matrix
rht_forward_rows = old.rht_forward_rows
rht_inverse_rows = old.rht_inverse_rows

RQ6_SIGNS = "+++--++--++---+++-++++-+------+-"
SIGNS_KEY = {
    'rq2': 'rq2', 'rq3': 'rq3', 'rq4': 'rq4',
    'rq3p16': 'rq3', 'rqfp4': 'rq4', 'rq6': 'rq6', 'rq8': 'rq4',
}
DEFAULT_SIGNS = {
    'rq2': old.DEFAULT_SIGNS['rq2'],
    'rq3': old.DEFAULT_SIGNS['rq3'],
    'rq4': old.DEFAULT_SIGNS['rq4'],
    'rq3p16': old.DEFAULT_SIGNS['rq3'],
    'rqfp4': old.DEFAULT_SIGNS['rq4'],
    'rq6': RQ6_SIGNS,
    'rq8': old.DEFAULT_SIGNS['rq4'],
}

FORMAT_SPECS = {
    'rq2': dict(fmt='rq2', type_id=49, type_name='RQ2', type_enum=GGMLQuantizationType.RQ2,
                block_elems=256, block_bytes=80, nmax=3, dynamic_block=256, group_size=32, n_groups=8,
                family='affine', signs=DEFAULT_SIGNS['rq2'], legacy=True),
    'rq3': dict(fmt='rq3', type_id=48, type_name='RQ3', type_enum=GGMLQuantizationType.RQ3,
                block_elems=256, block_bytes=112, nmax=7, dynamic_block=256, group_size=32, n_groups=8,
                family='affine', signs=DEFAULT_SIGNS['rq3'], legacy=True),
    'rq4': dict(fmt='rq4', type_id=47, type_name='RQ4', type_enum=GGMLQuantizationType.RQ4,
                block_elems=256, block_bytes=144, nmax=15, dynamic_block=256, group_size=32, n_groups=8,
                family='affine', signs=DEFAULT_SIGNS['rq4'], legacy=True),
    'rq3p16': dict(fmt='rq3p16', type_id=148, type_name='RQ3P16', type_enum=GGMLQuantizationType.RQ3P16,
                   block_elems=256, block_bytes=124, nmax=7, dynamic_block=256, group_size=16, n_groups=16,
                   family='affine', signs=DEFAULT_SIGNS['rq3p16'], legacy=False),
    'rqfp4': dict(fmt='rqfp4', type_id=50, type_name='RQFP4', type_enum=GGMLQuantizationType.RQFP4,
                  block_elems=64, block_bytes=40, nmax=15, dynamic_block=32, group_size=32, n_groups=1,
                  family='affine', signs=DEFAULT_SIGNS['rqfp4'], legacy=False),
    'rq6': dict(fmt='rq6', type_id=154, type_name='RQ6', type_enum=GGMLQuantizationType.RQ6,
                block_elems=256, block_bytes=210, nmax=63, dynamic_block=256, group_size=16, n_groups=16,
                family='symmetric_center32', signs=DEFAULT_SIGNS['rq6'], legacy=False),
    'rq8': dict(fmt='rq8', type_id=153, type_name='RQ8', type_enum=GGMLQuantizationType.RQ8,
                block_elems=32, block_bytes=34, nmax=127, dynamic_block=32, group_size=32, n_groups=1,
                family='symmetric_signed', signs=DEFAULT_SIGNS['rq8'], legacy=False),
}


def get_spec(fmt) -> dict:
    if isinstance(fmt, dict):
        return fmt
    if isinstance(fmt, (int, np.integer)):
        for s in FORMAT_SPECS.values():
            if int(s['type_id']) == int(fmt):
                return s
        raise KeyError(f'Bilinmeyen RQ tip id: {fmt}')
    key = str(fmt).strip().lower()
    if key.startswith('ggml_type_'):
        key = key[10:]
    if key in FORMAT_SPECS:
        return FORMAT_SPECS[key]
    for s in FORMAT_SPECS.values():
        if key == s['type_name'].lower():
            return s
    raise KeyError(f'Bilinmeyen RQ formati: {fmt!r}')


def read_rq_signs(reader, fmt) -> str:
    spec = get_spec(fmt)
    key = f"rq.signs.{SIGNS_KEY[spec['fmt']]}"
    for f in reader.fields.values():
        if f.name == key:
            val = f.contents()
            if isinstance(val, (bytes, bytearray)):
                val = val.decode('utf-8', errors='strict')
            if isinstance(val, str) and len(val) == 32 and all(c in '+-' for c in val):
                return val
            raise RuntimeError(f'Gecersiz {key} ustverisi: {val!r}')
    return spec['signs']


def _u16_le_bytes(bits):
    b = np.ascontiguousarray(bits, dtype='<u2')
    return b.view(np.uint8).reshape(b.shape + (2,))


def _bytes_u16(arr):
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    return a.copy().view('<u2').reshape(a.shape[:-1] + (a.shape[-1] // 2,))


def _pack6(vals, n=32):
    """(..., n) uint8 6-bit values -> (..., 3*n/4) little-endian bitstream."""
    vals = np.ascontiguousarray(vals, dtype=np.uint8)
    bits = np.empty(vals.shape + (6,), dtype=np.uint8)
    for b in range(6):
        bits[..., b] = (vals >> b) & 1
    flat = bits.reshape(vals.shape[:-1] + (6 * n,))
    nb = (6 * n) // 8
    out = np.zeros(vals.shape[:-1] + (nb,), dtype=np.uint16)
    for k in range(8):
        out |= flat.reshape(vals.shape[:-1] + (nb, 8))[..., k].astype(np.uint16) << k
    return out.astype(np.uint8)


def _unpack6(data, n=32):
    arr = np.ascontiguousarray(data, dtype=np.uint8)
    nb = arr.shape[-1]
    bits = np.unpackbits(arr, axis=-1, bitorder='little')
    bits = bits.reshape(arr.shape[:-1] + (n, 6))
    vals = np.zeros(arr.shape[:-1] + (n,), dtype=np.uint8)
    for b in range(6):
        vals |= (bits[..., b] << b).astype(np.uint8)
    return vals


# ---------- new format pack/unpack ----------
def pack_rq3p16(d_bits, dm_bits, sc, mn, q):
    d = np.ascontiguousarray(d_bits).reshape(-1)
    dm = np.ascontiguousarray(dm_bits).reshape(-1)
    M = d.shape[0]
    sc = np.ascontiguousarray(sc, dtype=np.uint8).reshape(M, 16)
    mn = np.ascontiguousarray(mn, dtype=np.uint8).reshape(M, 16)
    q = np.ascontiguousarray(q, dtype=np.uint8).reshape(M, 256)
    out = np.zeros((M, 124), dtype=np.uint8)
    out[:, 0:2] = _u16_le_bytes(d)
    out[:, 2:4] = _u16_le_bytes(dm)
    out[:, 4:28] = _pack6(np.concatenate([sc, mn], axis=1), 32)
    qs = np.zeros((M, 64), dtype=np.uint8)
    for k in range(4):
        qs |= ((q[:, k::4] & 3) << (2 * k)).astype(np.uint8)
    hm = np.zeros((M, 32), dtype=np.uint8)
    for k in range(8):
        hm |= (((q[:, k::8] >> 2) & 1) << k).astype(np.uint8)
    out[:, 28:60] = hm
    out[:, 60:124] = qs
    return out


def unpack_rq3p16(raw):
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 124)
    M = raw.shape[0]
    d = _bytes_u16(raw[:, 0:2]).reshape(M)
    dm = _bytes_u16(raw[:, 2:4]).reshape(M)
    scmn = _unpack6(raw[:, 4:28], 32)
    sc = scmn[:, :16].copy(); mn = scmn[:, 16:].copy()
    hm = raw[:, 28:60]; qs = raw[:, 60:124]
    q = np.empty((M, 256), dtype=np.uint8)
    for k in range(4):
        q[:, k::4] = (qs >> (2 * k)) & 3
    hi = np.empty((M, 256), dtype=np.uint8)
    for k in range(8):
        hi[:, k::8] = (hm >> k) & 1
    q |= (hi << 2).astype(np.uint8)
    return dict(d_bits=d, dm_bits=dm, sc=sc, mn=mn, q=q)


def pack_rq6(d_bits, scales, q):
    d = np.ascontiguousarray(d_bits).reshape(-1)
    M = d.shape[0]
    sc = np.ascontiguousarray(scales, dtype=np.int8).reshape(M, 16)
    q = np.ascontiguousarray(q, dtype=np.uint8).reshape(M, 256)
    qr = q.reshape(M, 2, 4, 32)
    q1, q2, q3, q4 = qr[:, :, 0, :], qr[:, :, 1, :], qr[:, :, 2, :], qr[:, :, 3, :]
    ql_lo = ((q1 & 15) | ((q3 & 15) << 4)).astype(np.uint8)
    ql_hi = ((q2 & 15) | ((q4 & 15) << 4)).astype(np.uint8)
    ql = np.concatenate([ql_lo, ql_hi], axis=-1).reshape(M, 128)
    qh = ((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6)).astype(np.uint8).reshape(M, 64)
    out = np.zeros((M, 210), dtype=np.uint8)
    out[:, 0:128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sc.view(np.uint8)
    out[:, 208:210] = _u16_le_bytes(d)
    return out


def unpack_rq6(raw):
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 210)
    M = raw.shape[0]
    ql = raw[:, 0:128].reshape(M, 2, 64)
    qh = raw[:, 128:192].reshape(M, 2, 32)
    q = np.empty((M, 2, 4, 32), dtype=np.uint8)
    for h in range(2):
        lo = ql[:, h, :32]; hi = ql[:, h, 32:]; qh_h = qh[:, h, :]
        q[:, h, 0, :] = (lo & 15) | ((qh_h & 3) << 4)
        q[:, h, 1, :] = (hi & 15) | (((qh_h >> 2) & 3) << 4)
        q[:, h, 2, :] = (lo >> 4) | (((qh_h >> 4) & 3) << 4)
        q[:, h, 3, :] = (hi >> 4) | (((qh_h >> 6) & 3) << 4)
    sc = raw[:, 192:208].copy().view(np.int8).reshape(M, 16)
    d = _bytes_u16(raw[:, 208:210]).reshape(M)
    return dict(d_bits=d, scales=sc, q=q.reshape(M, 256))


def pack_rqfp4(d_bits, dm_bits, q):
    d = np.ascontiguousarray(d_bits).reshape(-1, 2)
    dm = np.ascontiguousarray(dm_bits).reshape(-1, 2)
    M = d.shape[0]
    q = np.ascontiguousarray(q, dtype=np.uint8).reshape(M, 2, 32)
    qs = ((q[:, :, 0::2] & 15) | ((q[:, :, 1::2] & 15) << 4)).astype(np.uint8).reshape(M, 32)
    out = np.zeros((M, 40), dtype=np.uint8)
    out[:, 0:4] = _u16_le_bytes(d).reshape(M, 4)
    out[:, 4:8] = _u16_le_bytes(dm).reshape(M, 4)
    out[:, 8:40] = qs
    return out


def unpack_rqfp4(raw):
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 40)
    M = raw.shape[0]
    d = _bytes_u16(raw[:, 0:4]).reshape(M, 2)
    dm = _bytes_u16(raw[:, 4:8]).reshape(M, 2)
    qs = raw[:, 8:40].reshape(M, 2, 16)
    q = np.empty((M, 2, 32), dtype=np.uint8)
    q[:, :, 0::2] = qs & 15
    q[:, :, 1::2] = qs >> 4
    return dict(d_bits=d, dm_bits=dm, q=q)


def pack_rq8(d_bits, q_signed):
    d = np.ascontiguousarray(d_bits).reshape(-1)
    q = np.ascontiguousarray(q_signed, dtype=np.int16).reshape(-1, 32)
    # Preserve exact signed bytes on raw-codec roundtrip; the Col-1 encoder
    # itself always clips its quantization codes to [-127, 127].
    q = q.astype(np.int8)
    M = d.shape[0]
    out = np.zeros((M, 34), dtype=np.uint8)
    out[:, 0:2] = _u16_le_bytes(d)
    out[:, 2:34] = q.view(np.uint8)
    return out


def unpack_rq8(raw):
    raw = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, 34)
    M = raw.shape[0]
    d = _bytes_u16(raw[:, 0:2]).reshape(M)
    q = raw[:, 2:34].copy().view(np.int8).reshape(M, 32)
    return dict(d_bits=d, q=q)


def unpack_blocks(fmt, raw):
    fmt = get_spec(fmt)['fmt']
    if fmt in ('rq2', 'rq3', 'rq4'):
        d, dm, sc, mn, q = old.unpack_blocks(fmt, raw)
        # Eski yardımcı float16 döndürür; ortak arayüz ham uint16 bit alanı bekler.
        d_bits = np.ascontiguousarray(d).view(np.uint16)
        dm_bits = np.ascontiguousarray(dm).view(np.uint16)
        return dict(d_bits=d_bits, dm_bits=dm_bits, sc=sc, mn=mn, q=q)
    if fmt == 'rq3p16':
        return unpack_rq3p16(raw)
    if fmt == 'rqfp4':
        return unpack_rqfp4(raw)
    if fmt == 'rq6':
        return unpack_rq6(raw)
    if fmt == 'rq8':
        return unpack_rq8(raw)
    raise KeyError(fmt)


def pack_blocks(fmt, comp):
    fmt = get_spec(fmt)['fmt']
    if fmt in ('rq2', 'rq3', 'rq4'):
        d = np.ascontiguousarray(comp['d_bits'], dtype=np.uint16).view(np.float16)
        dm = np.ascontiguousarray(comp['dm_bits'], dtype=np.uint16).view(np.float16)
        return old.pack_blocks(fmt, d, dm, comp['sc'], comp['mn'], comp['q'])
    if fmt == 'rq3p16':
        return pack_rq3p16(comp['d_bits'], comp['dm_bits'], comp['sc'], comp['mn'], comp['q'])
    if fmt == 'rqfp4':
        return pack_rqfp4(comp['d_bits'], comp['dm_bits'], comp['q'])
    if fmt == 'rq6':
        return pack_rq6(comp['d_bits'], comp['scales'], comp['q'])
    if fmt == 'rq8':
        return pack_rq8(comp['d_bits'], comp['q'])
    raise KeyError(fmt)


def _f16_to_f32(bits):
    return np.ascontiguousarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def dequant_rotated(fmt, raw):
    fmt = get_spec(fmt)['fmt']
    if fmt in ('rq2', 'rq3', 'rq4'):
        d, dm, sc, mn, q = old.unpack_blocks(fmt, raw)
        return old.dequant_rotated(d, dm, sc, mn, q).reshape(-1, 256)
    if fmt == 'rq3p16':
        c = unpack_rq3p16(raw)
        d = _f16_to_f32(c['d_bits'])[:, None]
        dm = _f16_to_f32(c['dm_bits'])[:, None]
        sc = c['sc'].astype(np.float32); mn = c['mn'].astype(np.float32)
        q = c['q'].reshape(-1, 16, 16).astype(np.float32)
        step = d * sc; off = dm * mn
        return (step[:, :, None] * q - off[:, :, None]).reshape(-1, 256)
    if fmt == 'rq6':
        c = unpack_rq6(raw)
        d = _f16_to_f32(c['d_bits'])[:, None]
        step = d * c['scales'].astype(np.float32)
        q = c['q'].reshape(-1, 16, 16).astype(np.float32) - 32.0
        return (step[:, :, None] * q).reshape(-1, 256)
    if fmt == 'rqfp4':
        c = unpack_rqfp4(raw)
        d = _f16_to_f32(c['d_bits'])  # (M,2)
        dm = _f16_to_f32(c['dm_bits'])
        q = c['q'].astype(np.float32)
        return (d[:, :, None] * q - dm[:, :, None]).reshape(-1, 64)
    if fmt == 'rq8':
        c = unpack_rq8(raw)
        d = _f16_to_f32(c['d_bits'])[:, None]
        q = c['q'].astype(np.float32)
        return (d * q).reshape(-1, 32)
    raise KeyError(fmt)


def dequant_natural(fmt, raw, signs_str=None):
    fmt_s = get_spec(fmt)
    if signs_str is None:
        signs_str = fmt_s['signs']
    if fmt_s['fmt'] in ('rq2', 'rq3', 'rq4'):
        return old.dequant_natural_blocks(fmt_s['fmt'], raw, signs_str).reshape(-1, 256)
    rot = dequant_rotated(fmt_s['fmt'], raw)
    nat = rht_inverse_rows(rot.reshape(-1, 32), signs_str)
    return nat.reshape(rot.shape)


# ---------- C library bindings ----------
_LIB_CACHE = {}


def find_ggml_lib(explicit=None):
    cands = []
    if explicit: cands.append(str(explicit))
    for k in ('TQ_GGML_BASE_SO', 'TQ_GGML_LIB'):
        if os.environ.get(k): cands.append(os.environ[k])
    # Önce repo içi, sonra repo ile aynı seviyedeki build*/bin dizinlerini tara.
    for base in (REPO_ROOT, REPO_ROOT.parent):
        for p in sorted(base.glob('build*/bin/libggml-base.so')):
            cands.append(str(p))
    for c in cands:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(f'libggml-base.so bulunamadi: {cands}')


def find_blockfit_lib(explicit=None):
    """librq_blockfit.so dosyasını explicit > RQ_BLOCKFIT_SO > repo veya kardeş build*/bin sırasıyla bulur."""
    cands = []
    if explicit: cands.append(str(explicit))
    v = os.environ.get('RQ_BLOCKFIT_SO')
    if v: cands.append(v)
    for base in (REPO_ROOT, REPO_ROOT.parent):
        for p in sorted(base.glob('build*/bin/librq_blockfit.so')):
            cands.append(str(p))
    for c in cands:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(f'librq_blockfit.so bulunamadi: {cands}')


def _load_lib(explicit=None):
    path = find_ggml_lib(explicit)
    key = str(Path(path).resolve())
    if key in _LIB_CACHE:
        return _LIB_CACHE[key], path
    lib = ctypes.CDLL(path)
    q = lib.ggml_quantize_chunk
    q.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    q.restype = ctypes.c_size_t
    names = ['rq2', 'rq3', 'rq4', 'rq3p16', 'rqfp4', 'rq6', 'rq8']
    for nm in names:
        fn = getattr(lib, f'dequantize_row_{nm}')
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = None
    for nm in ['rq2_signs_ptr', 'rq3_signs_ptr', 'rq4_signs_ptr', 'rq6_signs_ptr']:
        if hasattr(lib, nm):
            fn = getattr(lib, nm)
            fn.argtypes = []
            fn.restype = ctypes.POINTER(ctypes.c_float)
    _LIB_CACHE[key] = lib
    return lib, path


def quantize_f32(fmt, W_f32, lib_path=None):
    spec = get_spec(fmt)
    W = np.ascontiguousarray(W_f32, dtype=np.float32)
    nrows, cols = W.shape
    if cols % spec['block_elems']:
        raise ValueError(f"cols % {spec['block_elems']} != 0: {cols}")
    nb = nrows * (cols // spec['block_elems'])
    dst = np.empty((nb, spec['block_bytes']), dtype=np.uint8)
    lib, _ = _load_lib(lib_path)
    nbytes = lib.ggml_quantize_chunk(int(spec['type_id']), W.ctypes.data, dst.ctypes.data, 0, nrows, cols, None)
    if int(nbytes) != dst.nbytes:
        raise RuntimeError(f'ggml_quantize_chunk beklenmeyen boyut: {nbytes} != {dst.nbytes}')
    return dst


def dequantize_c(fmt, raw_u8, nrows, cols, lib_path=None):
    spec = get_spec(fmt)
    src = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(-1)
    expect = nrows * (cols // spec['block_elems']) * spec['block_bytes']
    if src.nbytes != expect:
        raise ValueError(f'Blok boyutu uyusmazligi: {src.nbytes} != {expect}')
    out = np.empty(nrows * cols, dtype=np.float32)
    lib, _ = _load_lib(lib_path)
    fn = getattr(lib, f"dequantize_row_{spec['fmt']}")
    fn(src.ctypes.data, out.ctypes.data, int(nrows * cols))
    return out.reshape(nrows, cols)


def c_signs_string(fmt, lib_path=None):
    spec = get_spec(fmt)
    fn_name = {'rq2': 'rq2_signs_ptr', 'rq3': 'rq3_signs_ptr', 'rq4': 'rq4_signs_ptr',
               'rq3p16': 'rq3_signs_ptr', 'rqfp4': 'rq4_signs_ptr',
               'rq6': 'rq6_signs_ptr', 'rq8': 'rq4_signs_ptr'}[spec['fmt']]
    lib, _ = _load_lib(lib_path)
    fn = getattr(lib, fn_name)
    arr = np.ctypeslib.as_array(fn(), shape=(32,)).copy()
    return ''.join('+' if float(v) > 0 else '-' for v in arr)


def write_patched_gguf(base_reader, payloads, out_path):
    return old.write_patched_gguf(base_reader, payloads, out_path)


def verify_gguf_parity(base_path, out_path, target_names):
    return old.verify_gguf_parity(base_path, out_path, target_names)


def find_libblockfit_series():
    return Path(find_blockfit_lib())
