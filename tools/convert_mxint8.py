#!/usr/bin/env python3
"""Convert BF16/F16 GGUF tensors to GGML_TYPE_MXINT8 (signed int8 + 8-bit E4M4-style scale, 33B/32).

Encoding:
  block = 32 two's-complement int8 codes followed by one 8-bit scale byte.
  scale byte s = (e << 4) | m  ->  scale = (1 + m/16) * 2^(e - 19), e=0..15, m=0..15.
  For each block the converter searches neighboring scale bytes around absmax/127
  and picks the one minimizing block MSE, then rounds q = clip(rint(w/scale), -127, 127).
"""
import json, os, sys
import numpy as np
import gguf
import gguf.quants as gq
MX = 152
gq.GGML_QUANT_SIZES[MX] = (32, 33)
E0 = 19

def words_from_raw(raw):
    return np.ascontiguousarray(raw).view(np.uint16).reshape(-1)

def enc_scale_byte(s_ideal):
    l = np.log2(np.maximum(s_ideal, 1e-30), dtype=np.float32) + E0
    e = np.clip(np.floor(l), 0, 15).astype(np.int32)
    frac = np.clip(np.exp2(l - e), 1.0, 2.0)
    m = np.clip(np.rint((frac - 1.0) * 16.0), 0, 16).astype(np.int32)
    inc = m >= 16
    e = np.where(inc, e + 1, e)
    m = np.where(inc, 0, m)
    e = np.clip(e, 0, 15)
    return ((e << 4) | m).astype(np.int32)

def dec_scale_byte(sc):
    sc = np.asarray(sc, dtype=np.int32)
    e = (sc >> 4) & 15
    m = sc & 15
    bits = (((e - E0 + 127).astype(np.int32)) << 23) | (m << 19)
    return bits.view(np.float32)

def quant_block(W, offsets=(-2, -1, 0, 1, 2)):
    W = np.asarray(W, dtype=np.float32)
    absmax = np.max(np.abs(W), axis=1)
    s_ideal = np.where(absmax > 0, absmax / 127.0, 1.0).astype(np.float32)
    base = enc_scale_byte(s_ideal)
    best_mse = np.full(W.shape[0], np.inf, dtype=np.float32)
    best_sc = np.zeros(W.shape[0], dtype=np.uint8)
    best_codes = np.zeros(W.shape, dtype=np.uint8)
    best_dec = np.zeros(W.shape, dtype=np.float32)
    for off in offsets:
        sc = np.clip(base + off, 0, 255).astype(np.uint8)
        scale = dec_scale_byte(sc)[:, None]
        q = np.clip(np.rint(W / scale), -127.0, 127.0)
        d = q * scale
        mse = np.mean((d - W) ** 2, axis=1)
        upd = mse < best_mse
        if upd.any():
            best_mse[upd] = mse[upd]
            best_sc[upd] = sc[upd]
            best_codes[upd] = (q[upd].astype(np.int8).view(np.uint8))
            best_dec[upd] = d[upd]
    return best_codes, best_sc, best_dec

def quant_tensor(words, nrows, k, control=False):
    nb = k // 32
    flat = np.asarray(words, dtype=np.uint16).reshape(nrows, k).reshape(-1, 32)
    codes = np.zeros((flat.shape[0], 32), dtype=np.uint8)
    scales = np.zeros(flat.shape[0], dtype=np.uint8)
    dec = np.zeros(flat.shape, dtype=np.float32)
    step = 32768
    for s in range(0, flat.shape[0], step):
        e = min(flat.shape[0], s + step)
        b = flat[s:e]
        wf = ((b.astype(np.uint32) << 16).view(np.float32)).astype(np.float32)
        c, sc, d = quant_block(wf)
        codes[s:e] = c; scales[s:e] = sc; dec[s:e] = d
    if control:
        u = dec.astype(np.float32).view(np.uint32)
        lsb = (u >> 16) & 1
        u2 = u + 0x7FFF + lsb
        dec_words = (u2 >> 16).astype(np.uint16).reshape(nrows, k)
        return dec_words
    code_rows = codes.reshape(nrows, nb, 32)
    scale_rows = scales.reshape(nrows, nb)
    packed = np.concatenate([code_rows, scale_rows[:, :, None]], axis=2).reshape(nrows, nb * 33)
    return packed

mode = sys.argv[1]
IN, OUT = sys.argv[2], sys.argv[3]
assert mode in ("candidate", "control")
exclude_embed = os.environ.get("MX_KEEP_EMBD", "0") == "1"
reader = gguf.GGUFReader(IN)
arch = reader.fields["general.architecture"].contents()
writer = gguf.GGUFWriter(OUT, arch=arch, endianess=reader.endianess)
for field in reader.fields.values():
    if field.name == "general.architecture" or field.name.startswith("GGUF."):
        continue
    vt = field.types[0]
    st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), vt, sub_type=st)

payloads = []
conv = 0
for t in reader.tensors:
    raw = t.data
    eligible = (t.tensor_type.name in ("BF16", "F16") and len(t.shape) == 2 and
                not (exclude_embed and t.name in ("token_embd.weight", "output.weight")))
    if eligible:
        nrows = int(raw.shape[0])
        k = int(raw.shape[1]) // 2 if t.tensor_type.name == "BF16" else int(raw.shape[1])
        if k % 32 == 0:
            if t.tensor_type.name == "BF16":
                words = words_from_raw(raw)
            else:
                f = np.asarray(raw, dtype=np.float32)
                u = f.view(np.uint32); lsb = (u >> 16) & 1; u2 = u + 0x7FFF + lsb
                words = (u2 >> 16).astype(np.uint16).reshape(-1)
            out = quant_tensor(words, nrows, k, control=(mode == "control"))
            if mode == "candidate":
                payloads.append((t.name, MX, out.shape, np.dtype(np.uint8), out.reshape(-1)))
            else:
                db = np.ascontiguousarray(out.astype(np.dtype('<u2'))).view(np.uint8)
                payloads.append((t.name, int(t.tensor_type), db.shape, np.dtype(np.uint8), db.reshape(-1)))
            conv += 1
            continue
    payloads.append((t.name, int(t.tensor_type), raw.shape, raw.dtype, raw.reshape(-1)))

for name, typ, shape, dtype, data in payloads:
    writer.add_tensor_info(name, shape, dtype, data.nbytes, raw_dtype=typ)
writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_ti_data_to_file()
for _, _, _, _, data in payloads:
    writer.write_tensor_data(data)
writer.close()
print(json.dumps({"mode": mode, "out": OUT, "converted": conv,
                  "out_tensor_bytes": int(sum(p[4].nbytes for p in payloads))}, indent=2))
