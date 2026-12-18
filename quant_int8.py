#!/usr/bin/env python3
"""quant_int8: bf16 safetensors (one file or sharded with model.safetensors.index.json) -> int8 weight-only safetensors.
Every 2-D weight W[N,K] becomes  <name> int8[N,K]  +  <name>.scale bf16[N]  (per-output-channel symmetric, W ~= int8 * scale).
Norms and MoE routers (*router*) stay bf16; lm_head.weight is dropped when tie_word_embeddings is true.
Tensors are written in name order, so each MoE expert's down/gate/up (+scales) sit next to each other in the file (mmap pages in
only the experts used). Streams tensor by tensor (peak RAM ~ one tensor in fp32). usage: quant_int8.py SRC_DIR DST_DIR"""
import json, os, shutil, struct, sys, mmap
import torch
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
cfg = json.load(open(os.path.join(src, 'config.json')))
idx = os.path.join(src, 'model.safetensors.index.json')
files = sorted(set(json.load(open(idx))['weight_map'].values())) if os.path.exists(idx) else ['model.safetensors']
hdr = {}
for fn in files:
    f = open(os.path.join(src, fn), 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n))
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    for k, v in h.items():
        if k != '__metadata__': hdr[k] = dict(v, mm=mm, base=8 + n)
if cfg.get('tie_word_embeddings') and 'lm_head.weight' in hdr and 'model.embed_tokens.weight' in hdr: del hdr['lm_head.weight']
q8 = lambda k: len(hdr[k]['shape']) == 2 and 'router' not in k
names = sorted(hdr)
out = {'__metadata__': {'format': 'pt', 'quant': 'int8-weight-only-per-channel', 'source': cfg.get('_name_or_path') or cfg.get('model_name') or os.path.basename(src.rstrip('/'))}}
off = 0
for k in names:
    sh = hdr[k]['shape']
    if q8(k):
        out[k] = {'dtype': 'I8', 'shape': sh, 'data_offsets': [off, off + sh[0] * sh[1]]}; off += sh[0] * sh[1]
        out[k + '.scale'] = {'dtype': 'BF16', 'shape': [sh[0]], 'data_offsets': [off, off + 2 * sh[0]]}; off += 2 * sh[0]
    else:
        nb = hdr[k]['data_offsets'][1] - hdr[k]['data_offsets'][0]
        out[k] = {'dtype': hdr[k]['dtype'], 'shape': sh, 'data_offsets': [off, off + nb]}; off += nb
h = json.dumps(out, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 8)
tmp = os.path.join(dst, 'model.safetensors.part')
with open(tmp, 'wb') as o:
    o.write(struct.pack('<Q', len(h))); o.write(h)
    for k in names:
        e = hdr[k]; a, b = e['data_offsets']; sh = e['shape']; mm = e['mm']; base = e['base']
        if not q8(k):
            o.write(mm[base + a:base + b]); continue
        W = torch.frombuffer(mm, dtype=torch.bfloat16, count=(b - a) // 2, offset=base + a).view(sh).float()
        s = (W.abs().amax(1) / 127).clamp(min=1e-8).bfloat16()
        q = (W / s.float()[:, None]).round().clamp(-127, 127).to(torch.int8)
        o.write(q.numpy().tobytes()); o.write(s.view(torch.int16).numpy().tobytes())
        del W, q
os.replace(tmp, os.path.join(dst, 'model.safetensors'))
for fn in os.listdir(src):
    if fn.endswith('.json') and not fn.endswith('index.json'): shutil.copy(os.path.join(src, fn), dst)
print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')), 'bytes,', len(names), 'tensors')
