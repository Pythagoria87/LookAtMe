#!/usr/bin/env python3
"""quant_i8k: SmolLM2 -> int8 weights for the KleidiAI int8 x int8 path (rag/i8k, lib/libi8k.so).
  quant SRC_BF16_DIR PORTABLE_DIR [--smooth smooth_scales.pt]   (box) every linear W[N,K] in the blocks: <name> i8[N,K] + <name>.scale bf16[N]
        (per-channel symmetric, of W*s) + <name>.ainv bf16[K] (=1/s: SmoothQuant, x*ainv before the activation quantization).
        Embedding / tied LM head: plain int8 as in quant_int8.py (stays on torch._weight_int8pack_mm).
  pack PORTABLE_DIR DST_DIR [--only 'self_attn']   (phone) block linears -> <name>.i8k u8 (KleidiAI qsi8cxp4x4 packing, scales inside); [N,K] in metadata i8k_shapes."""
import ctypes, json, os, shutil, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_int4 import read_st, write_st, q8, DT

def cmd_quant(src, dst, smooth=None):
    os.makedirs(dst, exist_ok=True); hdr, get = read_st(os.path.join(src, 'model.safetensors'))
    S = torch.load(smooth) if smooth else {}; items = []
    for k in sorted(x for x in hdr if x != '__metadata__'):
        sh = hdr[k]['shape']
        if len(sh) != 2: items.append((k, torch.bfloat16, sh, lambda c, k=k: get(k))); continue
        s = S.get(k)
        def f(c, k=k, i=0, s=s):
            if c.get('k') != k:
                W = get(k).float(); c.clear(); c['k'] = k; c['v'] = q8(W * s[None] if s is not None else W)
            return c['v'][i]
        items += [(k, torch.int8, sh, lambda c, k=k, f=f: f(c, k, 0)), (k + '.scale', torch.bfloat16, [sh[0]], lambda c, k=k, f=f: f(c, k, 1))]
        if s is not None: items.append((k + '.ainv', torch.bfloat16, [sh[1]], lambda c, s=s: (1.0 / s).bfloat16()))
    write_st(os.path.join(dst, 'model.safetensors'), items, {'format': 'pt', 'quant': 'int8-per-channel' + ('+smoothquant' if S else '')})
    for fn in os.listdir(src):
        if fn.endswith('.json'): shutil.copy(os.path.join(src, fn), dst)
    print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')), 'bytes')

def lib():
    L = ctypes.CDLL(os.path.join(os.path.expanduser(os.environ.get('LLM_HOME', '~/llm')), 'lib', 'libi8k.so'))
    L.i8k_rhs_size.restype = ctypes.c_size_t; L.i8k_rhs_size.argtypes = [ctypes.c_size_t] * 2
    L.i8k_pack_rhs.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    L.i8k_mm.argtypes = [ctypes.c_size_t] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int]
    assert L.i8k_check() == 0
    return L

def cmd_pack(src, dst, only=''):
    sel = [x for x in only.split(';') if x]
    L = lib(); os.makedirs(dst, exist_ok=True); hdr, get = read_st(os.path.join(src, 'model.safetensors'))
    items = []; shapes = {}
    for k in sorted(x for x in hdr if x != '__metadata__'):
        pk = lambda n: '.layers.' in n and (not sel or any(x in n for x in sel))
        if k.endswith('.scale') and k[:-6] in hdr and pk(k[:-6]) and hdr[k[:-6]]['dtype'] == 'I8': continue
        if hdr[k]['dtype'] == 'I8' and pk(k):
            N, K = hdr[k]['shape']; shapes[k] = [N, K]
            def fp(c, k=k, N=N, K=K):
                out = torch.empty(L.i8k_rhs_size(N, K), dtype=torch.uint8); q = get(k).contiguous(); sc = get(k + '.scale').float().contiguous()
                L.i8k_pack_rhs(N, K, q.data_ptr(), sc.data_ptr(), out.data_ptr()); return out
            items.append((k + '.i8k', torch.uint8, [L.i8k_rhs_size(N, K)], fp)); continue
        items.append((k, DT[hdr[k]['dtype']], hdr[k]['shape'], lambda c, k=k: get(k)))
    meta = dict(hdr.get('__metadata__', {}), quant=hdr.get('__metadata__', {}).get('quant', 'int8') + ' (kleidiai qsi8cxp packed)', i8k_shapes=json.dumps(shapes))
    write_st(os.path.join(dst, 'model.safetensors'), items, meta)
    for fn in os.listdir(src):
        if fn.endswith('.json'): shutil.copy(os.path.join(src, fn), dst)
    print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')), 'bytes,', len(shapes), 'packed linears')

if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['quant']: o = dict(zip(a[3::2], a[4::2])); cmd_quant(a[1], a[2], o.get('--smooth'))
    elif a[:1] == ['pack']: o = dict(zip(a[3::2], a[4::2])); cmd_pack(a[1], a[2], o.get('--only', ''))
    else: print(__doc__); sys.exit(2)
