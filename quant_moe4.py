#!/usr/bin/env python3
"""quant_moe4: SmallThinker (MoE) -> int4 experts + int8 everything else, each expert page-aligned.
  quant HF_DIR PORTABLE_DIR   (box; bf16 model.safetensors or shards + index; SmallThinker, GraniteMoe, LFM2-MoE, dense Llama:
                              tensor names canonicalised by smol_server.canon, fused Granite experts split per expert): experts .q4/.scale (quant_int4.q4: sym g64), other 2-D weights int8 + .scale
                              (quant_int8 convention), routers + norms bf16, tied lm_head dropped.
  pack PORTABLE_DIR DST_DIR [--i8k 'self_attn']   (phone; arch-specific): expert .q4 -> .q4k (torch._dyn_quant_pack_4bit_weight, KleidiAI W4A8);
                              header padded to 4096 and pad.N tensors inserted so every expert's up/gate/down block starts on a
                              4096-byte page (mmap pages in / prefetch only routed experts). meta: group_size, q4k_shapes.
                              --i8k: int8 linears whose name contains one of the ';'-separated parts -> .i8k (KleidiAI W8A8, lib/libi8k.so;
                              meta i8k_shapes), as quant_i8k.py pack does for SmolLM2.
  pack-x86 PORTABLE_DIR DST_DIR  (box benchmarks; x86 has no KleidiAI): expert .q4 -> .q4p + .sz (torch int4pack, W4A16, the
                              same int4 weights), same page alignment.
Every tensor starts on a 64-byte boundary (x86 int8/int4 kernels), expert blocks on 4096. Streams tensor by tensor."""
import json, os, re, shutil, struct, sys, mmap
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_int4 import q4, q8, read_st, G, DT, NM
PG = 4096
EXP = re.compile(r'model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.')

def write_aligned(path, items, meta):
    """items: (name, dtype, shape, fn(cache)->tensor). Expert blocks start on PG boundaries (pad.N U8 tensors fill gaps)."""
    nb = lambda dt, sh: torch.Size(sh).numel() * torch.tensor([], dtype=dt).element_size()
    lay = []; off = 0; cur = None; npad = 0
    for k, dt, sh, fn in items:
        m = EXP.match(k); blk = m.groups() if m else None
        if blk and blk != cur and off % PG:
            p = PG - off % PG; lay.append(('pad.%d' % npad, torch.uint8, [p], lambda c, p=p: torch.zeros(p, dtype=torch.uint8))); npad += 1; off += p
        elif off % 64:
            p = 64 - off % 64; lay.append(('pad.%d' % npad, torch.uint8, [p], lambda c, p=p: torch.zeros(p, dtype=torch.uint8))); npad += 1; off += p
        cur = blk; lay.append((k, dt, sh, fn)); off += nb(dt, sh)
    out = {'__metadata__': meta}; off = 0
    for k, dt, sh, _ in lay:
        out[k] = {'dtype': NM[dt], 'shape': list(sh), 'data_offsets': [off, off + nb(dt, sh)]}; off += nb(dt, sh)
    h = json.dumps(out, separators=(',', ':')).encode(); h += b' ' * (-(8 + len(h)) % PG)
    tmp = path + '.part'
    with open(tmp, 'wb') as o:
        o.write(struct.pack('<Q', len(h))); o.write(h); cache = {}
        for k, dt, sh, fn in lay:
            t = fn(cache); assert t.dtype == dt and tuple(t.shape) == tuple(sh), (k, t.dtype, t.shape, dt, sh)
            o.write(t.contiguous().view(torch.uint8).numpy().tobytes() if t.dtype in (torch.bfloat16, torch.float16) else t.contiguous().numpy().tobytes())
    os.replace(tmp, path); return npad

def cmd_quant(src, dst):
    from smol_server import load_dir, canon
    os.makedirs(dst, exist_ok=True)
    cfg = json.load(open(os.path.join(src, 'config.json')))
    w, _mm = load_dir(src); w.pop('__metadata__'); w = canon(w, cfg)
    get = lambda k: w[k]
    shape = lambda k: list(w[k].shape)
    names = sorted(k for k in w if not (k == 'lm_head.weight' and cfg.get('tie_word_embeddings', True) and 'model.embed_tokens.weight' in w))
    items = []
    for k in names:
        sh = shape(k)
        if len(sh) != 2 or 'router' in k:   # norms, routers, LFM2 conv kernels [H,1,3] (bf16), expert_bias (fp32 kept: it decides routing)
            dt = torch.float32 if w[k].dtype == torch.float32 else torch.bfloat16
            items.append((k, dt, sh, lambda c, k=k, dt=dt: get(k).to(dt).contiguous())); continue
        N, K = sh; four = bool(EXP.match(k))
        def f(c, k=k, i=0, four=four):
            if c.get('k') != k: c.clear(); c['k'] = k; c['v'] = (q4 if four else q8)(get(k).float())
            return c['v'][i]
        if four: items += [(k + '.q4', torch.uint8, [N, K // 2], lambda c, k=k, f=f: f(c, k, 0)), (k + '.scale', torch.float16, [N, K // G], lambda c, k=k, f=f: f(c, k, 1))]
        else: items += [(k, torch.int8, sh, lambda c, k=k, f=f: f(c, k, 0)), (k + '.scale', torch.bfloat16, [N], lambda c, k=k, f=f: f(c, k, 1))]
    n = write_aligned(os.path.join(dst, 'model.safetensors'), items, {'format': 'pt', 'quant': 'moe4-portable: experts int4 sym g%d, rest int8' % G, 'group_size': str(G)})
    for fn in os.listdir(src):
        if (fn.endswith('.json') and not fn.endswith('index.json')) or fn.endswith('.jinja'): shutil.copy(os.path.join(src, fn), dst)
    print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')) >> 20, 'MB,', n, 'pads')

def cmd_pack(src, dst, i8k=''):
    os.makedirs(dst, exist_ok=True)
    hdr, get = read_st(os.path.join(src, 'model.safetensors')); meta = dict(hdr.get('__metadata__', {}))
    items = []; shapes = {}; SHP = {}; i8s = {}; sel = [x for x in i8k.split(';') if x]; L8 = None
    if sel:
        from quant_i8k import lib; L8 = lib()
    pk = lambda n: bool(sel) and '.layers.' in n and any(x in n for x in sel) and hdr[n]['dtype'] == 'I8' and len(hdr[n]['shape']) == 2
    for k in sorted(x for x in hdr if x != '__metadata__' and not x.startswith('pad.')):
        if sel and k.endswith('.scale') and k[:-6] in hdr and pk(k[:-6]): continue
        if sel and pk(k):
            N, K = hdr[k]['shape']; i8s[k] = [N, K]
            def fp(c, k=k, N=N, K=K):
                out = torch.empty(L8.i8k_rhs_size(N, K), dtype=torch.uint8); q = get(k).contiguous(); sc = get(k + '.scale').float().contiguous()
                L8.i8k_pack_rhs(N, K, q.data_ptr(), sc.data_ptr(), out.data_ptr()); return out
            items.append((k + '.i8k', torch.uint8, [L8.i8k_rhs_size(N, K)], fp)); continue
        if k.endswith('.q4'):
            n = k[:-3]; N, K2 = hdr[k]['shape']; K = K2 * 2; shapes[n] = [N, K]
            if (N, K) not in SHP: SHP[(N, K)] = tuple(torch.ops.aten._dyn_quant_pack_4bit_weight(torch.zeros(N, K // 2, dtype=torch.uint8), torch.ones(N * K // G).bfloat16(), None, G, K, N).shape)
            items.append((n + '.q4k', torch.uint8, SHP[(N, K)], lambda c, k=k, n=n, N=N, K=K: torch.ops.aten._dyn_quant_pack_4bit_weight(get(k), get(n + '.scale').float().reshape(-1).bfloat16(), None, G, K, N)))
        elif k.endswith('.scale') and (k[:-6] + '.q4') in hdr: continue
        else: items.append((k, DT[hdr[k]['dtype']], hdr[k]['shape'], lambda c, k=k: get(k)))
    meta.update(quant='moe4: experts int4 g%d KleidiAI q4k (W4A8), rest int8' % G + (' (i8k W8A8: %s)' % i8k if sel else ''), q4k_shapes=json.dumps(shapes))
    if sel: meta['i8k_shapes'] = json.dumps(i8s)
    n = write_aligned(os.path.join(dst, 'model.safetensors'), items, meta)
    for fn in os.listdir(src):
        if fn.endswith('.json'): shutil.copy(os.path.join(src, fn), dst)
    print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')) >> 20, 'MB,', n, 'pads')

def cmd_pack_x86(src, dst):
    from quant_int4 import unpack4
    os.makedirs(dst, exist_ok=True)
    hdr, get = read_st(os.path.join(src, 'model.safetensors')); meta = dict(hdr.get('__metadata__', {}))
    items = []; SHP = {}
    for k in sorted(x for x in hdr if x != '__metadata__' and not x.startswith('pad.')):
        if k.endswith('.q4'):
            n = k[:-3]; N, K2 = hdr[k]['shape']; K = K2 * 2
            if (N, K) not in SHP: SHP[(N, K)] = tuple(torch.ops.aten._convert_weight_to_int4pack_for_cpu(torch.zeros(N, K, dtype=torch.int32), 1).shape)
            def fsz(c, n=n):
                s = get(n + '.scale').float().t().contiguous()
                return torch.stack([s, torch.zeros_like(s)], -1).bfloat16()   # zero 0: W = (q - 8) * scale
            items += [(n + '.q4p', torch.uint8, SHP[(N, K)], lambda c, k=k: torch.ops.aten._convert_weight_to_int4pack_for_cpu(unpack4(get(k)), 1)),
                      (n + '.sz', torch.bfloat16, [K // G, N, 2], fsz)]
        elif k.endswith('.scale') and (k[:-6] + '.q4') in hdr: continue
        else: items.append((k, DT[hdr[k]['dtype']], hdr[k]['shape'], lambda c, k=k: get(k)))
    meta.update(quant='moe4: experts int4 g%d torch int4pack (x86 box, W4A16), rest int8' % G)
    n = write_aligned(os.path.join(dst, 'model.safetensors'), items, meta)
    for fn in os.listdir(src):
        if fn.endswith('.json') or fn.endswith('.jinja'): shutil.copy(os.path.join(src, fn), dst)
    print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')) >> 20, 'MB,', n, 'pads')

if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == 'quant': cmd_quant(a[1], a[2])
    elif len(a) in (3, 5) and a[0] == 'pack': cmd_pack(a[1], a[2], a[4] if len(a) == 5 and a[3] == '--i8k' else '')
    elif len(a) == 3 and a[0] == 'pack-x86': cmd_pack_x86(a[1], a[2])
    else: print(__doc__); sys.exit(2)
