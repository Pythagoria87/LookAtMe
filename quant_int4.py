#!/usr/bin/env python3
"""quant_int4: SmolLM2 bf16 safetensors -> int4 weight-only (symmetric, group 64, activation-aware scales) mixed with int8.
Two steps, because torch's CPU int4 kernel packs weights in an arch-specific layout:
  quant SRC_DIR PORTABLE_DIR [--awq awq_scales.pt] [--int8 'layers.0.;layers.1.;layers.22.;layers.23.;o_proj']   (box: heavy part)
      int4 linear W[N,K]: <name>.q4 u8[N,K/2] (2 per byte, low nibble = even k, value q+8), <name>.scale f16[N,K/64],
                          <name>.ainv bf16[K] (1/awq scale: x is multiplied by it before the matmul)   W*awq ~= q*scale
      int8 linear (the --int8 matches) and the tied embedding/LM head: <name> i8[N,K] + <name>.scale bf16[N] (as quant_int8.py)
  pack PORTABLE_DIR DST_DIR [--kleidi 'subst;subst']   (phone: torch._convert_weight_to_int4pack_for_cpu -> <name>.q4p + <name>.sz bf16[K/64,N,2];
      linears matching --kleidi instead get <name>.q4k = torch._dyn_quant_pack_4bit_weight (KleidiAI, int8 dynamic activations; [N,K] in metadata))
DST_DIR/model.safetensors is what rag/smol_server.py mmaps. Streams tensor by tensor."""
import json, os, shutil, struct, sys, mmap
import torch
G = 64
DT = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'I8': torch.int8, 'U8': torch.uint8}
NM = {torch.bfloat16: 'BF16', torch.float16: 'F16', torch.int8: 'I8', torch.uint8: 'U8', torch.float32: 'F32'}

def read_st(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n))
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); base = 8 + n
    def get(k):
        a, b = hdr[k]['data_offsets']; dt = DT[hdr[k]['dtype']]
        return torch.frombuffer(bytearray(mm[base + a:base + b]), dtype=dt).view(hdr[k]['shape'])
    return hdr, get

def write_st(path, items, meta):
    """items: list of (name, tensor) produced lazily twice? no: list of (name, dtype, shape, fn) -> two passes (header, data)."""
    out = {'__metadata__': meta}; off = 0
    for k, dt, sh, _ in items:
        nb = torch.Size(sh).numel() * torch.tensor([], dtype=dt).element_size()
        out[k] = {'dtype': NM[dt], 'shape': list(sh), 'data_offsets': [off, off + nb]}; off += nb
    h = json.dumps(out, separators=(',', ':')).encode(); h += b' ' * (-len(h) % 8)
    tmp = path + '.part'
    with open(tmp, 'wb') as o:
        o.write(struct.pack('<Q', len(h))); o.write(h)
        cache = {}
        for k, dt, sh, fn in items:
            t = fn(cache); assert t.dtype == dt and tuple(t.shape) == tuple(sh), (k, t.dtype, t.shape, dt, sh)
            o.write(t.contiguous().view(torch.uint8).numpy().tobytes() if t.dtype in (torch.bfloat16, torch.float16) else t.contiguous().numpy().tobytes())
    os.replace(tmp, path)

def q8(W):
    s = (W.abs().amax(1) / 127).clamp(min=1e-8).bfloat16()
    return (W / s.float()[:, None]).round().clamp(-127, 127).to(torch.int8), s

def q4(W):
    N, K = W.shape; Wg = W.view(N, K // G, G)
    s = (Wg.abs().amax(-1) / 7.5).clamp(min=1e-8).bfloat16().float()   # bf16-exact scale (the kernel takes bf16)
    q = ((Wg / s[..., None]).round().clamp(-8, 7) + 8).to(torch.uint8).view(N, K)
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous(), s.half()

def cmd_quant(src, dst, awq_path=None, int8_spec='layers.0.;layers.1.;layers.22.;layers.23.;o_proj'):
    os.makedirs(dst, exist_ok=True)
    hdr, get = read_st(os.path.join(src, 'model.safetensors'))
    awq = torch.load(awq_path) if awq_path else {}
    keep8 = [s for s in int8_spec.split(';') if s]
    items = []
    for k in sorted(x for x in hdr if x != '__metadata__'):
        sh = hdr[k]['shape']
        if len(sh) != 2:
            items.append((k, torch.bfloat16, sh, lambda c, k=k: get(k))); continue
        N, K = sh
        if k == 'model.embed_tokens.weight' or any(s in k for s in keep8):
            def f8(c, k=k, i=0):
                if c.get('k') != k: c.clear(); c['k'] = k; c['v'] = q8(get(k).float())
                return c['v'][i]
            items += [(k, torch.int8, sh, lambda c, k=k, f=f8: f(c, k, 0)), (k + '.scale', torch.bfloat16, [N], lambda c, k=k, f=f8: f(c, k, 1))]
        else:
            s_awq = awq.get(k)
            def f4(c, k=k, i=0, s_awq=s_awq):
                if c.get('k') != k:
                    W = get(k).float()
                    if s_awq is not None: W = W * s_awq[None]
                    c.clear(); c['k'] = k; c['v'] = q4(W)
                return c['v'][i]
            items += [(k + '.q4', torch.uint8, [N, K // 2], lambda c, k=k, f=f4: f(c, k, 0)), (k + '.scale', torch.float16, [N, K // G], lambda c, k=k, f=f4: f(c, k, 1))]
            if s_awq is not None:
                items.append((k + '.ainv', torch.bfloat16, [K], lambda c, s=s_awq: (1.0 / s).bfloat16()))
    write_st(os.path.join(dst, 'model.safetensors'), items, {'format': 'pt', 'quant': 'int4-g64-sym-awq-portable', 'group_size': str(G), 'int8': int8_spec})
    for fn in os.listdir(src):
        if fn.endswith('.json'): shutil.copy(os.path.join(src, fn), dst)
    print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')), 'bytes')

def unpack4(p):
    N, K2 = p.shape; q = torch.empty(N, K2 * 2, dtype=torch.int32)
    q[:, 0::2] = (p & 15).int(); q[:, 1::2] = (p >> 4).int(); return q

SHP = {}
def cmd_pack(src, dst, kleidi=''):
    kl = [x for x in kleidi.split(';') if x]; shapes = {}
    os.makedirs(dst, exist_ok=True)
    hdr, get = read_st(os.path.join(src, 'model.safetensors')); meta = hdr.get('__metadata__', {})
    items = []
    for k in sorted(x for x in hdr if x != '__metadata__'):
        if k.endswith('.q4'):
            n = k[:-3]; N, K2 = hdr[k]['shape']; K = K2 * 2
            if any(x in n for x in kl):
                shapes[n] = [N, K]
                def fk(c, k=k, n=n, N=N, K=K):
                    return torch.ops.aten._dyn_quant_pack_4bit_weight(get(k), get(n + '.scale').float().reshape(-1).bfloat16(), None, G, K, N)
                if (N, K, 'k') not in SHP: SHP[(N, K, 'k')] = tuple(torch.ops.aten._dyn_quant_pack_4bit_weight(torch.zeros(N, K // 2, dtype=torch.uint8), torch.ones(N * K // G).bfloat16(), None, G, K, N).shape)
                items.append((n + '.q4k', torch.uint8, SHP[(N, K, 'k')], fk)); continue
            def fp(c, k=k):
                return torch.ops.aten._convert_weight_to_int4pack_for_cpu(unpack4(get(k)), 1)
            if (N, K) not in SHP: SHP[(N, K)] = tuple(torch.ops.aten._convert_weight_to_int4pack_for_cpu(torch.zeros(N, K, dtype=torch.int32), 1).shape)
            shp = SHP[(N, K)]
            def fsz(c, n=n):
                s = get(n + '.scale').float().t().contiguous()            # [K/G, N]
                return torch.stack([s, torch.zeros_like(s)], -1).bfloat16()   # zero point 0: W = (q - 8) * scale
            items += [(n + '.q4p', torch.uint8, shp, fp), (n + '.sz', torch.bfloat16, [K // G, N, 2], fsz)]
        elif k.endswith('.scale') and (k[:-6] + '.q4') in hdr:
            continue
        else:
            items.append((k, DT[hdr[k]['dtype']], hdr[k]['shape'], lambda c, k=k: get(k)))
    meta = dict(meta, quant='int4-g64-sym-awq (torch cpu int4pack / kleidiai) + int8', q4k_shapes=json.dumps(shapes), kleidi=kleidi)
    write_st(os.path.join(dst, 'model.safetensors'), items, meta)
    for fn in os.listdir(src):
        if fn.endswith('.json'): shutil.copy(os.path.join(src, fn), dst)
    print('wrote', dst, os.path.getsize(os.path.join(dst, 'model.safetensors')), 'bytes')

if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == 'quant':
        o = dict(zip(a[3::2], a[4::2])); cmd_quant(a[1], a[2], o.get('--awq'), o.get('--int8', 'layers.0.;layers.1.;layers.22.;layers.23.;o_proj'))
    elif a and a[0] == 'pack': o = dict(zip(a[3::2], a[4::2])); cmd_pack(a[1], a[2], o.get('--kleidi', ''))
    else: print(__doc__); sys.exit(2)
