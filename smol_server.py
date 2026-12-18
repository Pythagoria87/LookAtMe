#!/usr/bin/env python3
"""smol_server: dap's chat server for SmolLM2-1.7B-Instruct (official Safetensors, bf16) on plain PyTorch.
Speaks the subset of the llama-server HTTP API that dap uses, so rag/*.py is unchanged:
  GET /health   POST /tokenize {content}   POST /completion {prompt, n_predict, temperature, top_k, top_p, min_p, seed, stop, cache_prompt}
  POST /slots/0?action=save|restore {filename}   (saved prompt-prefix KV cache, files in --slot-save-path)
Weights are memory-mapped straight from model.safetensors (file-backed pages, no copy). bf16 weights, int8 weight-only
(<name> int8 + <name>.scale bf16, from quant_int8.py) via torch._weight_int8pack_mm, or int4 (quant_int4.py: <name>.q4p packed
+ <name>.sz bf16 scales, group from the file metadata, optional <name>.ainv activation scale) via torch._weight_int4pack_mm_for_cpu.
KV cache: int8 with one fp16 scale per (layer, head, token).
Binds 127.0.0.1 only. One request at a time (parallel 1)."""
import argparse, json, mmap, os, re, select, socket, struct, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import regex, unicodedata
import torch
import torch.nn.functional as F
try:
    import scthinker_speedup as SP   # SCThinker speedup: per-step timings (kill switch SPEEDUP=0)
except Exception:
    SP = None

# ---------- tokenizer: byte-level BPE from tokenizer.json (Digits(individual) + ByteLevel pre-tokenizer) ----------
def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))

class Tokenizer:
    PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    DIG = None
    def __init__(self, path):
        t = json.load(open(path, encoding='utf-8'))
        self.vocab = t['model']['vocab']
        m = t['model']['merges']
        self.ranks = {tuple(x.split(' ', 1) if isinstance(x, str) else x): i for i, x in enumerate(m)}
        self.special = {a['content']: a['id'] for a in t['added_tokens']}; self.sids = set(self.special.values())
        # pre-tokenizer from tokenizer.json: a Split regex (Qwen/SmallThinker) replaces the GPT-2 pattern + Digits split (SmolLM2)
        pt = t.get('pre_tokenizer') or {}
        for e in (pt.get('pretokenizers') or [pt]):
            if e.get('type') == 'Split' and 'Regex' in (e.get('pattern') or {}): self.PAT = regex.compile(e['pattern']['Regex'])
            if e.get('type') == 'Digits': self.DIG = regex.compile(r'(\p{N})' if e.get('individual_digits') else r'(\p{N}+)')
        self.nfc = (t.get('normalizer') or {}).get('type') == 'NFC'
        self.inv = {v: k for k, v in self.vocab.items()}
        self.inv.update({v: k for k, v in self.special.items()})
        self.b2u = _bytes_to_unicode(); self.u2b = {v: k for k, v in self.b2u.items()}
        self.sp_re = regex.compile('(' + '|'.join(regex.escape(s) for s in sorted(self.special, key=len, reverse=True)) + ')')
        self.cache = {}
    def _bpe(self, w):
        if w in self.cache: return self.cache[w]
        parts = list(w)
        while len(parts) > 1:
            best = min(((self.ranks.get((parts[i], parts[i + 1]), 1 << 30), i) for i in range(len(parts) - 1)))
            if best[0] == 1 << 30: break
            i = best[1]; parts[i:i + 2] = [parts[i] + parts[i + 1]]
        ids = [self.vocab[p] for p in parts]
        if len(self.cache) < 20000: self.cache[w] = ids   # cap: ~a few MB
        return ids
    def encode(self, text):
        out = []
        for seg in self.sp_re.split(text):
            if not seg: continue
            if seg in self.special: out.append(self.special[seg]); continue
            if self.nfc: seg = unicodedata.normalize('NFC', seg)
            for piece in (self.DIG.split(seg) if self.DIG else (seg,)):
                if not piece: continue
                for w in self.PAT.findall(piece):
                    out.extend(self._bpe(''.join(self.b2u[b] for b in w.encode('utf-8'))))
        return out
    def decode_bytes(self, ids):
        b = bytearray()
        for i in ids:
            s = self.inv.get(i, '')
            if i in self.sids: b += s.encode('utf-8')
            else: b += bytes(self.u2b[c] for c in s)
        return bytes(b)

# ---------- weights: mmap'd safetensors ----------
DT = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32, 'I8': torch.int8, 'U8': torch.uint8}
def load_safetensors(path):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n))
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)   # private: pages stay file-backed (evictable) until written; we never write
    base = 8 + n; out = {'__metadata__': hdr.get('__metadata__', {})}
    for k, v in hdr.items():
        if k == '__metadata__': continue
        a, b = v['data_offsets']; dt = DT[v['dtype']]
        t = torch.frombuffer(mm, dtype=dt, count=(b - a) // torch.tensor([], dtype=dt).element_size(), offset=base + a)
        out[k] = t.view(v['shape'])
    return out, mm

def load_dir(d):
    # one model.safetensors (our quantized builds) or HF shards + model.safetensors.index.json (bf16 baselines)
    p = os.path.join(d, 'model.safetensors')
    if os.path.exists(p): return load_safetensors(p)
    w = {'__metadata__': {}}; mms = []
    for fn in sorted(set(json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map'].values())):
        o, mm = load_safetensors(os.path.join(d, fn)); o.pop('__metadata__'); w.update(o); mms.append(mm)
    return w, mms

# HF tensor names -> the canonical (Llama/SmallThinker) names used below. Quantized builds are written with canonical names already.
CANON = {'lfm2_moe': [(r'\.operator_norm\.', '.input_layernorm.'), (r'\.ffn_norm\.', '.post_attention_layernorm.'),
                      (r'\.self_attn\.out_proj\.', '.self_attn.o_proj.'), (r'\.self_attn\.q_layernorm\.', '.self_attn.q_norm.'),
                      (r'\.self_attn\.k_layernorm\.', '.self_attn.k_norm.'), (r'\.feed_forward\.gate\.', '.block_sparse_moe.router.'),
                      (r'\.feed_forward\.expert_bias', '.block_sparse_moe.expert_bias'),
                      (r'\.feed_forward\.experts\.(\d+)\.w1\.', r'.block_sparse_moe.experts.\1.gate.'),
                      (r'\.feed_forward\.experts\.(\d+)\.w3\.', r'.block_sparse_moe.experts.\1.up.'),
                      (r'\.feed_forward\.experts\.(\d+)\.w2\.', r'.block_sparse_moe.experts.\1.down.'),
                      (r'\.feed_forward\.w1\.', '.mlp.gate_proj.'), (r'\.feed_forward\.w3\.', '.mlp.up_proj.'), (r'\.feed_forward\.w2\.', '.mlp.down_proj.'),
                      (r'^model\.embedding_norm\.', 'model.norm.')],
         'granitemoe': [(r'\.block_sparse_moe\.router\.layer\.', '.block_sparse_moe.router.')]}
def canon(w, c):
    mt = c.get('model_type'); out = {}
    for k, t in w.items():
        for a, b in CANON.get(mt, []): k = re.sub(a, b, k)
        m = re.match(r'(model\.layers\.\d+\.block_sparse_moe\.)(input|output)_linear\.weight$', k)
        if m:   # GraniteMoe fused experts [E, 2I, H] (gate rows first, then up) / [E, H, I]: per-expert views, no copy
            for e in range(t.shape[0]):
                if m.group(2) == 'input':
                    I = t.shape[1] // 2; out[m.group(1) + 'experts.%d.gate.weight' % e] = t[e, :I]; out[m.group(1) + 'experts.%d.up.weight' % e] = t[e, I:]
                else: out[m.group(1) + 'experts.%d.down.weight' % e] = t[e]
            continue
        out[k] = t
    return out

def x86_align(w):
    # x86 only: torch's int8/int4 pack kernels can crash on mmap'd weights that are not 64-byte aligned (copy those; ARM unaffected)
    import platform
    if platform.machine() not in ('x86_64', 'AMD64'): return 0
    n = 0
    for k, t in w.items():
        if t.dtype in (torch.int8, torch.uint8) and t.data_ptr() % 64: w[k] = t.clone(); n += t.numel()
    return n

# ---------- Llama forward with a KV cache ----------
class Llama:
    def __init__(self, d, ctx):
        c = json.load(open(os.path.join(d, 'config.json')))
        self.c = c; self.ctx = ctx
        self.w, self._mm = load_dir(d)
        meta = self.w.pop('__metadata__'); self.w = canon(self.w, c); self.cloned = x86_align(self.w); self.G = int(meta.get('group_size', 64)); self.q4k = json.loads(meta.get('q4k_shapes') or '{}')
        self.i8k = json.loads(meta.get('i8k_shapes') or '{}'); self.i8lib = None
        self.spb = int(meta.get('ud_block') or 0); self.splib = None
        if self.spb:   # sparse-row experts (quant_moe4s.py): gate dense, up/down only for units with relu(gate) != 0 (rag/i8k/sp4.c, bin/build-sp4)
            import ctypes
            L = ctypes.CDLL(os.environ.get('LLM_SP4_LIB') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib', 'libsp4.so'))
            L.sp4_ud.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int]
            assert L.sp4_config(c['hidden_size'], c['moe_ffn_hidden_size'], self.spb) == 0; self.splib = L
        if self.i8k:   # KleidiAI int8 x int8 (rag/i8k, quant_i8k.py): lib/libi8k.so from bin/build-i8k
            import ctypes
            L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib', 'libi8k.so'))
            L.i8k_mm_bf16.argtypes = [ctypes.c_size_t] * 3 + [ctypes.c_void_p] * 4 + [ctypes.c_int]; self.i8lib = L
        self.L = c['num_hidden_layers']; self.H = c['num_attention_heads']; self.KV = c['num_key_value_heads']
        self.hd = c.get('head_dim') or c['hidden_size'] // self.H; self.eps = c.get('rms_norm_eps') or c['norm_eps']
        self.head = 'lm_head.weight' if 'lm_head.weight' in self.w else 'model.embed_tokens.weight'
        self.arch = c.get('model_type', 'llama')
        # GraniteMoe scalars (1 elsewhere): embeddings x12, attention scale 1/64 instead of 1/sqrt(hd), residual branches x0.22, logits /6
        self.em = c.get('embedding_multiplier', 1.0); self.rm = c.get('residual_multiplier', 1.0); self.ls = c.get('logits_scaling', 1.0)
        self.asc = c.get('attention_multiplier') if self.arch == 'granitemoe' else None
        # LFM2: per-layer 'conv' (gated short conv, kernel conv_L_cache) or 'full_attention'; KV cache only for attention layers.
        # Conv cache keeps B*x for every position (like K/V), so prompt-prefix reuse and slot save/restore work unchanged.
        lt = c.get('layer_types') or ['full_attention'] * self.L
        self.aidx = {l: i for i, l in enumerate(x for x in range(self.L) if lt[x] != 'conv')}
        self.cidx = {l: i for i, l in enumerate(x for x in range(self.L) if lt[x] == 'conv')}
        self.cv = torch.empty(len(self.cidx), ctx, c['hidden_size'], dtype=torch.bfloat16) if self.cidx else None
        self.ksz = c.get('conv_L_cache', 3)
        if self.arch in ('granitemoe', 'lfm2_moe'):
            self.E = c.get('num_local_experts') or c['num_experts']; self.topk = c['num_experts_per_tok']
            self.rsf = c.get('routed_scaling_factor', 1.0); self.ntp = c.get('norm_topk_prob', True)
        inv = 1.0 / ((c.get('rope_theta') or (c.get('rope_parameters') or {}).get('rope_theta') or 10000.0) ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        fr = torch.outer(torch.arange(ctx, dtype=torch.float32), inv); fr = torch.cat([fr, fr], -1)
        self.cos = fr.cos().to(torch.bfloat16); self.sin = fr.sin().to(torch.bfloat16)
        # KV cache, int8 + one fp16 scale per (layer, head, token). torch.empty is not touched until used, so only filled positions become resident
        # LLM_KV_INT8=1: int8 + fp16 scales (half the memory, slower on ARM); default bf16 (2026-12-15: int4/int8-KV pass judged too slow)
        self.kv8 = os.environ.get('LLM_KV_INT8', '0') == '1'
        dt = torch.int8 if self.kv8 else torch.bfloat16
        La = len(self.aidx)
        self.k = torch.empty(La, self.KV, ctx, self.hd, dtype=dt); self.v = torch.empty(La, self.KV, ctx, self.hd, dtype=dt)
        self.ks = torch.empty(La, self.KV, ctx, 1, dtype=torch.float16) if self.kv8 else None
        self.vs = torch.empty(La, self.KV, ctx, 1, dtype=torch.float16) if self.kv8 else None
        # SmallThinker (model_type smallthinker): MoE FFN, router on the pre-norm residual, top-k logits -> sigmoid -> renormalised
        self.moe = c.get('model_type') in ('smallthinker', 'granitemoe', 'lfm2_moe'); self.xt = 0.0; self.pf = '0'
        self.fused = None
        if self.moe:
            if c.get('model_type') == 'smallthinker':
                self.E = c['moe_num_primary_experts']; self.topk = c['moe_num_active_primary_experts']
                assert not c.get('moe_primary_router_apply_softmax') and all(x == 0 for x in c.get('sliding_window_layout') or [0])
            # byte range of each expert's tensors (up/gate/down + scales are adjacent in the file) for prefetch
            path = os.path.join(d, 'model.safetensors'); self.xr = {}
            with open(path, 'rb') as f:
                n = struct.unpack('<Q', f.read(8))[0]; hd = json.loads(f.read(n))
            for k, v in hd.items():
                mt = regex.match(r'(model\.layers\.\d+\.block_sparse_moe\.)experts\.(\d+)\.', k)
                if mt:
                    key = (mt.group(1), int(mt.group(2))); a, b = (8 + n + o for o in v['data_offsets']); r0 = self.xr.get(key, (a, b))
                    self.xr[key] = (min(r0[0], a), max(r0[1], b))
            # LLM_PREFETCH: unset/0 (off) | madvise (MADV_WILLNEED on the routed experts' pages) | pread (2 threads read them into the page cache).
            # Every token, every routed expert (first-use-only guard dropped 2026-12-16). SmallThinker routes before attention, so the read
            # overlaps this layer's attention; Granite/LFM2 route after attention, so it overlaps the start of this layer's expert loop.
            pf = os.environ.get('LLM_PREFETCH', '0'); self.pf = pf if pf in ('madvise', 'pread') else '0'; self.xt = 0.0
            # LLM_FUSED=1: GraniteMoe int4e expert loop in one native call (lib/libmoe4.so, rag/i8k/moe4.cpp); unset = old per-expert Python loop
            if os.environ.get('LLM_FUSED', '0') == '1' and self.arch == 'granitemoe' and self.q4k and not self.spb:
                import ctypes
                L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib', 'libmoe4.so'))
                L.moe4_granite.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 4
                L.moe4_granite.restype = ctypes.c_int; self.fused = L
                print('smol_server: fused expert loop on (LLM_FUSED=1)', flush=True)
            if self.pf == 'pread':
                import queue
                self.pq = queue.SimpleQueue(); fd = os.open(path, os.O_RDONLY)
                def worker():
                    buf = bytearray(1 << 20); mv = memoryview(buf)
                    while True:
                        a, b = self.pq.get()
                        while a < b: a += max(os.preadv(fd, [mv[:min(b - a, len(buf))]], a), 1)   # releases the GIL
                for _ in range(2): threading.Thread(target=worker, daemon=True).start()
        self.toks = []   # tokens whose K/V are in the cache (slot 0)
    def lin(self, x, name):
        p = self.w.get(name + '.i8k')
        if p is not None:   # int8 weights x dynamic int8 activations (KleidiAI dotprod), optional SmoothQuant x*ainv
            N, K = self.i8k[name]; ai = self.w.get(name + '.ainv'); sh = x.shape
            x2 = x.reshape(-1, K).contiguous(); out = torch.empty(x2.shape[0], N, dtype=torch.bfloat16)
            self.i8lib.i8k_mm_bf16(x2.shape[0], N, K, x2.data_ptr(), ai.data_ptr() if ai is not None else None, p.data_ptr(), out.data_ptr(), torch.get_num_threads())
            return out.view(*sh[:-1], N)
        p = self.w.get(name + '.q4k')
        if p is not None:   # KleidiAI int4 (int8 dynamic activations, fp32 in/out)
            N, K = self.q4k[name]; ai = self.w.get(name + '.ainv'); sh = x.shape
            x2 = x.reshape(-1, K); x2 = (x2 * ai if ai is not None else x2).float().contiguous()
            return torch.ops.aten._dyn_quant_matmul_4bit(x2, p, self.G, K, N).to(x.dtype).view(*sh[:-1], N)
        p = self.w.get(name + '.q4p')
        if p is not None:   # int4: [K/G, N, 2] bf16 scale/zero, x scaled by the activation-aware 1/s first
            sz = self.w[name + '.sz']; ai = self.w.get(name + '.ainv'); sh = x.shape
            x2 = x.reshape(-1, sh[-1]); x2 = (x2 * ai if ai is not None else x2).contiguous()
            return torch._weight_int4pack_mm_for_cpu(x2, p, self.G, sz).view(*sh[:-1], sz.shape[1])
        w = self.w[name]; sc = self.w.get(name + '.scale'); ai = self.w.get(name + '.ainv')
        if ai is not None: x = x * ai   # SmoothQuant-scaled int8 weights (quant_i8k.py) on the torch path
        if sc is None: return F.linear(x, w)
        sh = x.shape; return torch._weight_int8pack_mm(x.reshape(-1, sh[-1]).contiguous(), w, sc).view(*sh[:-1], w.shape[0])
    def embed(self, ids):
        i = torch.tensor(ids); w = self.w['model.embed_tokens.weight']; sc = self.w.get('model.embed_tokens.weight.scale')
        return w[i] if sc is None else w[i].to(torch.bfloat16) * sc[i, None]
    def _norm(self, x, w):
        xf = x.float(); return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * w
    def _put(self, l, p0, k, v):
        T = k.shape[1]
        if not self.kv8:
            self.k[l, :, p0:p0 + T] = k; self.v[l, :, p0:p0 + T] = v; return
        for src, q, s in ((k, self.k, self.ks), (v, self.v, self.vs)):
            sc = (src.float().abs().amax(-1, keepdim=True) / 127).clamp(min=1e-8)
            q[l, :, p0:p0 + T] = (src.float() / sc).round().clamp(-127, 127).to(torch.int8); s[l, :, p0:p0 + T] = sc.half()
    @staticmethod
    def _rot(x):
        h = x.shape[-1] // 2; return torch.cat([-x[..., h:], x[..., :h]], -1)
    @torch.inference_mode()
    def forward(self, ids, p0):
        T = len(ids); W = self.w
        x = self.embed(ids).unsqueeze(0)
        if self.em != 1.0: x = x * self.em
        cos = self.cos[p0:p0 + T]; sin = self.sin[p0:p0 + T]
        mask = None
        if T > 1:
            mask = torch.ones(T, p0 + T, dtype=torch.bool).tril(p0)
        for l in range(self.L):
            P = f'model.layers.{l}.'; r = x
            if self.arch == 'smallthinker': rt = self._route(r, P)   # pre-attention router -> prefetch this layer's experts now
            h = self._norm(x, W[P + 'input_layernorm.weight'])
            a = self._conv(h, P, self.cidx[l], p0) if l in self.cidx else self._attn(h, P, self.aidx[l], p0, cos, sin, mask)
            x = x + (a * self.rm if self.rm != 1.0 else a)
            h = self._norm(x, W[P + 'post_attention_layernorm.weight'])
            if self.arch == 'smallthinker': f = self._moe(h, P, *rt)
            elif self.moe and P + 'block_sparse_moe.router.weight' in W: f = self._moe(h, P, *self._route2(h, P))
            else: f = self.lin(F.silu(self.lin(h, P + 'mlp.gate_proj.weight')) * self.lin(h, P + 'mlp.up_proj.weight'), P + 'mlp.down_proj.weight')
            x = x + (f * self.rm if self.rm != 1.0 else f)
        al = getattr(self, 'all_logits', False)   # eval only: logits for every position
        x = self._norm(x if al else x[:, -1:], W['model.norm.weight'])
        y = self.lin(x, self.head)
        if self.ls != 1.0: y = y / self.ls
        return y[0].float() if al else y[0, -1].float()
    def _attn(self, h, P, l, p0, cos, sin, mask):
        T = h.shape[1]
        q = self.lin(h, P + 'self_attn.q_proj.weight').view(1, T, self.H, self.hd)
        k = self.lin(h, P + 'self_attn.k_proj.weight').view(1, T, self.KV, self.hd)
        v = self.lin(h, P + 'self_attn.v_proj.weight').view(1, T, self.KV, self.hd).transpose(1, 2)
        qn = self.w.get(P + 'self_attn.q_norm.weight')
        if qn is not None: q = self._norm(q, qn); k = self._norm(k, self.w[P + 'self_attn.k_norm.weight'])   # LFM2 per-head q/k RMSNorm
        q = q.transpose(1, 2); k = k.transpose(1, 2)
        q = q * cos + self._rot(q) * sin; k = k * cos + self._rot(k) * sin
        self._put(l, p0, k[0], v[0])
        if self.kv8:
            K = (self.k[l, :, :p0 + T].to(h.dtype) * self.ks[l, :, :p0 + T].to(h.dtype)).unsqueeze(0)   # cast first: 4x faster on ARM
            V = (self.v[l, :, :p0 + T].to(h.dtype) * self.vs[l, :, :p0 + T].to(h.dtype)).unsqueeze(0)
        else:
            K = self.k[l, :, :p0 + T].unsqueeze(0); V = self.v[l, :, :p0 + T].unsqueeze(0)
        if self.KV != self.H:
            K = K.repeat_interleave(self.H // self.KV, 1); V = V.repeat_interleave(self.H // self.KV, 1)
        a = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=self.asc)
        return self.lin(a.transpose(1, 2).reshape(1, T, -1), P + 'self_attn.o_proj.weight')
    def _conv(self, h, P, j, p0):
        # LFM2 gated short conv: B, C, x = in_proj(h); y = out_proj(C * causal_depthwise_conv(B * x)), conv over this and the previous ksz-1 positions
        T = h.shape[1]; B, C, xx = self.lin(h, P + 'conv.in_proj.weight').chunk(3, -1)
        self.cv[j, p0:p0 + T] = (B * xx)[0]
        lo = max(p0 - self.ksz + 1, 0); inp = self.cv[j, lo:p0 + T].t().unsqueeze(0)
        if p0 - lo < self.ksz - 1: inp = F.pad(inp, (self.ksz - 1 - (p0 - lo), 0))
        wc = self.w[P + 'conv.conv.weight']
        y = F.conv1d(inp, wc, groups=wc.shape[0])   # [1, H, T]
        return self.lin((C * y.transpose(1, 2)).contiguous(), P + 'conv.out_proj.weight')
    def _route2(self, h, P):
        # router on the post-attention normed input (GraniteMoe, LFM2), same dtypes as the HF reference
        P += 'block_sparse_moe.'; lg = F.linear(h[0], self.w[P + 'router.weight'])
        if self.arch == 'granitemoe':   # top-k of the logits, softmax over the k
            v, sel = lg.float().topk(self.topk, -1); g = torch.softmax(v, -1)
        else:   # LFM2: sigmoid scores, top-k on score + expert_bias, weights = sigmoid scores renormalised
            sg = lg.sigmoid(); sel = (sg + self.w[P + 'expert_bias']).topk(self.topk, -1)[1]; g = sg.gather(1, sel)
            if self.ntp: g = g / (g.sum(-1, keepdim=True) + 1e-6)
            if self.rsf != 1.0: g = g * self.rsf
        es = sel.unique().tolist(); self._prefetch(P, es)
        return sel, g, es
    def _route(self, r, P):
        P += 'block_sparse_moe.'
        v, sel = F.linear(r[0], self.w[P + 'primary_router.weight']).topk(self.topk, -1)   # bf16 like the reference
        g = torch.sigmoid(v); g = g / g.sum(-1, keepdim=True); es = sel.unique().tolist()
        self._prefetch(P, es)
        return sel, g, es
    def _prefetch(self, P, es):
        if self.pf == '0': return
        for e in es:
            r = self.xr.get((P, e))
            if r is None: continue
            a, b = r
            if self.pf == 'pread': self.pq.put((a, b))
            else: a0 = a - a % mmap.PAGESIZE; self._mm.madvise(mmap.MADV_WILLNEED, a0, b - a0)
    def _moe(self, h, P, sel, g, es):
        # expert e: down(up(h) * relu(gate(h))); weights for one expert are contiguous in the file, so only routed experts get paged in
        P += 'block_sparse_moe.'; g = g.to(h.dtype); t0 = time.perf_counter()
        x = h[0]; out = torch.zeros_like(x); self.hits = getattr(self, 'hits', {})
        if self.fused is not None and x.dtype == torch.bfloat16:
            import ctypes
            x = x.contiguous(); sel = sel.contiguous(); g = g.contiguous(); fo = torch.empty_like(x)
            ne = len(es); I32 = ctypes.c_int32 * ne; VP = ctypes.c_void_p * ne
            W = lambda e, n: self.w[P + f'experts.{e}.{n}.weight.q4k']
            wg, wu, wd = [W(e, 'gate') for e in es], [W(e, 'up') for e in es], [W(e, 'down') for e in es]
            rc = -1
            if ne and sel.dtype == torch.int64 and g.dtype == torch.bfloat16:
                Hg, K = self.q4k[P + f'experts.{es[0]}.gate.weight']; Nd, Ig = self.q4k[P + f'experts.{es[0]}.down.weight']
                rc = self.fused.moe4_granite(x.shape[0], K, sel.shape[1], ne, I32(*es), VP(*[t.data_ptr() for t in wg]), VP(*[t.data_ptr() for t in wu]),
                                             VP(*[t.data_ptr() for t in wd]), wg[0].numel(), wd[0].numel(), self.G, Hg, Ig,
                                             x.data_ptr(), sel.data_ptr(), g.data_ptr(), fo.data_ptr())
            if rc == 0:
                self.xt += time.perf_counter() - t0; return fo.unsqueeze(0)
            print('smol_server: fused expert call failed, using the Python loop', flush=True); self.fused = None
        one = ([], []) if self.arch == 'granitemoe' else None   # GraniteMoe reference sums all experts in one index_add (fp32 accumulate)
        for e in es:
            t, j = (sel == e).nonzero(as_tuple=True); E = P + f'experts.{e}.'; xe = x[t]
            ud = self.w.get(E + 'ud') if self.spb else None
            if ud is not None:
                a = F.relu(self.lin(xe, E + 'gate.weight')).float().contiguous(); xf = xe.float().contiguous()
                wv = g[t, j].float().contiguous(); yf = torch.zeros(len(t), x.shape[-1])
                self.splib.sp4_ud(len(t), xf.data_ptr(), a.data_ptr(), wv.data_ptr(), ud.data_ptr(), yf.data_ptr(), torch.get_num_threads())
                out.index_add_(0, t, yf.to(out.dtype)); self.hits[(P, e)] = self.hits.get((P, e), 0) + len(t); continue
            gt = self.lin(xe, E + 'gate.weight')
            y = self.lin(self.lin(xe, E + 'up.weight') * (F.relu(gt) if self.arch == 'smallthinker' else F.silu(gt)), E + 'down.weight')
            if one is not None: one[0].append(t); one[1].append(y * g[t, j, None])
            else: out.index_add_(0, t, y * g[t, j, None])
            self.hits[(P, e)] = self.hits.get((P, e), 0) + len(t)
        if one is not None and one[0]: out.index_add_(0, torch.cat(one[0]), torch.cat(one[1]))
        self.xt += time.perf_counter() - t0
        return out.unsqueeze(0)
    def prefill(self, ids, reuse=True, chunk=256, gone=None):
        n = 0
        if reuse:
            while n < len(ids) and n < len(self.toks) and ids[n] == self.toks[n]: n += 1
            n = min(n, len(ids) - 1)   # always run at least the last token to get logits
        self.toks = self.toks[:n]; logits = None
        for i in range(n, len(ids), chunk):
            if gone is not None and gone(): raise ClientGone()
            logits = self.forward(ids[i:i + chunk], i); self.toks += ids[i:i + chunk]
        return logits, n

def sample(logits, o, g):
    t = float(o.get('temperature', 0.8))
    if t <= 0: return int(logits.argmax())
    p = torch.softmax(logits / t, -1)
    k = int(o.get('top_k', 40) or 0)
    if k > 0:
        v, i = p.topk(k)
    else:
        v, i = p.sort(descending=True)
    mp = float(o.get('min_p', 0.05) or 0)
    if mp > 0: v = torch.where(v >= mp * v[0], v, torch.zeros_like(v))
    tp = float(o.get('top_p', 0.95) or 1)
    if tp < 1:
        cs = v.cumsum(0); v = torch.where(cs - v <= tp * cs[-1], v, torch.zeros_like(v))
    return int(i[torch.multinomial(v / v.sum(), 1, generator=g)])

# Qwen3-only prompt bits that SmolLM2 must not see (dap's prompt builders still add them)
QWEN3_BITS = (' /no_think', '<think>\n\n</think>\n\n')
def normalize(prompt):
    for s in QWEN3_BITS: prompt = prompt.replace(s, '')
    a = getattr(S.model, 'arch', '')
    if a == 'granitemoe':   # <|im_start|>role\n ... <|im_end|>  ->  <|start_of_role|>role<|end_of_role|> ... <|end_of_text|>
        prompt = regex.sub(r'<\|im_start\|>(\w+)\n', r'<|start_of_role|>\1<|end_of_role|>', prompt).replace('<|im_end|>', '<|end_of_text|>')
    elif a == 'lfm2_moe' and not prompt.startswith('<|startoftext|>'): prompt = '<|startoftext|>' + prompt
    return prompt

class ClientGone(Exception): pass

def gone_check(conn):
    """-> callable: True once the client has closed the connection (timeout or disconnect). Non-blocking peek."""
    def gone():
        try:
            r, _, _ = select.select([conn], [], [], 0)
            if not r: return False
            return conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b''
        except (BlockingIOError, InterruptedError): return False
        except (OSError, ValueError): return True
    return gone

class S:
    model = tok = None; lock = threading.Lock(); slot_dir = None; eos = set()
    busy = 0; last_req = 0.0; started = time.time()   # SCThinker speedup idle detection
    pc = {'requests': 0, 'full_hits': 0, 'partial_hits': 0, 'misses': 0, 'reused_tokens': 0, 'prompt_tokens': 0, 'last': None}

def complete(o, gone=None):
    ta = time.time(); prompt = normalize(o.get('prompt') or '')
    ids = S.tok.encode(prompt)[-(S.model.ctx - 8):]
    n_pred = int(o.get('n_predict', 160)); stops = o.get('stop') or ['<|im_end|>', '<|im_start|>']
    g = torch.Generator(); g.manual_seed(int(o.get('seed', 42)) & 0xffffffff)
    t0 = time.time(); xt0 = getattr(S.model, 'xt', 0.0)
    reuse = o.get('cache_prompt', True) is not False
    logits, cache_n = S.model.prefill(ids, reuse=reuse, gone=gone)
    pc = S.pc; pc['requests'] += 1; pc['prompt_tokens'] += len(ids); pc['reused_tokens'] += cache_n
    pc['full_hits' if cache_n >= len(ids) - 1 else 'partial_hits' if cache_n > 0 else 'misses'] += 1
    pc['last'] = {'cache_n': cache_n, 'prompt_tokens': len(ids), 'cache_prompt': reuse}
    print(f"prompt-cache: reused {cache_n}/{len(ids)} tok | requests {pc['requests']}, full {pc['full_hits']}, partial {pc['partial_hits']}, miss {pc['misses']}, "
          f"token hit rate {pc['reused_tokens'] / max(pc['prompt_tokens'], 1):.2f}", flush=True)
    t1 = time.time(); xt1 = getattr(S.model, 'xt', 0.0); out = []; text = ''; stop_type = 'limit'
    for _ in range(n_pred):
        if gone is not None and gone():
            print(f'completion: cancelled, client gone after {len(out)} tokens', flush=True)
            raise ClientGone()
        if len(S.model.toks) >= S.model.ctx: break
        nt = sample(logits, o, g)
        if nt in S.eos: stop_type = 'eos'; break
        out.append(nt); text = S.tok.decode_bytes(out).decode('utf-8', 'ignore')
        hit = [text.find(s) for s in stops if s in text]
        if hit: text = text[:min(hit)]; stop_type = 'word'; break
        logits = S.model.forward([nt], len(S.model.toks)); S.model.toks.append(nt)
    t2 = time.time(); pn = len(ids) - cache_n; dn = len(out); xt2 = getattr(S.model, 'xt', 0.0)
    if getattr(S.model, 'arch', '') == 'granitemoe':   # Granite's own tool syntax (<tool_call> / <|tool_call|> + JSON) -> dap's TOOL: block
        text = regex.sub(r'^\s*(?:<\|tool_call\|>|<tool_call>)\s*\[?\s*(\{.*?\})\s*\]?\s*(?:</tool_call>.*|ANSWER:.*)?$', lambda m_: 'TOOL:\n' + m_.group(1), text, flags=regex.S)
    if S.model.moe:   # expert time = expert matmuls incl. page faults (storage reads) not hidden by prefetch
        print(f'completion: prompt {pn} tok {pn / max(t1 - t0, 1e-9):.2f} tok/s, expert {1000 * (xt1 - xt0) / max(pn, 1):.0f} ms/tok | gen {dn} tok {dn / max(t2 - t1, 1e-9):.2f} tok/s, '
              f'expert {1000 * (xt2 - xt1) / max(dn, 1):.0f} ms/tok of {1000 * (t2 - t1) / max(dn, 1):.0f} | prefetch={S.model.pf}', flush=True)
    if SP: SP.observe_server(os.path.basename(S.model_dir.rstrip('/')), (t0 - ta) * 1000, (t1 - t0) * 1000, (xt1 - xt0) * 1000, (t2 - t1) * 1000, (xt2 - xt1) * 1000, pn, cache_n, dn, S.model.ctx)
    return {'content': text, 'tokens_predicted': dn, 'tokens_evaluated': len(ids), 'stop_type': stop_type,
            'timings': {'cache_n': cache_n, 'prompt_n': pn, 'prompt_ms': (t1 - t0) * 1000, 'prompt_per_second': pn / max(t1 - t0, 1e-9),
                        'predicted_n': dn, 'predicted_ms': (t2 - t1) * 1000, 'predicted_per_second': dn / max(t2 - t1, 1e-9),
                        'expert_ms_prompt': (xt1 - xt0) * 1000, 'expert_ms_gen': (xt2 - xt1) * 1000}}

def slot(action, fn):
    path = os.path.join(S.slot_dir, os.path.basename(fn)); m = S.model; n = len(m.toks)
    # file: 8-byte header length, JSON {toks, kv: 'int8'}, then per tensor (k, ks, v, vs) per layer the [KV, n, *] slice.
    # Written and read one layer at a time: no full-size copy in memory (restore reads through mmap).
    ts = ((m.k, m.ks, m.v, m.vs) if m.kv8 else (m.k, m.v)) + ((m.cv,) if m.cv is not None else ())
    if action == 'save':
        h = json.dumps({'toks': m.toks, 'kv': 'int8' if m.kv8 else 'bf16'}).encode(); h += b' ' * (-len(h) % 8)
        with open(path + '.part', 'wb') as f:
            f.write(struct.pack('<Q', len(h))); f.write(h)
            for t in ts:
                for l in range(t.shape[0]): f.write((t[l, :n] if t.dim() == 3 else t[l, :, :n]).contiguous().view(torch.uint8).numpy().tobytes())
        os.replace(path + '.part', path)
        return {'id_slot': 0, 'filename': fn, 'n_saved': n}
    if action == 'restore':
        with open(path, 'rb') as f:
            hl = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(hl)); toks = h['toks']; n = len(toks)
            if h.get('kv') != ('int8' if m.kv8 else 'bf16'): raise ValueError('slot file KV dtype differs')
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); off = 8 + hl
            for t in ts:
                for l in range(t.shape[0]):
                    sl = t[l, :n] if t.dim() == 3 else t[l, :, :n]; nb = sl.numel() * sl.element_size()
                    sl.copy_(torch.frombuffer(mm, dtype=torch.uint8, count=nb, offset=off).view(t.dtype).view(sl.shape)); off += nb
            del sl
            try: mm.close()
            except BufferError: pass
        m.toks = list(toks)
        return {'id_slot': 0, 'filename': fn, 'n_restored': n}
    if action == 'erase':
        m.toks = []; return {'id_slot': 0, 'n_erased': n}
    raise ValueError('bad action')

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = urlparse(self.path).path
        if p == '/health': return self._send(200, {'status': 'ok'})
        if p == '/props': return self._send(200, {'model': os.path.basename(S.model_dir.rstrip('/')), 'n_ctx': S.model.ctx, 'backend': 'torch',
                                     'prefetch': S.model.pf, 'speedup': {'busy': S.busy, 'last_req': S.last_req, 'started': S.started, 'config': SP.config_tag('server', os.path.basename(S.model_dir.rstrip('/'))) if SP else 'off'}, 'fused': S.model.fused is not None, 'i8k_attention': len(S.model.i8k),
                                     'prompt_cache': dict(S.pc, token_hit_rate=round(S.pc['reused_tokens'] / max(S.pc['prompt_tokens'], 1), 3))})
        self._send(404, {'error': 'not found'})
    def do_POST(self):
        S.busy += 1; S.last_req = time.time()
        try: self._post()
        finally: S.busy -= 1; S.last_req = time.time()
    def _post(self):
        u = urlparse(self.path)
        try:
            o = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
            with S.lock:
                if u.path == '/tokenize': return self._send(200, {'tokens': S.tok.encode(normalize(o.get('content', '')))})
                if u.path in ('/completion', '/completions'):
                    try: return self._send(200, complete(o, gone_check(self.connection)))
                    except ClientGone: self.close_connection = True; return
                if u.path.startswith('/slots/'): return self._send(200, slot(parse_qs(u.query).get('action', [''])[0], o.get('filename', '')))
            self._send(404, {'error': 'not found'})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:
            self._send(500, {'error': f'{type(e).__name__}: {e}'})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', '--model', required=True, help='model dir with model.safetensors, config.json, tokenizer.json')
    ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('-c', '--ctx', type=int, default=4096); ap.add_argument('-t', '--threads', type=int, default=4)
    ap.add_argument('--slot-save-path', default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    S.tok = Tokenizer(os.path.join(a.model, 'tokenizer.json'))
    S.eos = {S.tok.special.get('<|im_end|>'), S.tok.special.get('<|endoftext|>'), S.tok.special.get('<|end_of_text|>')} - {None}
    S.model = Llama(a.model, a.ctx); S.model_dir = a.model; S.slot_dir = a.slot_save_path or '/tmp'
    print(f'smol_server: {a.model} ctx={a.ctx} threads={a.threads} on {a.host}:{a.port}', flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()

if __name__ == '__main__':
    main()
