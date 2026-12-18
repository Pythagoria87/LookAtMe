#!/usr/bin/env python3
"""gt3: grokthought on the v3 store (Super Charge Phase 7). Two modes over the same graph.
Answer mode  smart_recall(question, k) -> ([(note, related)], source): intent picks link-type weights; trie hits plus the
             top regions (centroids) bound the vector search; 1 hop along the chosen types; user notes first, synthesis damped.
Deep mode    deep(subjects) / 'llm deep A + B': seeds -> weighted 4-hop walk (hub penalty) -> joining paths, tensions,
             cross-region analogies -> 8-12 considerations -> Ponder (thesis, tensions, synthesis, open questions)
             -> saved as an author: synthesis note linked to its evidence, then an incremental build.
Store: $GT_V3 (default ~/llm/kb/v3): notes/, registry.json, regions.json, trie.dat, graph/*.lxg, vec/."""
import ctypes, json, math, os, re, subprocess, sys, time, unicodedata, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf   # noqa: E402  (config.env: the one config source)
HOME = llmconf.need('LLM_HOME')
sys.path.insert(0, os.path.join(HOME, 'gt3'))
import notes_v3 as V
ROOT = llmconf.need('GT_V3')
LEXDAT = llmconf.need('LEXDAT')
EMB_URL = llmconf.need('LLM_EMB_URL')
CHAT_URL = llmconf.need('LLM_CHAT_URL')
K = int(os.environ.get('DAP_K', '3'))
TOP_REGIONS = 8
W_AUTHOR = {'user': 1.5, 'import': 1.0, 'synthesis': 0.6}   # synthesis damping until Douglas uses or endorses it (meta.endorsed)
STOP = set('a an the of and or but if in on at to for from by with about as is are was were be been being do does did what why how '
           'when where which who whom whose this that these those it its i you he she we they me my your our their than then so not no '
           'can could should would will shall may might must tell explain describe compare between vs versus difference please'.split())
INTENT = {
    'why': {'causes': 1, 'enables': .8, 'prevents': .8, 'depends-on': .7, 'precedes': .6, 'tension': .5, 'related': .2},
    'how': {'depends-on': 1, 'enables': 1, 'causes': .7, 'part-of': .7, 'member-of': .6, 'precedes': .5, 'related': .2},
    'compare': {'tension': 1, 'analogy': 1, 'paradox': .8, 'is-a': .7, 'critiques': .6, 'related': .4},
    'what': {'is-a': 1, 'has-property': 1, 'member-of': .8, 'exemplifies': .8, 'part-of': .7, 'located-in': .6, 'related': .4}}
DEEP_W = {'causes': 1, 'enables': 1, 'prevents': 1, 'depends-on': .9, 'tension': 1, 'paradox': 1, 'analogy': .9, 'critiques': .9,
          'precedes': .8, 'is-a': .6, 'exemplifies': .6, 'has-property': .6, 'member-of': .5, 'part-of': .5, 'located-in': .4, 'related': .35}
timing = {}

def intent(q):
    q = q.lower()
    if re.search(r'\b(compare|versus|vs\.?|differ|difference|similar|unlike|better)\b', q): return 'compare'
    if re.search(r'\b(why|cause|reason|because)\b', q): return 'why'
    if re.search(r'\b(how|steps|process|make|work)\b', q): return 'how'
    return 'what'

def fold(s):
    return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()

class Store:
    _s = None
    @classmethod
    def get(cls):
        if cls._s is None: cls._s = Store()
        return cls._s
    def __init__(self):
        self.reg = json.load(open(os.path.join(ROOT, 'registry.json')))['nums']
        self.ids = {n: i for i, n in self.reg.items()}
        self.shard_of = {}
        for l in open(os.path.join(ROOT, 'build', 'nodes.tsv')):
            n, s = l.rstrip('\n').split('\t'); self.shard_of[int(n)] = s
        self.vreg = json.load(open(os.path.join(ROOT, 'vec', 'regions.json')))
        self.cent = np.load(os.path.join(ROOT, 'vec', 'centroids.npy'))
        self._vec = {}; self._g = {}; self._notes = {}
        self.lib = ctypes.CDLL(os.path.join(HOME, 'lib', 'liblexdat.so'))
        L = self.lib; L.lxg_open.restype = ctypes.c_void_p; L.lxg_open.argtypes = [ctypes.c_char_p]
        L.lxg_edges.restype = ctypes.c_int64
        L.lxg_edges.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32]
    def note(self, nid):
        if nid not in self._notes:
            self._notes[nid] = V.loads(open(V.path_for(ROOT, nid), encoding='utf-8').read())
        return self._notes[nid]
    def vec(self, region):
        if region not in self._vec:
            p = os.path.join(ROOT, 'vec', f"v-{region.lstrip('#')}.f16"); b = np.memmap(p, dtype=np.uint8, mode='r')
            dim, n = (int(x) for x in np.frombuffer(b[4:12], dtype='<u4')); nums = np.frombuffer(b[12:12 + 4 * n], dtype='<u4')
            self._vec[region] = (nums, np.frombuffer(b[12 + 4 * n:], dtype='<f2').reshape(n, dim))
        return self._vec[region]
    def edges(self, num, rev=False):
        s = self.shard_of.get(num)
        if s is None: return []
        if s not in self._g: self._g[s] = self.lib.lxg_open(os.path.join(ROOT, 'graph', f'g-{s}.lxg').encode())
        cap = 256; a = (ctypes.c_uint32 * cap)(); m = (ctypes.c_uint8 * cap)()
        n = self.lib.lxg_edges(self._g[s], num, 1 if rev else 0, a, m, cap)
        return [(a[i], V.TYPES[m[i] >> 4], (m[i] & 15) / 15) for i in range(min(max(n, 0), cap))]
    def degree(self, num):
        return len(self.edges(num)) + len(self.edges(num, True))

PERSONAL = re.compile(r"\b(my|mine|me|i|i'm|i've|we|our|us)\b", re.I)
TAU = float(llmconf.need('GT_TAU'))   # out-of-knowledge gate: imports need a trie phrase hit or top vector similarity >= TAU

def trie_hits(q):
    """-> {id: (score, kind, how)}: exact n-gram phrases (2-4 words) beat single words beat stems."""
    ws = re.findall(r'[a-z0-9]+', fold(q)); keys = {}
    n_content = sum(1 for w in ws if w not in STOP and len(w) > 2)
    for n in (4, 3, 2, 1):
        for i in range(len(ws) - n + 1):
            g = ws[i:i + n]
            if n == 1 and (g[0] in STOP or len(g[0]) < 3): continue
            if g[0] in STOP or g[-1] in STOP: continue
            k = '-'.join(g); keys.setdefault(k, n)
            if n <= 2: keys.setdefault('~' + k, n)
    if not keys: return {}
    r = subprocess.run([LEXDAT, 'get', os.path.join(ROOT, 'trie.dat'), *keys], capture_output=True, text=True)
    out = {}
    for line in r.stdout.splitlines():
        home, nid, path, kind, key = line.split('\t')
        n = keys.get(key) or keys.get('~' + key.lstrip('~'), 1)
        real = n > 1 and all(len(w) >= 3 for w in key.lstrip('~').split('-'))   # 'wi-fi' is one word, not a phrase
        sc = (1.0 if real else (0.6 if n_content <= 1 else 0.15)) * (1.0 if kind == 'exact' else 0.5)   # a lone word among several is weak
        if sc > out.get(nid, (0,))[0]: out[nid] = (sc, kind, 'phrase' if real else 'word')
    return out

def qvec(q):
    import embsvc; embsvc.ensure(EMB_URL)   # embedding server per use
    body = json.dumps({'input': ['search_query: ' + q]}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(EMB_URL + '/v1/embeddings', body, {'Content-Type': 'application/json'}), timeout=60))
    v = np.asarray(r['data'][0]['embedding'], dtype=np.float32); return v / (np.linalg.norm(v) + 1e-9)

def vector_hits(S, q, extra_regions=(), n=20):
    try: v = qvec(q)
    except Exception as e:
        print(f'gt3: embeddings unavailable ({type(e).__name__})', file=sys.stderr); return {}
    top = [S.vreg[i] for i in np.argsort(-(S.cent @ v))[:TOP_REGIONS]]
    best = []
    for r in dict.fromkeys(top + [x for x in extra_regions if x in S.vreg]):
        nums, M = S.vec(r); sc = M.astype(np.float32) @ v
        for i in np.argsort(-sc)[:n]: best.append((float(sc[i]), int(nums[i])))
    best.sort(reverse=True)
    return {S.ids[num]: sc for sc, num in best[:n]}

def weight(x):
    w = W_AUTHOR.get(x.get('author'), 1.0)
    if x.get('author') == 'synthesis' and (x.get('meta') or {}).get('endorsed'): w = 1.0
    return w

def to_hit(S, nid, score, kind, how, rel_w):
    x = S.note(nid); rel = []
    for num, t, c in sorted(S.edges(x['num']) + [(a, t, c) for a, t, c in S.edges(x['num'], True) if t in V.SYMMETRIC],
                            key=lambda e: -rel_w.get(e[1], 0) * e[2])[:4]:
        if rel_w.get(t): rel.append(f"{t}: {S.note(S.ids[num])['title']}")
    dom = 'own' if x.get('author') == 'user' else ((x.get('meta') or {}).get('domain') or 'general')
    return ({'id': nid, 'alias': nid, 'title': x['title'], 'summary': (x.get('definition') or x['body'])[:700], 'taxonomy': x['home'],
             'path': V.path_for(ROOT, nid), 'score': round(score, 4), 'kind': kind, 'how': (how,), 'domain': dom, 'author': x.get('author')}, rel)

def recall(question, k=K):
    t0 = time.perf_counter(); S = Store.get(); it = intent(question); rw = INTENT[it]
    th = trie_hits(question); t1 = time.perf_counter()
    regions = [S.shard_of.get(S.reg[i]) for i in th if i in S.reg]
    vh = vector_hits(S, question, ['#' + r for r in regions if r]); t2 = time.perf_counter()
    phrase = any(h[2] == 'phrase' and h[1] == 'exact' for h in th.values()) or (th and max(h[0] for h in th.values()) >= 0.6)
    if not phrase and (PERSONAL.search(question) or max(vh.values(), default=0) < TAU):   # out of knowledge for imports
        th = {i: h for i, h in th.items() if S.note(i).get('author') == 'user'}
        vh = {i: s for i, s in vh.items() if S.note(i).get('author') == 'user'}
    score = {}
    for rank, (nid, _) in enumerate(sorted(th.items(), key=lambda kv: -kv[1][0]), 1): score[nid] = score.get(nid, 0) + th[nid][0] / (10 + rank)
    for rank, (nid, s) in enumerate(sorted(vh.items(), key=lambda kv: -kv[1]), 1): score[nid] = score.get(nid, 0) + max(s, 0) / (10 + rank)
    for nid in list(score): score[nid] *= weight(S.note(nid))
    top = sorted(score, key=lambda i: -score[i])[:k]
    for nid in list(top) if phrase or score else []:   # 1 hop on the intent's types: a strong neighbour can take a slot
        x = S.note(nid)
        for num, t, c in S.edges(x['num']) + S.edges(x['num'], True):
            m = S.ids[num]; s = score[nid] * rw.get(t, 0) * c * 0.5 * weight(S.note(m))
            if s > score.get(m, 0): score[m] = s
    out = sorted(score, key=lambda i: -score[i])[:k]
    out.sort(key=lambda i: S.note(i).get('author') != 'user')   # user notes first
    hits = [to_hit(S, nid, score[nid], th.get(nid, (0, 'vector'))[1], th.get(nid, (0, '', 'vector'))[2], rw) for nid in out]
    timing.update(intent=it, trie_ms=(t1 - t0) * 1000, vec_ms=(t2 - t1) * 1000, total_ms=(time.perf_counter() - t0) * 1000)
    return hits

def smart_recall(question, k=K, fallback=True, hybrid=None):
    hits = recall(question, k=k)
    strong = any('phrase' in h[0]['how'] for h in hits)
    return hits, ('none' if not hits else ('gt3-trie' if strong else 'gt3-hybrid'))

# ---------------- deep mode ----------------
def walk(S, seed, hops=4, beam=60):
    """Weighted walk from a seed: best score per node, hubs penalized (not pruned). -> {num: (score, path)}"""
    best = {seed: (1.0, [seed])}; front = [seed]
    for _ in range(hops):
        nxt = {}
        for u in front:
            su, pu = best[u]
            for v, t, c in S.edges(u) + S.edges(u, True):
                if v in pu: continue
                s = su * DEEP_W.get(t, .3) * max(c, .2) / math.log(2 + S.degree(v))
                if s > best.get(v, (0,))[0] and s > nxt.get(v, (0,))[0]: nxt[v] = (s, pu + [v])
        front = sorted(nxt, key=lambda v: -nxt[v][0])[:beam]
        for v in front: best[v] = nxt[v]
    return best

def considerations(subjects, n=10):
    S = Store.get(); seeds = []
    for s in subjects:
        seeds.append([S.reg[x[0]['id']] for x in recall(s, k=2)])
    walks = [{} for _ in seeds]
    for i, ss in enumerate(seeds):
        for sd in ss:
            for v, sp in walk(S, sd).items():
                if sp[0] > walks[i].get(v, (0,))[0]: walks[i][v] = sp
    cand = {}
    for v in (set.intersection(*[set(w) for w in walks]) if len(walks) > 1 else set(walks[0])):
        support = math.prod(w[v][0] for w in walks)
        path = [u for w in walks for u in w[v][1]]
        regions = {S.shard_of.get(u) for u in path}
        surprise = len(regions) / max(len(set(path)), 1) + (0.5 if len(regions) > 1 else 0)
        cand[v] = (support * (1 + surprise), path)
    for ss in seeds:   # tensions / paradoxes / critiques / cross-region analogies touching the seeds
        for sd in ss:
            for v, t, c in S.edges(sd) + S.edges(sd, True):
                if t in ('tension', 'paradox', 'analogy', 'critiques') and (t != 'analogy' or S.shard_of.get(v) != S.shard_of.get(sd)):
                    cand[v] = max(cand.get(v, (0, [])), (c * 1.2, [sd, v]))
    seedset = {v for ss in seeds for v in ss}; pick, per_region = [], {}
    def take(v):
        r = S.shard_of.get(v); x = S.note(S.ids[v])
        if v in pick or v in seedset or x.get('author') == 'synthesis' or per_region.get(r, 0) >= 2: return False
        per_region[r] = per_region.get(r, 0) + 1; pick.append(v); return True
    for v in sorted(cand, key=lambda v: -cand[v][0] * weight(S.note(S.ids[v]))):   # joining paths, tensions, analogies first
        if len(pick) >= n // 2: break
        take(v)
    ranked = [sorted(w, key=lambda v: -w[v][0]) for w in walks]   # then round-robin per subject, so every subject is represented
    pos = [0] * len(ranked)
    while len(pick) < n and any(p < len(r) for p, r in zip(pos, ranked)):
        for i, rk in enumerate(ranked):
            while pos[i] < len(rk):
                v = rk[pos[i]]; pos[i] += 1
                if take(v): cand.setdefault(v, (walks[i][v][0], walks[i][v][1])); break
            if len(pick) >= n: break
    return seeds, [(S.note(S.ids[v]), [S.note(S.ids[u])['title'] for u in dict.fromkeys(cand[v][1])]) for v in pick]

def generate(prompt, n=200):
    body = json.dumps({'prompt': prompt, 'n_predict': n, 'temperature': 0.7, 'top_k': 40, 'top_p': 0.95, 'seed': 42, 'cache_prompt': True,
                       'stop': ['<|im_end|>', '<|im_start|>']}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(CHAT_URL + '/completion', body, {'Content-Type': 'application/json'}), timeout=900))
    return (r.get('content') or '').strip()

def deep(subjects, save=True):
    """The deep pass lives in dap's one pipeline (rag/pipeline.py deep_stage: considerations -> Ponder -> synthesis note)."""
    import pipeline
    return pipeline.deep_stage(subjects, save=save)

def save_synthesis(subjects, text, evidence):
    S = Store.get(); regp = os.path.join(ROOT, 'registry.json'); reg = json.load(open(regp))
    nid = 'synthesis-' + '-'.join(re.sub(r'[^a-z0-9]+', '-', fold(s)).strip('-') for s in subjects) + time.strftime('-%Y%m%d-%H%M')
    num = reg['next_num']; reg['nums'][nid] = num; reg['next_num'] += 1
    first = S.note(evidence[-1]) if evidence else None
    rels = []   # symmetric 'related' links live on the lower num: evidence notes get the link to this synthesis
    for e in dict.fromkeys(evidence):
        if e in S.reg:
            y = S.note(e); y['relations'] = sorted(set(map(tuple, y['relations'])) | {('related', nid, None, 0.5, 'synthesis')})
            open(V.path_for(ROOT, e), 'w', encoding='utf-8').write(V.dumps(y))
    n = {'id': nid, 'num': num, 'home': first['home'] if first else '#3', 'title': 'grokthought: ' + ' + '.join(subjects), 'author': 'synthesis',
         'source': 'gt3 deep mode', 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'definition': text.split('\n\n')[0][:600], 'body': text, 'relations': rels}
    p = V.path_for(ROOT, nid); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w', encoding='utf-8').write(V.dumps(n)); json.dump(reg, open(regp, 'w'), ensure_ascii=False, sort_keys=True, indent=0)
    import embsvc; embsvc.ensure(EMB_URL)
    subprocess.run([sys.executable, os.path.join(HOME, 'gt3', 'build_v3.py'), ROOT, '--lexdat', LEXDAT, '--emb-url', EMB_URL], stdout=sys.stderr)
    Store._s = None
    return nid

if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'deep':
        subs = [s.strip() for s in ' '.join(sys.argv[2:]).split('+') if s.strip()]
        print(deep(subs, save=llmconf.need('GT_SAVE') != '0'))
    else:
        for n, rel in recall(' '.join(sys.argv[1:])):
            print(f"{n['score']:.3f} {n['taxonomy']} {n['id']} [{n['author']}/{n['kind']}]: {n['summary'][:70]} | {'; '.join(rel)}")
        print(timing, file=sys.stderr)
