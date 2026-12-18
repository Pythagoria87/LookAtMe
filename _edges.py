"""_edges: typed, calibrated edges for new notes (create_notes). Not a tool itself (leading underscore).
Candidates: entities the note's text names that exist in the store (gt3 trie phrase/word hits whose title appears in the text) plus the
top recall hits for title + definition. Type: from the store's closed 16-type vocabulary (notes_v3.TYPES) by sentence patterns in the
definition/body ("X is the hunting ..." -> is-a hunting; "by means of a trained bird of prey" -> depends-on bird-of-prey; "native to",
"part of", "causes", "prevents", "example of", ...); no pattern -> related. Confidence: score s = 0.5 * percentile of the
embedding cosine among existing edges of that type + 0.25 * specificity (1 pattern-typed, 0.7 named in the text, 0.4 recall only)
+ 0.25 * source support (share of the note's source pages naming the target); conf = the existing conf distribution of that type at
quantile s, capped at DAP_EDGE_CONF_MAX (never a flat 1.0). Distributions: DAP_EDGE_STATS, built from a sample of the store
('python tools/_edges.py --build'; rebuilt automatically when missing). Settings: config.env only. Added 2026-12-16."""
import bisect, json, os, re, sys, random, urllib.request
sys.path[:0] = [os.path.join(os.environ['LLM_HOME'], 'rag'), os.path.join(os.environ['LLM_HOME'], 'gt3')]
import llmconf as C

def knobs():
    return dict(stats=C.need('DAP_EDGE_STATS'), max=int(C.need('DAP_EDGE_MAX')), cap=float(C.need('DAP_EDGE_CONF_MAX')), min=float(C.need('DAP_EDGE_CONF_MIN')),
                sample=int(C.need('DAP_EDGE_SAMPLE')))

def _log(m): print(f'edges: {m}', file=sys.stderr)

def _q(v):
    v = sorted(v)
    return [round(v[min(len(v) - 1, int(i * (len(v) - 1) / 100))], 4) for i in range(101)] if v else []

def _store():
    import gt3, numpy as np
    S = gt3.Store.get()
    def vec(nid):
        num = S.reg.get(nid)
        reg = S.shard_of.get(num) if num is not None else None
        if reg is None: return None
        nums, M = S.vec('#' + str(reg).lstrip('#'))
        i = int(np.searchsorted(nums, num))
        return M[i].astype(np.float32) if i < len(nums) and nums[i] == num else None
    return S, vec

def build_stats(path=None, sample=None):
    import notes_v3 as V, numpy as np
    k = knobs(); path = path or k['stats']; sample = sample or k['sample']
    root = C.need('GT_V3'); ids = list(json.load(open(os.path.join(root, 'registry.json')))['nums'])
    random.seed(7); pick = random.sample(ids, min(sample, len(ids)))
    S, vec = _store(); conf, cos = {}, {}
    for nid in pick:
        try: x = V.loads(open(V.path_for(root, nid), encoding='utf-8').read())
        except Exception: continue
        if x.get('author') == 'user' and x.get('source') == 'gt': continue   # old flat-1.0 dap edges are not a reference
        a = vec(nid)
        for t, b, _, c, src in x['relations']:
            conf.setdefault(t, []).append(c)
            v = vec(b) if a is not None else None
            if v is not None: cos.setdefault(t, []).append(float(a @ v))
    typed = [c for t, v in conf.items() if t != 'related' for c in v]; typed_cos = [c for t, v in cos.items() if t != 'related' for c in v]
    out = {'notes_sampled': len(pick), 'types': {t: {'n': len(v), 'conf_q': _q(v), 'cos_q': _q(cos.get(t, []))} for t, v in conf.items()}}
    out['types']['_typed'] = {'n': len(typed), 'conf_q': _q(typed), 'cos_q': _q(typed_cos)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
    return out

_ST = {}
def stats():
    if not _ST:
        p = knobs()['stats']
        _ST.update(json.load(open(p)) if os.path.exists(p) else build_stats(p))
    return _ST

def _base(t):
    T = stats()['types']
    if T.get(t, {}).get('n', 0) >= 30 and T[t]['cos_q']: return T[t]
    return T['related'] if t == 'related' else T['_typed']

def calibrate(t, cos, spec, support):
    """-> (conf, s). cos None -> its percentile counts as 0.5.
    s = 0.35 * percentile of the embedding cosine among existing edges of the type + 0.40 * specificity
    (1 pattern-typed, 0.7 named in the text, 0.4 recall only) + 0.25 * source support.
    The store's typed-edge confidences are nearly flat (p10..p90 = 0.90), so quantiles cannot separate links: conf is s mapped
    linearly onto DAP_EDGE_CONF_MIN..DAP_EDGE_CONF_MAX, so strong links score high and weak ones low. Never a flat 1.0."""
    b = _base(t); cq = b['cos_q'] or _base('related')['cos_q']
    cp = 0.5 if cos is None or not cq else bisect.bisect_left(cq, cos) / len(cq)
    s = max(0.0, min(1.0, 0.35 * cp + 0.40 * spec + 0.25 * support))
    k = knobs()
    return round(k['min'] + (k['cap'] - k['min']) * s, 2), s

def tpat(title):
    ws = re.findall(r'[A-Za-z0-9]+', title)
    return r'\b' + r'[\s-]+'.join(re.escape(w) + r'(?:e?s)?' for w in ws) + r'\b' if ws else None

_ISA_STOP = re.compile(r'\s(?:of|in|on|that|which|who|by|for|with|from|where|used|to|and)\s|[,;:.(]')
def _isa_head(defn):
    m = re.search(r'\b(?:is|are|was|were|refers to)\s+(?:a|an|the|one of the)?\s*', defn, re.I)
    if not m: return ''
    rest = defn[m.end():]
    k = re.match(r'(?:\w+\s+){0,2}?(?:type|form|kind|branch|style|method|variety|species|genus|class|practice|art|sport|sort)s?\s+of\s+(?:the\s+|a\s+|an\s+)?', rest, re.I)
    if k: rest = rest[k.end():]
    s = _ISA_STOP.search(' ' + rest)
    return (' ' + rest)[:s.start()].strip() if s else rest[:80]

RULES = [   # (type, pattern before the target)
    ('depends-on', r'\b(?:using|uses?|use of|used|by means of|with the help of|relies on|rely on|requires?|employs?|trained)\b[^.;]{0,50}?'),
    ('member-of', r'\b(?:member|part|one) of (?:the )?'),
    ('located-in', r'\b(?:located|found|native|endemic|based|situated|lives?) (?:in|to) (?:the )?'),
    ('causes', r'\b(?:causes?|leads? to|results? in|produces?|induces?)\b[^.;]{0,30}?'),
    ('enables', r'\b(?:enables?|allows?|makes? possible)\b[^.;]{0,30}?'),
    ('prevents', r'\b(?:prevents?|protects? against|inhibits?|blocks?)\b[^.;]{0,30}?'),
    ('exemplifies', r'\b(?:example|instance) of\b[^.;]{0,20}?'),
    ('precedes', r'\b(?:precursor|predecessor|ancestor) (?:of|to)\b[^.;]{0,20}?'),
]
def type_of(defn, body, cand_title):
    """-> (type, pattern_hit)."""
    tp = tpat(cand_title)
    if not tp: return 'related', False
    if re.search(tp + r'\s*$', _isa_head(defn), re.I) or re.fullmatch(tp, _isa_head(defn), re.I): return 'is-a', True
    text = defn + ' ' + body
    for t, pre in RULES:
        if re.search(pre + r'(?:a |an |the )?(?:\w+ ){0,2}?' + tp, text, re.I): return t, True
    return 'related', False

def note_vec(title, defn):
    import embsvc, numpy as np
    url = C.need('LLM_EMB_URL'); embsvc.ensure(url)
    body = json.dumps({'input': ['search_document: ' + title + '. ' + (defn or '')[:1500]]}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url.rstrip('/') + '/v1/embeddings', body, {'Content-Type': 'application/json'}), timeout=120))
    v = np.asarray(r['data'][0]['embedding'], dtype=np.float32); return v / (np.linalg.norm(v) + 1e-9)

def infer(nid, title, defn, body, source_texts=None, user_text=False):
    """-> [(type, target_id, conf, why)] best first, at most DAP_EDGE_MAX. source_texts: page texts of a verified note."""
    import gt3, notes_v3 as V, recall_store
    root = C.need('GT_V3'); text = (defn or '') + ' ' + (body or '')
    words = set(re.findall(r'[a-z0-9]+', text.lower()))
    cands = {}
    try:
        for cid, (sc, kind, how) in gt3.trie_hits(text[:3000]).items(): cands[cid] = 'named'
    except Exception as e: _log(f'trie failed ({type(e).__name__})')
    try:
        for n, _ in recall_store.recall(f'{title}. {defn}', k=6): cands.setdefault(n['id'], 'recall')
    except Exception as e: _log(f'recall failed ({type(e).__name__})')
    S, vec = _store()
    try: me = note_vec(title, defn)
    except Exception as e: me = None
    rel_p10 = (_base('related')['cos_q'] or [0.0] * 101)[10]
    out = []
    for cid, src in cands.items():
        if cid == nid: continue
        try: x = V.loads(open(V.path_for(root, cid), encoding='utf-8').read())
        except Exception: continue
        ct = x.get('title') or cid; tp = tpat(ct)
        named = bool(tp and re.search(tp, text, re.I))
        if src == 'named' and not named: continue
        if x.get('aliases') and not any(set(re.findall(r'[a-z0-9]+', a.lower())) & words for a in x['aliases']): continue   # other sense
        v = vec(cid); cos = float(me @ v) if me is not None and v is not None else None
        t, hit = type_of(defn or '', body or '', ct) if named else ('related', False)
        spec = 1.0 if hit else 0.7 if named else 0.4
        if source_texts: support = sum(1 for s in source_texts if tp and re.search(tp, s, re.I)) / len(source_texts)
        else: support = 0.5 if user_text else 0.0
        conf, s = calibrate(t, cos, spec, support)
        out.append((t, cid, conf, f'{src}, cos {cos if cos is None else round(cos, 2)}, spec {spec}, support {round(support, 2)}, s {round(s, 2)}', s))
    titles = {cid: (_title_of(cid) or cid) for _, cid, *_ in out}
    keep = []
    for e in out:   # 'bird' inside 'bird of prey': keep only the longest named entity unless the short one also stands alone
        tp = tpat(titles[e[1]]); longer = [titles[f[1]] for f in out if f is not e and len(titles[f[1]]) > len(titles[e[1]])
                                           and tp and re.search(tp, titles[f[1]], re.I)]
        rest = text
        for lt in longer: rest = re.sub(tpat(lt), ' ', rest, flags=re.I)
        if longer and not re.search(tp, rest, re.I): continue
        keep.append(e)
    keep.sort(key=lambda e: -e[4])
    return [e[:4] for e in keep[:knobs()['max']]]

def _title_of(cid):
    import notes_v3 as V
    try: return V.loads(open(V.path_for(C.need('GT_V3'), cid), encoding='utf-8').read()).get('title')
    except Exception: return None

if __name__ == '__main__':
    if '--build' in sys.argv:
        st = build_stats()
        for t, v in sorted(st['types'].items(), key=lambda kv: -kv[1]['n']):
            print(t, v['n'], 'conf p10/p50/p90', [v['conf_q'][i] for i in (10, 50, 90)] if v['conf_q'] else '-',
                  'cos p10/p50/p90', [v['cos_q'][i] for i in (10, 50, 90)] if v['cos_q'] else '-')
