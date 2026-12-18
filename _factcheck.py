"""_factcheck: multi-source fact checking for dap tools (create_notes, fact_check). Not a tool itself (leading underscore).
Flow: web_search (DuckDuckGo, Wikipedia fallback) -> read distinct-domain pages with tools/read_page.py until DAP_FC_SOURCES are
readable (failed domains are remembered in kb/fc_domain_fails.json; DAP_FC_BLOCKLIST domains and pages that fail DAP_FC_FAIL_MAX
times are skipped; commercial/shop pages are skipped) -> the local model extracts atomic claims per page -> claims are grouped by an
LLM-free agreement rule: embedding cosine >= DAP_FC_SIM and stemmed content-word overlap >= DAP_FC_OVERLAP (subject words excluded),
numbers/time expressions consistent. Origin-time claims whose times conflict ("4,000 years" vs "12th century") are dropped as
contradicted. A group counts as supported when its claims come from >= DAP_FC_MIN_SOURCES domains. Status: verified (a supported
group exists); single-source (no agreement: claims of the most authoritative page, Wikipedia > official body > other); unreadable
(no page read). Settings: config.env only (DAP_FC_*). Updated 2026-12-16 (fc2)."""
import json, os, re, sys, importlib.util, urllib.parse, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ['LLM_HOME'], 'rag'))
import llmconf as C

def knobs():
    k = dict(sources=int(C.need('DAP_FC_SOURCES')), min_src=int(C.need('DAP_FC_MIN_SOURCES')), sim=float(C.need('DAP_FC_SIM')),
             overlap=float(C.need('DAP_FC_OVERLAP')), max_claims=int(C.need('DAP_FC_MAX_CLAIMS')), claim_n=int(C.need('DAP_FC_CLAIM_N')),
             fail_max=int(C.need('DAP_FC_FAIL_MAX')), max_fetch=int(C.need('DAP_FC_MAX_FETCH')))
    k['contra'] = float(C.need('DAP_FC_CONTRA_SIM'))
    k['block'] = {d.strip().lower() for d in C.need('DAP_FC_BLOCKLIST').split(',') if d.strip()}
    return k

def _log(m): print(f'factcheck: {m}', file=sys.stderr)

def _mod(name):
    sp = importlib.util.spec_from_file_location('dap_fc_' + name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

QUOTES = "\"'" + chr(96) + ''.join(chr(c) for c in (0x201c, 0x201d, 0x2018, 0x2019, 0x00ab, 0x00bb, 0x2039, 0x203a)) + "()[]{}<>"
def clean_topic(s):
    """Strip surrounding quotes/brackets and punctuation: '\"bobsled\".' -> 'bobsled'."""
    s = str(s or '').strip()
    prev = None
    while s != prev:
        prev = s
        s = s.strip().strip(QUOTES).strip()
        s = s.strip(' \t.,;:!?').strip()
    return re.sub(r'\s+', ' ', s)

_SLD = {'co', 'com', 'org', 'net', 'ac', 'gov', 'edu'}
def domain(url):
    h = urllib.parse.urlparse(url).netloc.lower().split(':')[0]
    p = [x for x in h.split('.') if x]
    if len(p) >= 3 and p[-2] in _SLD and len(p[-1]) == 2: return '.'.join(p[-3:])
    return '.'.join(p[-2:])

SKIP_DOM = {'duckduckgo.com', 'youtube.com', 'facebook.com', 'instagram.com', 'tiktok.com', 'pinterest.com', 'x.com', 'twitter.com',
            'reddit.com', 'quora.com', 'amazon.com', 'ebay.com', 'etsy.com', 'walmart.com', 'alibaba.com', 'aliexpress.com'}
_SHOP_URL = re.compile(r'/(shop|store|products?|cart|collections|buy|pricing|checkout)(/|$|\?)', re.I)
_SHOP_TXT = re.compile(r'\b(add to cart|buy now|shop now|free shipping|add to bag|your cart|checkout|price:|sale price|%\s*off|'
                       r'start (?:your )?free trial|book a demo|request a demo|sign up for free|pricing)\b', re.I)

def _fails_path(): return os.path.join(C.need('LLM_HOME'), 'kb', 'fc_domain_fails.json')
def _fails():
    try: return json.load(open(_fails_path()))
    except Exception: return {}
def _note_fail(d, ok):
    f = _fails()
    f[d] = 0 if ok else f.get(d, 0) + 1
    try: json.dump(f, open(_fails_path(), 'w'), sort_keys=True)
    except Exception: pass

def search(query, k):
    """-> [(title, url, snippet)] distinct domains, best first, blocked/failed/shop URLs removed."""
    ws = _mod('web_search'); res = []
    for f in (ws.ddg_lite, ws.ddg):
        try: res = f(query, n=20)
        except Exception as e: _log(f'{f.__name__} failed ({type(e).__name__})'); res = []
        if res: break
    try: res = res + ws.wiki(query, n=2)
    except Exception: pass
    fails = _fails(); out, seen = [], set()
    for t, u, s in res:
        d = domain(u)
        if d in seen or d in SKIP_DOM or d in k['block'] or u.lower().split('?')[0].endswith('.pdf'): continue
        if fails.get(d, 0) >= k['fail_max']: _log(f'skip {d}: failed {fails[d]} times before'); continue
        if _SHOP_URL.search(urllib.parse.urlparse(u).path): _log(f'skip {u}: shop URL'); continue
        seen.add(d); out.append((t, u, s))
    return out

def _commercial(url, title, text):
    if _SHOP_TXT.search(text[:6000]): return 'shop words'
    lab = domain(url).split('.')[0]
    tl = (title or '').lower()
    if lab and lab in tl and re.search(r'\b(os|platform|software|saas|app|solutions|pricing|products?|company|inc)\b', tl) \
            and not re.search(r'\b(sport|history|olympic|wiki)\b', tl):
        return 'company site'
    return ''

def read_pages(results, k):
    """-> [{'url','domain','title','text'}] for up to DAP_FC_SOURCES readable, non-commercial pages."""
    rp = _mod('read_page'); pages, tried = [], 0
    for t, u, s in results:
        if len(pages) >= k['sources'] or tried >= k['max_fetch']: break
        tried += 1; d = domain(u)
        r = rp.run(u)
        if r.startswith(('Error', 'No readable')):
            _log(f'skip {u}: {r[:70]}'); _note_fail(d, False); continue
        m = re.match(r'Source: (\S+)\nTitle: ([^\n]*)\n\n(.*)', r, re.S)
        text = (m.group(3) if m else r).strip(); title = m.group(2).strip() if m else t
        if len(text) < 200: _log(f'skip {u}: too little text'); continue
        why = _commercial(u, title, text)
        if why: _log(f'skip {u}: commercial page ({why})'); continue
        _note_fail(d, True)
        pages.append({'url': m.group(1) if m else u, 'domain': d, 'title': title, 'text': text})
    return pages

def embed(texts):
    import embsvc
    url = C.need('LLM_EMB_URL'); embsvc.ensure(url)
    body = json.dumps({'input': ['clustering: ' + t for t in texts]}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url.rstrip('/') + '/v1/embeddings', body, {'Content-Type': 'application/json'}), timeout=120))
    import numpy as np
    M = np.asarray([d['embedding'] for d in r['data']], dtype=np.float32)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)

def generate(prompt_text, n):
    import core
    return core.run_llm_http(core.prompt('You extract facts from text. Output only what is asked.', prompt_text), n_predict=n, temperature=0.2)[0]

def extract(page, subject, k, question=False):
    """Model: atomic claims about subject (or that help answer a question) stated in one page."""
    what = f'that help answer the question "{subject}"' if question else f'about {subject}'
    p = (f'List up to {k["max_claims"]} short factual statements {what} that the text below states. '
         + ('One per line, each a full sentence. ' if question else f'One per line, each a full sentence that names {subject}. ')
         + f'Only facts written in the text, copied closely; no opinions. If the text has none, write NONE.'
         f'\n\nText ({page["domain"]}):\n{page["text"]}')
    out = []
    for line in generate(p, k['claim_n']).split('\n'):
        c = re.sub(r'^\s*(?:[-*' + chr(0x2022) + r']|\d+[.)])\s*', '', line).strip().strip('"')
        if 25 <= len(c) <= 320 and 'NONE' not in c and not re.search(r'\b(?:the|this) (?:text|passage|article)\b', c, re.I):
            out.append(c if c.endswith(('.', '!', '?')) else c + '.')
    return out[:k['max_claims']]

NOW = 2026
_CENT = re.compile(r'\b(\d{1,2})(?:st|nd|rd|th)[- ]century(?:\s+(BC|BCE))?', re.I)
_W = {'a': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
      'twenty': 20, 'fifty': 50, 'hundred': 100, 'thousand': 1000}
_N = r'(?:\d[\d,]*|(?:a|one|two|three|four|five|six|seven|eight|nine|ten|twenty|fifty|several)\s+hundred|(?:a|one|two|three|four|five)\s+thousand|hundred|thousand)'
_AGO = re.compile(r'\b(' + _N + r')\s+years?\s+(?:ago|old)\b|\b(?:over|more than|at least|about|around|some)\s+(' + _N + r')\s+years\b', re.I)
def _num(x):
    x = x.strip().lower()
    if re.fullmatch(r'[\d,]+', x): return int(x.replace(',', ''))
    return 1
def _val(x):
    x = x.strip().lower()
    if re.fullmatch(r'[\d,]+', x): return int(x.replace(',', ''))
    p = x.split()
    if len(p) == 1: return 1000 if p[0] == 'thousand' else 100 if p[0] == 'hundred' else _W.get(p[0], 0)
    return _W.get(p[0], 1) * (1000 if p[1] == 'thousand' else 100)
_YEAR = re.compile(r'\b(1\d{3}|20[0-2]\d)\b(?:\s*(BC|BCE))?', re.I)
def times(s):
    """-> list of (lo_age, hi_age) in years before NOW."""
    out = []
    for m in _CENT.finditer(s):
        c = int(m.group(1))
        if m.group(2): out.append((NOW + (c - 1) * 100, NOW + c * 100))
        else: out.append((NOW - c * 100, NOW - (c - 1) * 100 + 1))
    for m in _AGO.finditer(s):
        n = _val(m.group(1) or m.group(2)); out.append((n, n * 3) if m.group(2) else (n * 0.75, n * 1.25))
    for m in _YEAR.finditer(s):
        y = int(m.group(1)); a = NOW + y if m.group(2) else NOW - y; out.append((a - 1, a + 1))
    return out

_NUMRE = re.compile(r'\d[\d,]*(?:\.\d+)?')
def nums(s):
    out = {x.replace(',', '').rstrip('.') for x in _NUMRE.findall(s)}
    for m in re.finditer(r'\b' + _N + r'\b', s, re.I):
        if not m.group(0)[0].isdigit(): out.add(str(_val(m.group(0))))
    return out
def time_compat(a, b):
    ta, tb = times(a), times(b)
    return bool(ta and tb and _ORIGIN.search(a) and _ORIGIN.search(b) and any(x[0] <= y[1] and y[0] <= x[1] for x in ta for y in tb))
_ORIGIN = re.compile(r'\b(dates? back|dating back|origin\w*|began|begin\w*|start\w*|first (?:built|practi[cs]ed|developed|recorded)|'
                     r'history|ancient|developed|built|invented|emerged|\d[\d,]*\s+years)\b', re.I)

def time_conflict(a, b):
    ta, tb = times(a), times(b)
    if not ta or not tb or not (_ORIGIN.search(a) and _ORIGIN.search(b)): return False
    return not any(x[0] <= y[1] and y[0] <= x[1] for x in ta for y in tb)

def nums_ok(a, b):
    na, nb = nums(a), nums(b)
    if na and nb and not (na & nb) and not time_compat(a, b): return False
    return not time_conflict(a, b)

_STOP = set('a an the of and or but in on at to for from by with about as is are was were be been it its this that these those which who whom '
            'has have had not no also can may such than then their they them there into over under more most other some'.split())
def stem(w):
    for suf in ('ing', 'ed', 'es', 's'):
        if w.endswith(suf) and len(w) - len(suf) >= 4: return w[:-len(suf)]
    return w
def cwords(s, subj=()):
    return {stem(w) for w in re.findall(r'[a-z0-9]+', s.lower()) if len(w) > 2 and w not in _STOP} - set(subj)

def overlap(a, b, subj):
    A, B = cwords(a, subj), cwords(b, subj)
    return len(A & B) / max(1, min(len(A), len(B)))

def agree(sim, a, b, subj, k):
    if re.search(r'\bnational\b', a, re.I) != re.search(r'\bnational\b', b, re.I) and \
            (re.search(r'\binternational\b', a + ' ' + b, re.I)): return False
    ov = overlap(a, b, subj) >= k['overlap'] or time_compat(a, b)
    return sim >= k['sim'] and ov and nums_ok(a, b)

def subj_words(subject):
    ws = {stem(w) for w in re.findall(r'[a-z0-9]+', subject.lower())}
    return ws | {w[:-1] for w in ws if w.endswith('h')} | {w + 'h' for w in ws}   # bobsled ~ bobsleigh

def cross_check(pages, claims_by_page, subject, k):
    """-> (kept [{'claim','sources':[i..],'support'}], dropped_count, contradicted [claims])."""
    flat = [(i, c) for i, cs in enumerate(claims_by_page) for c in cs]
    if not flat: return [], 0, []
    M = embed([c for _, c in flat]); S = M @ M.T
    subj = subj_words(subject)
    contra = set()
    for a, (i, c) in enumerate(flat):
        for b, (j, d) in enumerate(flat):
            if pages[i]['domain'] != pages[j]['domain'] and S[a, b] >= k['contra'] and time_conflict(c, d):
                contra.add(a); contra.add(b)
    parent = list(range(len(flat)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a in range(len(flat)):
        for b in range(a + 1, len(flat)):
            if flat[a][0] != flat[b][0] and a not in contra and b not in contra and agree(S[a, b], flat[a][1], flat[b][1], subj, k):
                parent[find(a)] = find(b)
    groups = {}
    for a in range(len(flat)):
        if a not in contra: groups.setdefault(find(a), []).append(a)
    kept, in_kept = [], set()
    for g in groups.values():
        doms = {}
        for a in g: doms.setdefault(pages[flat[a][0]]['domain'], flat[a][0])
        if len(doms) < k['min_src']: continue
        in_kept |= set(g)
        best = max(g, key=lambda a: (sum(1 for b in g if b != a and agree(S[a, b], flat[a][1], flat[b][1], subj, k)), len(flat[a][1])))
        kept.append({'claim': flat[best][1], 'sources': sorted(set(doms.values())), 'support': len(doms)})
    kept.sort(key=lambda x: (-x['support'], -len(x['claim'])))
    kept = kept[:k['max_claims']]
    return kept, len(flat) - len(in_kept), [flat[a][1] for a in sorted(contra)]

def authority(p):
    d = p['domain']
    if d.startswith('wikipedia.org'): return 0
    if d.endswith('.gov') or d.endswith('.edu') or re.search(r'(olympic|ibsf|federation|teamusa|britannica|museum)', d): return 1
    if d.endswith('.org'): return 2
    return 3

def check(subject, query=None, question=False):
    """-> {'status': verified|single-source|unreadable, 'verified': bool, 'claims': [...], 'pages': [...], 'texts', 'dropped',
    'contradicted', 'single_page': i or None, 'reason': str, 'extracted': n}"""
    k = knobs(); subject = clean_topic(subject)
    res = search(clean_topic(query or subject), k)
    pages = read_pages(res, k)
    info = {'status': 'unreadable', 'verified': False, 'claims': [], 'pages': [{'url': p['url'], 'domain': p['domain']} for p in pages],
            'texts': [p['text'] for p in pages], 'dropped': 0, 'contradicted': [], 'single_page': None, 'reason': '', 'extracted': 0}
    if not pages:
        info['reason'] = 'no source page could be read'; return info
    claims = [extract(p, subject, k, question) for p in pages]
    if not any(claims) and not question:   # pages read but the model listed nothing: use the pages' own sentences about the subject
        sw = subj_words(subject)
        for i, p in enumerate(pages):
            ss = [x.strip() for x in re.split(r'(?<=[.!?])\s+', p['text']) if 40 <= len(x.strip()) <= 320]
            claims[i] = [x for x in ss if cwords(x) & sw][:k['max_claims']]
    info['extracted'] = sum(map(len, claims))
    kept, dropped, contra = cross_check(pages, claims, subject, k)
    info.update(claims=kept, dropped=dropped, contradicted=contra)
    if kept:
        info.update(status='verified', verified=True)
    else:
        order = sorted(range(len(pages)), key=lambda i: (authority(pages[i]), -len(claims[i]), i))
        i = next((i for i in order if claims[i]), None)
        if i is None:
            info['reason'] = 'no page stated usable facts'
        else:
            info.update(status='single-source', single_page=i, claims=[{'claim': c, 'sources': [i], 'support': 1} for c in claims[i]],
                        reason=f'no claim was supported by {k["min_src"]} independent sources')
    _log(f'{subject!r}: {len(pages)} pages, {info["extracted"]} claims, kept {len(kept)}, dropped {dropped}, '
         f'contradicted {len(contra)}, status {info["status"]}')
    return info

def cite(info):
    """Compact text: kept claims with [n] markers and the numbered source list (used pages only)."""
    used = sorted({i for c in info['claims'] for i in c['sources']})
    num = {i: n + 1 for n, i in enumerate(used)}
    lines = [f"- {c['claim']} " + ''.join(f'[{num[i]}]' for i in c['sources']) for c in info['claims']]
    return '\n'.join(lines), [info['pages'][i]['url'] for i in used]
