"""create_notes: plain-language note creation (\"make a note about sleep\", \"make 5 entries on the topic of X\").
Facts: unless the user typed the text, each entry is researched: web_search -> read_page on the top distinct-domain pages ->
the model extracts claims -> only claims >= DAP_FC_MIN_SOURCES independent sources support are kept (tools/_factcheck.py);
body + definition are composed from those claims, source URLs go to source/meta.sources, meta.status = verified. Fewer readable
sources (or no cross-checked claim) -> the model writes it and meta.status = unverified. N entries: the model lists N subtopics,
each is researched separately.
Edges: typed from the store's 16-type vocabulary with calibrated confidence (tools/_edges.py), incl. entities the text names.
Writes go through the one growth recipe (gt3/gtcli.py new). Never deletes or overwrites: a taken slug gets -2, -3, ...
Home: pick_home (recall hits weighted by embedding similarity; personal wording -> #3.2). Updated 2026-12-16 (fact check)."""
import json, os, re, subprocess, sys, time, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _factcheck as F, _edges as E

NAME = 'create_notes'
DESC = 'create one or more notes on a topic in the knowledge tree (gt new; home picked automatically)'
ARGS = {'topic': 'the topic', 'count': 'number of entries (default 1)', 'title': 'title (1 entry)',
        'body': 'note text (1 entry)', 'definition': 'one-sentence definition (optional)',
        'entries': 'several entries: list or JSON list of {title, body, definition}'}
CONFIRM = False     # creating adds notes only; nothing is changed or removed
DIRECT = True
EXPLICIT = True
ROUTE_ORDER = 4
MAX_N = 10
HOME_DIR = os.environ.get('LLM_HOME') or os.path.expanduser('~/llm')
ROOT = os.environ['GT_V3']   # config.env
GTCLI = os.path.join(HOME_DIR, 'gt3', 'gtcli.py')
FALLBACK_HOME = '#3.2'
_NUM = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
        'a': 1, 'an': 1, 'another': 1, 'some': 3, 'several': 3, 'few': 3}

def _log(m): print(f'create_notes: {m}', file=sys.stderr)

def _slug(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', '-', s).strip('-')[:60] or 'note'

def _taken(nid, reg):
    sys.path.insert(0, os.path.join(HOME_DIR, 'gt3'))
    import notes_v3 as V
    return (nid in reg or os.path.exists(V.path_for(ROOT, nid))
            or os.path.exists(os.path.join(ROOT, 'quarantine', nid + '.md')))

def _uniq(base, reg):
    nid, k = base, 2
    while _taken(nid, reg):
        nid, k = f'{base}-{k}', k + 1
    return nid

def _registry():
    return json.load(open(os.path.join(ROOT, 'registry.json')))['nums']

def _valid_homes():
    try:
        r = json.load(open(os.path.join(ROOT, 'regions.json')))
        return {h for v in r.values() for h in v['homes']} | set(r)
    except Exception:
        return set()

def _taxonomy():
    out = []
    try:
        for line in open(os.path.join(HOME_DIR, 'lexdat', 'taxonomy.yaml'), encoding='utf-8'):
            m = re.search(r'id:\s*"([^"]+)".*?name:\s*"([^"]*)"', line)
            if m and 'status: retired' not in line:
                out.append((m.group(1), m.group(2)))
    except Exception:
        pass
    return out

_STOP = set('a an the of and or in on at to for from by with about as is are note notes entry entries topic make'.split())
def _words(s):
    return {w[:6] for w in re.findall(r'[a-z0-9]+', (s or '').lower()) if len(w) > 2 and w not in _STOP}

def _note(nid):
    try:
        sys.path.insert(0, os.path.join(HOME_DIR, 'gt3'))
        import notes_v3 as V
        return V.loads(open(V.path_for(ROOT, nid), encoding='utf-8').read())
    except Exception:
        return {}

def pick_home(topic, texts=()):
    """-> (home, why). Personal wording (my/me/...) -> #3.2. Else: score = embedding similarity of each gt3 recall hit's
    title+definition to the topic (+ entry titles/definitions), summed per home; hits whose note has a sense alias
    (e.g. sleep = the band) absent from the text count half. Then taxonomy-name word match, else #3.2."""
    ctx = ' '.join([topic] + [t for t in texts if t]).strip()[:600]
    if re.search(r"\b(my|mine|me|i|i'm|i've|we|our|us)\b", ctx, re.I):
        return FALLBACK_HOME, 'personal'
    valid = _valid_homes()
    try:
        sys.path.insert(0, os.path.join(HOME_DIR, 'rag'))
        import recall_store, gt3
        hits = recall_store.recall(ctx, k=8)
        qv = gt3.qvec(ctx) if hits else None
    except Exception as e:
        _log(f'recall failed ({type(e).__name__})'); hits, qv = [], None
    cw = _words(ctx)
    score, senses = {}, set()
    for n, _ in hits:
        h = n.get('taxonomy') or n.get('home')
        if not h or (valid and h not in valid):
            continue
        full = _note(n['id'])
        sim = 0.5
        if qv is not None:
            try:
                sim = max(0.0, float(gt3.qvec((full.get('title') or n.get('title') or n['id']) + '. ' + (full.get('definition') or '')[:300]) @ qv))
            except Exception:
                pass
        aliases = full.get('aliases') or []
        if aliases and not any(_words(a) & cw for a in aliases):
            sim *= 0.5
            senses |= {w for al in aliases for w in _words(al)}   # other-sense markers, e.g. 'band'
        score[h] = score.get(h, 0) + sim
    if senses:   # re-score: notes of the other sense (id/title carries its marker) count half
        score = {}
        for n, _ in hits:
            h = n.get('taxonomy') or n.get('home')
            if not h or (valid and h not in valid):
                continue
            full = _note(n['id']); sim = 0.5
            try:
                sim = max(0.0, float(gt3.qvec((full.get('title') or n['id']) + '. ' + (full.get('definition') or '')[:300]) @ qv))
            except Exception:
                pass
            if (_words(n['id'].replace('-', ' ')) | _words(full.get('title') or '')) & senses or \
                    (full.get('aliases') and not any(_words(al) & cw for al in full['aliases'])):
                continue   # other sense: leave it out
            score[h] = score.get(h, 0) + sim
    if score:
        return max(score, key=score.get), 'recall hits'
    tw = _words(topic)
    best, bs = None, 0
    for hid, name in _taxonomy():
        s = len(tw & _words(name))
        if s > bs and (not valid or hid in valid):
            best, bs = hid, s
    if best:
        return best, 'taxonomy name'
    return FALLBACK_HOME, 'fallback'

def _gen(prompt, n):
    import core
    return core.run_llm_http(core.prompt('You write short factual encyclopedia text. Output only what is asked.', prompt), n_predict=n, temperature=0.4)[0]

def _subtopics(topic, n, avoid=()):
    """Model: n distinct subtopic titles of topic (titles only; their facts come from the web check)."""
    out, seen = [], {a.lower() for a in avoid} | {topic.lower()}
    for _ in range(2):
        if len(out) >= n: break
        txt = _gen(f'List {n - len(out) + 2} distinct subtopics of "{topic}", one short title per line, no numbering, no explanations.'
                   + (' Do not repeat: ' + '; '.join(sorted(seen)) if seen else ''), 20 * n + 40)
        for line in txt.split('\n'):
            t = re.sub(r'^\s*(?:[-*\u2022]|\d+[.)])\s*', '', line).strip().strip('"').rstrip('.:')
            if 2 < len(t) <= 70 and t.lower() not in seen:
                seen.add(t.lower()); out.append(t)
            if len(out) >= n: break
    return out

def _draft_one(title, topic):
    """Unverified fallback: the model writes definition + body from memory."""
    txt = _gen(f'Write a short factual encyclopedia note on "{title}"' + (f' (topic: {topic})' if topic.lower() != title.lower() else '')
               + '. Output exactly 2 lines:\nDefinition: <one sentence>\nBody: <2-4 sentences>', 260)
    d = re.search(r'Definition:\s*(.+)', txt); b = re.search(r'Body:\s*(.+)', txt, re.S)
    body = (b.group(1).strip() if b else txt.strip())
    return (d.group(1).strip() if d else _first_sentence(body)), body

def _entries(entries):
    if isinstance(entries, str) and entries.strip():
        try:
            entries = json.loads(entries)
        except ValueError:
            entries = [{'title': '', 'body': entries}]
    if isinstance(entries, dict):
        entries = [entries]
    out = []
    for e in entries or []:
        if isinstance(e, str):
            e = {'title': '', 'body': e}
        if isinstance(e, dict):
            out.append({'title': F.clean_topic(e.get('title')), 'definition': str(e.get('definition') or '').strip(),
                        'body': str(e.get('body') or e.get('content') or '').strip()})
    return out

def _first_sentence(s):
    m = re.match(r'\s*(.+?[.!?])(\s|$)', s, re.S)
    return (m.group(1) if m else s).strip()[:300]

def _compose(title, claims):
    """Kept claims -> (definition, body): a 'X is/are ...' claim leads; the rest follow by support."""
    tp = E.tpat(title) or re.escape(title)
    lead = next((c for c in claims if re.match(r'^\W*(?:the\s+)?' + tp + r'\s+(?:is|are|was|were|refers)\b', c['claim'], re.I)), claims[0])
    rest = [c for c in claims if c is not lead]
    return lead['claim'], ' '.join([lead['claim']] + [c['claim'] for c in rest])

_ROUTED = {}   # body text the user typed in a routed request ("make a note about X: <text>"); T.call passes only ARGS

def _region(home):
    """(region id, region name) of a home from kb/v3/regions.json."""
    try:
        r = json.load(open(os.path.join(ROOT, 'regions.json')))
        for k, v in r.items():
            if home == k or home in v.get('homes', []):
                return k, v.get('name', '')
    except Exception:
        pass
    return '', ''

def _fmt(nid, t, home, e, meta, source, edges, dry):
    """Full entry as stored (read back from the note file after a real write)."""
    n = {'home': home, 'title': t, 'definition': e['definition'], 'body': e['body'], 'source': source, 'meta': meta,
         'relations': [(typ, cid, None, conf, 'gt') for typ, cid, conf, _ in edges]}
    if not dry:
        try:
            import notes_v3 as V
            n = V.loads(open(V.path_for(ROOT, nid), encoding='utf-8').read())
        except Exception as ex:
            _log(f'read-back failed ({type(ex).__name__}); showing the planned entry')
    rid, rname = _region(n.get('home', home))
    m = n.get('meta') or {}
    why = m.get('unverified_reason') or m.get('single_source_reason')
    status = m.get('status', '') + (f" ({why})" if why else '')
    srcs = m.get('sources') or ([n['source']] if n.get('source') not in (None, '', 'gt', 'user', 'model') else [])
    out = [f"== {nid}{' (dry run)' if dry else ''} ==", f"id: {nid}",
           f"home: {n.get('home')}" + (f" | region {rid}: {rname}" if rid else ''),
           f"title: {n.get('title')}", f"status: {status}", f"source: {n.get('source')}", f"definition: {n.get('definition') or ''}",
           "body:", (n.get('body') or '').strip(), "sources:" + ('' if srcs else ' none')]
    out += [f"  [{i}] {u}" for i, u in enumerate(srcs, 1)]
    if m.get('sources_read') and m.get('status') != 'single-source':
        out += ["sources read (not cross-checked):"] + [f"  - {u}" for u in m['sources_read']]
    rels = n.get('relations') or []
    if 'claims_kept' in m:
        out.append(f"claims: kept {m['claims_kept']}, dropped {m.get('claims_dropped', 0)}, contradicted {m.get('claims_contradicted', 0)}")
    out.append("edges:" + ('' if rels else ' none'))
    out += [f"  - {r[0]} {r[1]} c={r[3]:.2f}" for r in rels]
    return '\n'.join(out)

def run(topic='', count=1, title='', body='', definition='', entries=None, dry=False, user_text=None):
    """user_text=True: body/entries are the user's own words (stored as given, no web check). Bodies a model fills in are not trusted:
    the facts come from the multi-source check. dry=True plans everything (web check included unless user_text) and writes nothing."""
    topic = F.clean_topic(topic)
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = _NUM.get(str(count).strip().lower(), 1)
    count = max(1, min(MAX_N, count))
    es = _entries(entries)
    if not es and (str(body or '').strip() or str(title or '').strip()):
        es = [{'title': str(title or '').strip(), 'definition': str(definition or '').strip(), 'body': str(body or '').strip()}]
    routed = _ROUTED.pop('body', None)
    if user_text is None:
        user_text = bool(routed and es and es[0]['body'] and es[0]['body'].strip() == routed.strip())
    if not user_text and re.search(r"\b(my|mine|me|i|i'm|i've|we|our|us)\b", topic, re.I):
        return f'Error: "{topic}" is personal; give the text, e.g. "make a note about {topic}: <text>".'
    if not user_text:   # a model-written body is not evidence: keep its title, research the facts
        for e in es: e['body'], e['definition'] = '', ''
    if not topic:
        topic = F.clean_topic((es[0]['title'] if es else '') or title)
    if not topic:
        return 'Error: no topic given.'
    if count == 1 and not es:
        es = [{'title': '', 'definition': '', 'body': ''}]
    if len(es) < count:
        try:
            es += [{'title': t, 'definition': '', 'body': ''} for t in _subtopics(topic, count - len(es), [e['title'] for e in es])]
        except Exception as ex:
            return f'Error: could not list subtopics ({type(ex).__name__}); is the chat server running?'
    es = es[:max(count, 1)]
    reg = dict(_registry())
    done, failed, prev, full = [], [], None, []
    base_topic = _slug(topic)
    dry = dry or os.environ.get('CREATE_NOTES_DRY') == '1'
    stamp = time.strftime('%Y-%m-%d')
    for e in es:
        t = F.clean_topic(e['title']) or (topic[:1].upper() + topic[1:])
        texts, meta, source = None, {'generator': 'dap-create_notes', 'checked': stamp}, 'user'
        if user_text and e['body']:
            meta['status'] = 'user'
        else:
            info = F.check(t, query=t if t.lower() == topic.lower() else f'{topic} {t}')
            urls = [p['url'] for p in info['pages']]
            counts = {'claims_kept': len(info['claims']), 'claims_dropped': info['dropped'], 'claims_contradicted': len(info['contradicted'])}
            if info['status'] == 'verified':
                cl, used = F.cite(info)
                e['definition'], e['body'] = _compose(t, info['claims'])
                source = used[0]
                meta.update(status='verified', sources=used, **counts)
            elif info['status'] == 'single-source':
                i = info['single_page']; u = info['pages'][i]['url']
                e['definition'], e['body'] = _compose(t, info['claims'])
                source = u
                meta.update(status='single-source', sources=[u], single_source_reason=info['reason'], **counts,
                            **({'sources_read': urls} if urls else {}))
            else:
                try:
                    e['definition'], e['body'] = _draft_one(t, topic)
                except Exception as ex:
                    failed.append(f'{t}: no sources ({info["reason"]}) and the model failed ({type(ex).__name__})'); continue
                source = 'model'
                meta.update(status='unverified', unverified_reason=info['reason'], **({'sources_read': urls} if urls else {}))
            texts = info['texts'] or None
        if not e['body']:
            failed.append(f'{t}: no text'); continue
        e['definition'] = e['definition'] or _first_sentence(e['body'])
        home, why = pick_home(topic, [t + ' ' + e['definition']])
        base = _slug(t)
        if len(es) > 1 and not base.startswith(base_topic):
            base = f'{base_topic}-{base}'[:60]
        nid = _uniq(base, reg)
        try:
            edges = E.infer(nid, t, e['definition'], e['body'], source_texts=texts, user_text=meta['status'] == 'user')
        except Exception as ex:
            _log(f'edge inference failed ({type(ex).__name__}: {ex})'); edges = []
        if prev and prev not in {x[1] for x in edges}:
            edges.append(('related', prev, E.calibrate('related', None, 0.7, 0.0)[0], 'previous entry'))
        cmd = [sys.executable, GTCLI, 'new', nid, t, '--home', home, '--body', e['body'], '--definition', e['definition'],
               '--source', source, '--meta', json.dumps(meta, ensure_ascii=False)]
        for typ, cid, conf, _ in edges:
            cmd += ['--link', f'{typ}:{cid}@{conf:.2f}']
        plan = f"{nid} [{meta['status']}, home {home} via {why}, edges " + ', '.join(f'{typ} {cid} c={conf:.2f}' for typ, cid, conf, _ in edges) + ']'
        if dry:
            done.append(plan + f" (dry run; definition: {e['definition'][:120]!r}; sources: {meta.get('sources') or meta.get('sources_read') or '-'})")
            full.append(_fmt(nid, t, home, e, meta, source, edges, True))
            reg[nid] = 1
            continue
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            done.append(plan); reg[nid] = 1; prev = nid
            full.append(_fmt(nid, t, home, e, meta, source, edges, False))
            _log(f'created {nid}; ' + (r.stdout.strip().splitlines() or [''])[-1])
        else:
            failed.append(f'{nid}: ' + (r.stderr or r.stdout).strip()[-160:])
    msg = f'{"Planned" if dry else "Created"} {len(done)} note{"s" if len(done) != 1 else ""} on "{topic}".' + ('\n\n' + '\n\n'.join(full) if full else '')
    if failed:
        msg += '\nFailed: ' + '; '.join(failed)
    return msg

_N = r'(?P<n>\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an|another|some|several|few)'
_ROUTE = (r'^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|pls\s+)?(?:make|add|write|create|save|jot(?:\s+down)?|draft)\s+(?:me\s+)?'
          r'(?:' + _N + r'\s+)?(?:new\s+)?(?:notes?|entr(?:y|ies))\s+(?:about|on|for|regarding|around|covering|of)'
          r'(?:\s+the\s+(?:topic|subject)\s+of|\s+the\s+topic)?\s*[:\-]?\s*(?P<topic>.+?)\s*[.?!]*\s*$')

def _route(m):
    n = (m.group('n') or '1').lower()
    topic, content = F.clean_topic(m.group('topic')), ''
    parts = re.split(r'\s*[:\-]\s+|,\s+(?:saying|that)\s+|\s+saying\s+(?:that\s+)?|\s+that\s+', topic, maxsplit=1)
    if len(parts) == 2 and parts[1].strip():
        topic, content = F.clean_topic(parts[0]), parts[1].strip()
    a = {'topic': topic, 'count': int(n) if n.isdigit() else _NUM.get(n, 1)}
    if content and a['count'] == 1:
        a['body'] = content[0].upper() + content[1:]
        _ROUTED['body'] = a['body']   # the user's own words: stored as given (no web check)
    return a

ROUTES = [(_ROUTE, _route)]

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('topic'); ap.add_argument('-n', type=int, default=1)
    ap.add_argument('--home-only', action='store_true'); ap.add_argument('--dry', action='store_true'); ap.add_argument('--body', default='')
    a = ap.parse_args()
    print(pick_home(a.topic) if a.home_only else run(a.topic, a.n, body=a.body, dry=a.dry, user_text=bool(a.body) or None))
