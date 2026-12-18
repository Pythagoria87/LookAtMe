#!/usr/bin/env python3
"""gt (v3): the one grokthought CLI on the phone (Super Charge Phase 8). Every write goes through ONE growth recipe:
place in tree -> structural links -> conceptual extraction (cue candidates -> quarantine/candidates.jsonl for the verifier)
-> lint -> quarantine (a failing note is moved to quarantine/, never into the store) -> build (incremental) -> eval (recall finds it).
  gt new <id> <title...> (--hub ID | --home #tax) [--definition D] [--body T|--body-file F] [--link rel:id[@conf]]... [--alias A]... [--author user|synthesis]
         [--source URL] [--meta JSON]
  gt link <a> <rel> <b> [--conf C] | gt unlink <a> <rel> <b> | gt rm <id> [--force]
  gt find <words...> | gt explore <id> [--depth N] | gt deep A + B | gt lint | gt build [--full] | gt regions [words] | gt log <kind> <ids> <note...>
Store: $GT_V3 (default ~/llm/kb/v3). Link types: the closed 16-type vocabulary (notes_v3.TYPES)."""
import argparse, json, os, re, subprocess, sys, time
HOME = os.path.expanduser(os.environ.get('LLM_HOME', '~/llm'))   # bootstrap: where config.env lives
sys.path[:0] = [os.path.join(HOME, 'gt3'), os.path.join(HOME, 'rag')]
import notes_v3 as V
import llmconf   # noqa: E402  (config.env: the one config source)
ROOT = llmconf.need('GT_V3')
LEXDAT = llmconf.need('LEXDAT')
EMB = llmconf.need('LLM_EMB_URL')
AUTHOR = llmconf.need('GT_AUTHOR')

def load(nid):
    p = V.path_for(ROOT, nid)
    if not os.path.exists(p): sys.exit(f'gt: no note {nid}')
    return V.loads(open(p, encoding='utf-8').read())
def save(n): p = V.path_for(ROOT, n['id']); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'w', encoding='utf-8').write(V.dumps(n))
def registry(): return json.load(open(os.path.join(ROOT, 'registry.json')))
def put_registry(r): json.dump(r, open(os.path.join(ROOT, 'registry.json'), 'w'), ensure_ascii=False, sort_keys=True, indent=0)

def norm_rel(a, rel, b, nums):
    if rel not in V.TYPE_NUM: sys.exit(f'gt: unknown link type {rel} (use one of: {", ".join(V.TYPES)})')
    if rel == 'part-of': sys.exit('gt: part-of is derived from the tree; set --home/--hub or use member-of')
    if rel in V.SYMMETRIC and nums[a] > nums[b]: a, b = b, a
    return a, rel, b

def lint_note(n, nums):
    errs = []
    if not re.fullmatch(r'[^\s/]+', n['id']): errs.append('id has spaces or slashes')
    if n.get('author') not in ('user', 'import', 'synthesis'): errs.append('author must be user|import|synthesis')
    for t, b, *_ in n['relations']:
        if t not in V.TYPE_NUM: errs.append(f'type {t}')
        if b not in nums: errs.append(f'dangling link to {b}')
        if t in V.SYMMETRIC and b in nums and nums[n['id']] > nums[b]: errs.append(f'symmetric {t} stored on the higher num')
    try:
        if V.dumps(V.loads(V.dumps(n))) != V.dumps(n): errs.append('not round-trip stable')
    except Exception as e: errs.append(f'unparseable: {e}')
    return errs

def build(full=False):
    sys.path.insert(0, os.path.join(HOME, 'rag')); import embsvc; embsvc.ensure(EMB)   # embedding server per use
    a = [sys.executable, os.path.join(HOME, 'gt3', 'build_v3.py'), ROOT, '--lexdat', LEXDAT, '--emb-url', EMB, '--snapdir', os.path.join(HOME, 'snapshots')]
    return subprocess.run(a + (['--full'] if full else []), capture_output=True, text=True)

def recipe(n, reg, others=()):
    """The one growth recipe for every new note (gt new, saved chat notes, deep-mode syntheses)."""
    nums = reg['nums']
    errs = lint_note(n, nums)
    if errs:
        q = os.path.join(ROOT, 'quarantine'); os.makedirs(q, exist_ok=True)
        open(os.path.join(q, n['id'] + '.md'), 'w', encoding='utf-8').write(V.dumps(n))
        sys.exit('gt: quarantined (' + '; '.join(errs) + ')')
    save(n); put_registry(reg)
    for o in others: save(o)   # inverse-side links (symmetric types on the lower num) only after lint passes
    try:   # conceptual extraction: cue candidates for the box verifier (Phase 4), never straight into the graph
        import extract_v3 as X
        q = os.path.join(ROOT, 'quarantine'); os.makedirs(q, exist_ok=True)
        X.main(ROOT, os.path.join(q, 'candidates-' + n['id'] + '.jsonl'), 12, only=n['id'])
    except Exception as e: print(f'gt: cue extraction skipped ({type(e).__name__}: {e})', file=sys.stderr)
    r = build(); print(r.stdout.strip())
    if r.returncode: sys.exit('gt: build failed: ' + r.stderr[-300:])
    import gt3
    gt3.Store._s = None
    found = [h[0]['id'] for h in gt3.recall(n['title'], k=5)]
    print(f"eval: recall('{n['title']}') {'finds' if n['id'] in found else 'MISSES'} {n['id']}")

def cmd_new(a):
    reg = registry(); nums = reg['nums']
    if a.id in nums: sys.exit(f'gt: {a.id} exists')
    home = a.home or (load(a.hub)['home'] if a.hub else None)
    if not home: sys.exit('gt: --hub or --home required (place in tree)')
    body = open(a.body_file).read() if a.body_file else (a.body or '')
    nums[a.id] = reg['next_num']; reg['next_num'] += 1
    rels = []; others = {}
    if a.hub: rels.append(('member-of', a.hub, None, 1.0, 'gt'))   # structural link
    for l in a.link or []:
        rel, b = l.split(':', 1)
        m = re.match(r'^(.*)@((?:0|1)(?:\.\d+)?)$', b); c = 1.0   # rel:id@conf (calibrated confidence, 2026-12-16)
        if m: b, c = m.group(1), float(m.group(2))
        if b not in nums: sys.exit(f'gt: no note {b}')
        x, t, y = norm_rel(a.id, rel, b, nums)
        if x == a.id: rels.append((t, y, None, c, 'gt'))
        else: n2 = others.get(x) or load(x); n2['relations'] = sorted(set(n2['relations']) | {(t, y, None, c, 'gt')}); others[x] = n2
    n = {'id': a.id, 'num': nums[a.id], 'home': home, 'title': ' '.join(a.title), 'aliases': a.alias or [], 'author': a.author or AUTHOR,
         'source': a.source or 'gt', 'meta': json.loads(a.meta) if a.meta else None, 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'definition': a.definition, 'body': body, 'relations': sorted(set(rels))}
    recipe(n, reg, others.values())

def cmd_link(a, add=True):
    nums = registry()['nums']
    for x in (a.a, a.b):
        if x not in nums: sys.exit(f'gt: no note {x}')
    x, t, y = norm_rel(a.a, a.rel, a.b, nums); n = load(x)
    keep = [r for r in n['relations'] if not (r[0] == t and r[1] == y)]
    if add: keep.append((t, y, None, a.conf, 'gt'))
    n['relations'] = sorted(keep); save(n); print(build().stdout.strip())

def cmd_rm(a):
    reg = registry(); n = load(a.id)
    if n.get('author') == 'import': sys.exit('gt: imports are never removed')
    refs = []
    for p in V.iter_notes(ROOT):
        x = V.loads(open(p, encoding='utf-8').read())
        if any(r[1] == a.id for r in x['relations']): refs.append(x)
    if refs and not a.force: sys.exit(f'gt: {len(refs)} notes link to {a.id} (use --force)')
    for x in refs: x['relations'] = [r for r in x['relations'] if r[1] != a.id]; save(x)
    os.unlink(V.path_for(ROOT, a.id)); reg['nums'].pop(a.id)   # nums are never reused (next_num only grows)
    put_registry(reg); print(build().stdout.strip())

def cmd_lint(a):
    nums = registry()['nums']; bad = 0; n = 0
    for p in V.iter_notes(ROOT):
        x = V.loads(open(p, encoding='utf-8').read()); n += 1
        e = lint_note(x, nums) + ([] if p == V.path_for(ROOT, x['id']) else ['path'])
        if e: bad += 1; print(x['id'], '; '.join(e)) if bad <= 10 else None
    print(f'lint: {n} notes, {bad} with problems'); sys.exit(1 if bad else 0)

def main():
    ap = argparse.ArgumentParser(prog='gt'); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('new'); p.add_argument('id'); p.add_argument('title', nargs='+'); p.add_argument('--hub'); p.add_argument('--home')
    p.add_argument('--definition'); p.add_argument('--body'); p.add_argument('--body-file'); p.add_argument('--link', action='append', help='rel:id[@conf] (conf 0-1, default 1.0)')
    p.add_argument('--alias', action='append'); p.add_argument('--author', choices=['user', 'synthesis'])
    p.add_argument('--source', help='source URL (default gt)'); p.add_argument('--meta', help='JSON object for meta (status, sources, ...)')
    for c in ('link', 'unlink'):
        p = sp.add_parser(c); p.add_argument('a'); p.add_argument('rel'); p.add_argument('b'); p.add_argument('--conf', type=float, default=1.0)
    p = sp.add_parser('rm'); p.add_argument('id'); p.add_argument('--force', action='store_true')
    p = sp.add_parser('find'); p.add_argument('words', nargs='+'); p.add_argument('-n', type=int, default=5)
    p = sp.add_parser('explore'); p.add_argument('id'); p.add_argument('--depth', type=int, default=1)
    p = sp.add_parser('deep'); p.add_argument('words', nargs='+')
    sp.add_parser('lint'); p = sp.add_parser('build'); p.add_argument('--full', action='store_true')
    p = sp.add_parser('regions'); p.add_argument('words', nargs='*')
    p = sp.add_parser('log'); p.add_argument('kind', choices=['created', 'refined', 'merged', 'removed']); p.add_argument('ids'); p.add_argument('note', nargs='+')
    a = ap.parse_args()
    if a.cmd == 'new': cmd_new(a)
    elif a.cmd in ('link', 'unlink'): cmd_link(a, a.cmd == 'link')
    elif a.cmd == 'rm': cmd_rm(a)
    elif a.cmd == 'lint': cmd_lint(a)
    elif a.cmd == 'build': r = build(a.full); print(r.stdout.strip(), r.stderr[-300:] if r.returncode else '')
    elif a.cmd == 'find':
        import gt3
        for n, rel in gt3.recall(' '.join(a.words), k=a.n): print(f"{n['id']}  {n['title']}  [{n['taxonomy']}, {n['author']}]  {'; '.join(rel)[:120]}")
    elif a.cmd == 'explore':
        import gt3
        S = gt3.Store.get(); front = [S.reg[a.id]]; seen = set(front)
        for d in range(a.depth):
            nxt = []
            for u in front:
                for v, t, c in S.edges(u) + [(v, t + '<', c) for v, t, c in S.edges(u, True)]:
                    print(f"{'  ' * d}{S.ids[u]} -{t}-> {S.ids[v]} (c={c:.2f}, region {S.shard_of.get(v)})")
                    if v not in seen: seen.add(v); nxt.append(v)
            front = nxt
    elif a.cmd == 'deep':
        import gt3
        print(gt3.deep([s.strip() for s in ' '.join(a.words).split('+') if s.strip()]))
    elif a.cmd == 'regions':
        r = json.load(open(os.path.join(ROOT, 'regions.json'))); w = ' '.join(a.words).lower()
        for k, v in sorted(r.items()):
            if w in v['name'].lower(): print(f"{k}  {v['n']:4d}  {v['name']}")
    elif a.cmd == 'log':
        with open(os.path.join(ROOT, 'CHANGELOG.md'), 'a', encoding='utf-8') as f:
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {a.kind} {a.ids}: {' '.join(a.note)} ({AUTHOR})\n")
        print('logged')

if __name__ == '__main__': main()
