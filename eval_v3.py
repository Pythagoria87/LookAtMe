#!/usr/bin/env python3
"""eval_v3: Super Charge Phase 10 acceptance (retrieval level, on the phone, the same recall path llm ask uses).
general (30) / cannabis blind (32): hit@3 = an expected substring in a top-3 note id. paraphrase (10): hit@3 on accepted ids.
neither (10): pass = no imported note returned. own-notes: violations = an import ranked above a user note in any list.
usage: eval_v3.py SETS_DIR  (general_blind.json, blind_questions.json, neither.json, paraphrase.json)"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.expanduser('~/llm'), 'rag'))
import recall_store as R
D = sys.argv[1]; res = {}; viol = 0; lat = []; detail = []
def run(q):
    global viol
    t = time.perf_counter(); h, src = R.smart_recall(q, k=3); lat.append((time.perf_counter() - t) * 1000)
    au = [n.get('author') or ('user' if n.get('domain') == 'own' else 'import') for n, _ in h]
    if 'user' in au and any(a != 'user' for a in au[:max(i for i, a in enumerate(au) if a == 'user')]): viol += 1
    return h
for name, f in (('general', 'general_blind.json'), ('cannabis', 'blind_questions.json'), ('paraphrase', 'paraphrase.json')):
    Q = json.load(open(os.path.join(D, f))); ok = 0
    for q, keys in Q:
        ids = [n.get('id') or n.get('alias') for n, _ in run(q)]
        hit = any(k in i for k in keys for i in ids); ok += hit
        if not hit: detail.append(f'{name} MISS: {q} -> {ids}')
    res[name] = f'{ok}/{len(Q)}'
N = json.load(open(os.path.join(D, 'neither.json'))); ok = 0
for q in N:
    h = run(q); imp = [n.get('id') for n, _ in h if (n.get('author') or n.get('domain')) not in ('user', 'own')]
    ok += not imp
    if imp: detail.append(f'neither FAIL: {q} -> {imp}')
res['neither'] = f'{ok}/{len(N)}'; res['own_note_violations'] = viol
lat.sort(); res['recall_ms_median'] = round(lat[len(lat) // 2]); res['recall_ms_max'] = round(lat[-1])
print(json.dumps(res)); print('\n'.join(detail[:40]), file=sys.stderr)
