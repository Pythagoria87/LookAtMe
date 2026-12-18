#!/usr/bin/env python3
"""regions_v3: derive regions from taxonomy.yaml + note homes (Super Charge Phase 2). taxonomy.yaml is the only tree;
part-of is derived from it. Region = a taxonomy node holding 20-150 notes: a home with < MIN notes rolls up into its
parent's pool (repeatedly), a pool > MAX is reported for splitting. Output: DST/regions.json {region: {name, n, homes}}
and stdout summary. Deterministic; never stored in notes (a note's region = region of its home)."""
import json, os, sys, collections, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notes_v3 as V
MIN, MAX = 20, 150
def main(tax, root):
    T = {x['id']: x for x in yaml.safe_load(open(tax))}
    cnt = collections.Counter()
    for p in V.iter_notes(root):
        x = V.loads(open(p, encoding='utf-8').read()); cnt[x['home']] += 1
    missing = [h for h in cnt if h not in T]
    pool = {h: {h} for h in cnt}; size = dict(cnt)
    # roll small pools up to the parent, deepest first
    for h in sorted(list(pool), key=lambda k: -k.count('.')):
        pass
    changed = True
    while changed:
        changed = False
        for h in sorted(list(pool), key=lambda k: (-k.count('.'), k)):
            if h in pool and size[h] < MIN and T.get(h, {}).get('parent'):
                par = T[h]['parent']; pool.setdefault(par, set()); size[par] = size.get(par, 0) + size[h]
                pool[par] |= pool.pop(h); size.pop(h); changed = True
    reg = {r: {'name': T.get(r, {}).get('name', r), 'n': size[r], 'homes': sorted(pool[r])} for r in sorted(pool)}
    json.dump(reg, open(os.path.join(root, 'regions.json'), 'w'), ensure_ascii=False, indent=0, sort_keys=True)
    sz = [v['n'] for v in reg.values()]
    big = sorted(((v['n'], r, v['name']) for r, v in reg.items() if v['n'] > MAX), reverse=True)
    print(json.dumps({'regions': len(reg), 'lt20': sum(s < MIN for s in sz), 'in_range': sum(MIN <= s <= MAX for s in sz), 'gt150': len(big),
                      'notes_in_gt150': sum(b[0] for b in big), 'homes_missing_from_taxonomy': missing[:5]}))
    for b in big[:15]: print(' ', b)
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
