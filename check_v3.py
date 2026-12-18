#!/usr/bin/env python3
"""check_v3: round-trip test (write(parse(file)) == file bytes) for every note in a v3 store, plus id/num/path checks."""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notes_v3 as V
root = sys.argv[1]; bad = 0; n = 0; nums = set(); ids = set(); per_dir = collections.Counter(); nrel = 0
for p in V.iter_notes(root):
    s = open(p, encoding='utf-8').read(); x = V.loads(s); n += 1; nrel += len(x['relations'])
    if V.dumps(x) != s: bad += 1; print('NOT STABLE', p) if bad < 4 else None
    if V.path_for(root, x['id']) != p: bad += 1; print('BAD PATH', p)
    if x['num'] in nums or x['id'] in ids: bad += 1; print('DUP', p)
    nums.add(x['num']); ids.add(x['id']); per_dir[os.path.dirname(p)] += 1
print(f'notes {n} relations {nrel} bad {bad} dirs {len(per_dir)} max/dir {max(per_dir.values())} avg links/note {nrel/max(n,1):.2f}')
sys.exit(1 if bad else 0)
