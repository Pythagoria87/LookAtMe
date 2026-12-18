#!/usr/bin/env python3
"""split_v3: split regions over 150 notes into alphabetical child nodes (append-only taxonomy ids), re-homing their notes.
usage: split_v3.py TAXONOMY ROOT   then rerun regions_v3.py. Deterministic; idempotent once nothing is over 150."""
import json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notes_v3 as V
tax, root = sys.argv[1], sys.argv[2]
reg = json.load(open(os.path.join(root, 'regions.json')))
lines = open(tax, encoding='utf-8').read().rstrip('\n').split('\n')
ids = set(l.split('id: "', 1)[1].split('"', 1)[0] for l in lines if 'id: "' in l)
byhome = {}
for p in V.iter_notes(root):
    x = V.loads(open(p, encoding='utf-8').read()); byhome.setdefault(x['home'], []).append((x['title'].lower(), p, x))
added = []
for r, v in sorted(reg.items()):
    if v['n'] <= 150 or v['homes'] != [r]: continue
    notes = sorted(byhome[r]); k = math.ceil(len(notes) / 120); per = math.ceil(len(notes) / k); i = 0
    for j in range(k):
        part = notes[j * per:(j + 1) * per]
        while f'{r}.{i}' in ids: i += 1
        cid = f'{r}.{i}'; ids.add(cid)
        name = f"{v['name']} ({part[0][2]['title'][:1].upper()}-{part[-1][2]['title'][:1].upper()})"
        lines.append('- {id: "%s", name: %s, parent: "%s"}' % (cid, json.dumps(name, ensure_ascii=False), r)); added.append((cid, len(part), name))
        for _, p, x in part:
            x['home'] = cid; open(p, 'w', encoding='utf-8').write(V.dumps(x))
open(tax, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
for a in added: print(a)
