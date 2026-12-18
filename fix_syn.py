import os, sys, json
sys.path.insert(0, os.path.expanduser('~/llm/gt3')); import notes_v3 as V
R = os.path.expanduser('~/llm/kb/v3'); nums = json.load(open(R + '/registry.json'))['nums']; moved = kept = 0
for p in list(V.iter_notes(R)):
    s = open(p, encoding='utf-8').read()
    if 'src=synthesis' not in s: continue
    x = V.loads(s); keep = []
    for r in x['relations']:
        t, b = r[0], r[1]
        if t in V.SYMMETRIC and b in nums and nums[x['id']] > nums[b]:
            q = V.path_for(R, b); y = V.loads(open(q, encoding='utf-8').read())
            if not any(e[0] == t and e[1] == x['id'] for e in y['relations']):
                y['relations'] = sorted(y['relations'] + [(t, x['id'], None, r[3], r[4])]); open(q, 'w', encoding='utf-8').write(V.dumps(y))
            moved += 1
        else:
            keep.append(r); kept += 1
    if len(keep) != len(x['relations']):
        x['relations'] = keep; open(p, 'w', encoding='utf-8').write(V.dumps(x))
print('moved', moved, 'kept', kept)
