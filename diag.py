import json, os, sys
sys.path.insert(0, os.path.expanduser('~/llm/rag')); import gt3
S = gt3.Store.get(); D = sys.argv[1]
def top(q):
    v = gt3.vector_hits(S, q, n=5); return sorted(v.items(), key=lambda kv: -kv[1])[:3]
for name, f in (('G', 'general_blind.json'), ('C', 'blind_questions.json'), ('P', 'paraphrase.json'), ('N', 'neither.json')):
    Q = json.load(open(os.path.join(D, f))); sims = []; vhit = 0
    for item in Q:
        q, keys = (item, []) if isinstance(item, str) else item
        t = top(q); sims.append(round(t[0][1], 3)); vhit += any(k in i for k in keys for i, _ in t)
    sims.sort(); print(name, 'vec-only hit@3', vhit, '/', len(Q), 'top1 sim min/p10/med', sims[0], sims[len(sims) // 10], sims[len(sims) // 2], 'max', sims[-1])
