#!/usr/bin/env python3
"""verify_v3: Phase 4 step 2 - local verifier on the box (llama-server, small model) checks each cue candidate's hinted type as a
yes/no question (both directions for directed types); confidence = P(yes) from the model's token probabilities. >= FLOOR -> accepted.jsonl (into the graph at build),
below -> quarantine.jsonl. Resumable: skips candidates already in either file. usage: verify_v3.py CAND OUTDIR [--url U] [--jobs N] [--limit N]"""
import json, os, re, sys, argparse, urllib.request, concurrent.futures as cf
TYPES = ['is-a', 'has-property', 'located-in', 'member-of', 'precedes', 'causes', 'enables', 'prevents', 'depends-on',
         'exemplifies', 'critiques', 'tension', 'analogy', 'paradox']
FLOOR = 0.7
SYS = ("You label the relation between two concepts, A and B, using only the given sentence as evidence.\n"
       "Types: is-a (A is a kind of B), has-property (A has property B), located-in, member-of, precedes (A comes before B), "
       "causes (A causes B), enables (A makes B possible), prevents (A blocks B), depends-on (A needs B), exemplifies (A is an example of B), "
       "critiques (A criticizes B), tension (A and B conflict or contrast), analogy (A is like B), paradox (A and B coexist despite contradicting).\n"
       "If the sentence does not state a real relation between A and B, answer none.\n"
       "Answer exactly one line: <type> <A->B or B->A> <confidence 0.0-1.0>   e.g.  causes A->B 0.8   or   none")
PHRASE = {'is-a': 'is a kind of', 'has-property': 'has the property or feature', 'located-in': 'is located in', 'member-of': 'is a member or part of',
          'precedes': 'came before (and led to)', 'causes': 'causes', 'enables': 'makes possible', 'prevents': 'prevents or blocks',
          'depends-on': 'depends on or requires', 'exemplifies': 'is an example of', 'critiques': 'criticizes', 'tension': 'conflicts or contrasts with',
          'analogy': 'is similar or analogous to', 'paradox': 'paradoxically coexists with'}
def _yes(url, s, a, rel, b):
    q = (f"Sentence: {s}\n\nQuestion: Does this sentence directly state that \"{a}\" {rel} \"{b}\"? "
         "Both must be the actual subjects of the statement, not just mentioned. Answer yes or no.")
    prompt = f"<|im_start|>user\n{q} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    body = json.dumps({'prompt': prompt, 'n_predict': 1, 'temperature': 0, 'cache_prompt': False, 'n_probs': 10}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + '/completion', body, {'Content-Type': 'application/json'}), timeout=120))
    probs = (r.get('completion_probabilities') or [{}])[0]
    cands = probs.get('top_logprobs') or probs.get('probs') or []
    import math
    py = sum(math.exp(x['logprob']) if 'logprob' in x else x.get('prob', 0) for x in cands if (x.get('token') or x.get('tok_str') or '').strip().lower() == 'yes')
    return py
def ask(url, c):
    t = c['hint']; rev = t.endswith('<'); t = t.rstrip('<')
    a, b = (c['b'], c['a']) if rev else (c['a'], c['b'])
    A, B = a.replace('-', ' '), b.replace('-', ' ')
    p = _yes(url, c['s'], A, PHRASE[t], B)
    if p < FLOOR and t not in ('tension', 'analogy', 'paradox'):
        p2 = _yes(url, c['s'], B, PHRASE[t], A)
        if p2 > p: a, b, p = b, a, p2
    return dict(c, a=a, b=b, type=t if p >= 0.5 else 'none', conf=round(p, 3), raw='')
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cand'); ap.add_argument('outdir')
    ap.add_argument('--url', default='http://127.0.0.1:8099'); ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    acc, qua = os.path.join(a.outdir, 'accepted.jsonl'), os.path.join(a.outdir, 'quarantine.jsonl')
    done = set()
    for fn in (acc, qua):
        if os.path.exists(fn):
            for l in open(fn, encoding='utf-8'):
                d = json.loads(l); done.add(d['key'])
    todo = []
    for l in open(a.cand, encoding='utf-8'):
        c = json.loads(l); c['key'] = f"{c['a']}|{c['b']}|{c['s'][:60]}"
        if c['key'] not in done: todo.append(c)
    if a.limit: todo = todo[:a.limit]
    fa, fq = open(acc, 'a', encoding='utf-8'), open(qua, 'a', encoding='utf-8'); n = na = 0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda c: ask(a.url, c), todo):
            n += 1; ok = r['type'] != 'none' and r['conf'] >= FLOOR; na += ok
            (fa if ok else fq).write(json.dumps(r, ensure_ascii=False) + '\n')
            if n % 200 == 0: fa.flush(); fq.flush(); print(f'{n}/{len(todo)} accepted {na}', flush=True)
    print(json.dumps({'done': n, 'accepted': na}))
if __name__ == '__main__': main()
