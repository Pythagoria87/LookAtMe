#!/usr/bin/env python3
"""extract_v3: Phase 4 step 1 - cue-phrase candidates for conceptual links, box-side, no chat tokens.
A candidate = a sentence in note A's body/definition with a cue phrase between two strict names (multi-word, or a
capitalized single word), or with note A as subject (named, or a pronoun opener) and note B named after the cue. Pairs already linked are skipped.
Output JSONL: {a, b, hint, cue, s}  (a/b ids, hint = cue's type guess, s = sentence). usage: extract_v3.py ROOT OUT [--per-note N]"""
import json, os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notes_v3 as V
CUES = [(r'\b(?:leads? to|led to|results? in|resulted in|causes?|caused|gives? rise to|produces?|triggers?)\b', 'causes'),
        (r'\b(?:because of|due to|caused by|as a result of|owing to)\b', 'causes<'),
        (r'\b(?:however|unlike|in contrast|whereas|as opposed to|rather than|opposed|opposition to)\b', 'tension'),
        (r'\b(?:similar to|analogous to|akin to|resembles?|resembling|likened to|comparable to)\b', 'analogy'),
        (r'\b(?:despite|although|paradox(?:ically)?|nevertheless|even though)\b', 'paradox'),
        (r'\b(?:requires?|required|depends? on|dependent on|relies on|needs)\b', 'depends-on'),
        (r'\b(?:enables?|enabled|allows?|allowed|makes? possible|facilitates?)\b', 'enables'),
        (r'\b(?:prevents?|prevented|inhibits?|blocks?|suppresses?|prohibits?|banned|bans?)\b', 'prevents'),
        (r'\b(?:criticized|criticised|critiques?|critic of|argued against|rejects?)\b', 'critiques'),
        (r'\b(?:preceded|precedes|predecessor|followed by|succeeded by|evolved into|before the|led up to)\b', 'precedes'),
        (r'\b(?:is a (?:type|kind|form|class) of|are a (?:type|kind|form) of)\b', 'is-a'),
        (r'\b(?:located in|situated in|based in|native to)\b', 'located-in'),
        (r'\b(?:member of|belongs to|one of the)\b', 'member-of'),
        (r'\b(?:characterized by|has the property|known for)\b', 'has-property')]
CRE = [(re.compile(p, re.I), h) for p, h in CUES]
STOP = set('the a an of and or in on to for with by from as at is are was were be this that it its new one two time world life war art law'.split())
WORD = re.compile(r"[\w'-]+")
def main(root, out, per_note=12, only=None):
    notes = {}; names = collections.defaultdict(set)
    for p in V.iter_notes(root):
        x = V.loads(open(p, encoding='utf-8').read()); notes[x['id']] = x
        for nm in [x['title'], x['id'].replace('-', ' ')] + list(x.get('aliases') or []):
            nm = re.sub(r'\s*\(.*?\)\s*', ' ', str(nm)).strip().lower()
            if len(nm) >= 4 and nm not in STOP and not nm.isdigit(): names[tuple(WORD.findall(nm))].add(x['id'])
    names = {k: v for k, v in names.items() if len(v) == 1 and k}   # ambiguous names dropped
    maxn = max(len(k) for k in names)
    linked = set()
    for x in notes.values():
        for t, b, *_ in x['relations']: linked.add((x['id'], b)); linked.add((b, x['id']))
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for a, x in sorted(notes.items()):
            if only and a != only: continue
            text = (x.get('definition') or '') + '\n' + x['body']; seen = set(); k = 0
            for s in re.split(r'(?<=[.!?])\s+|\n+', text):
                if k >= per_note: break
                if len(s) < 30 or len(s) > 400: continue
                cue = next(((m.group(0), h) for r, h in CRE for m in [r.search(s)] if m), None)
                if not cue: continue
                raw = WORD.findall(s); w = [t.lower() for t in raw]; found = []; i = 0; cpos = len(WORD.findall(s[:s.lower().find(cue[0].lower())]))
                while i < len(w):
                    for L in range(min(maxn, len(w) - i), 0, -1):
                        ids = names.get(tuple(w[i:i + L]))
                        # strict names: multi-word, or a single capitalized word (proper noun); common lowercase words are not names
                        if ids and (L > 1 or raw[i][:1].isupper() and i > 0):
                            found.append((next(iter(ids)), i, i + L)); i += L; break
                    else: i += 1
                selfname = any(b == a for b, _, _ in found) or re.match(r"(?:it|its|they|he|she|this|these|the [a-z]+)\b", s, re.I)
                found = [f for f in found if f[0] != a]
                # explicit pairs need the cue between the two names; implicit (note itself as subject) only when the sentence names it or starts with a pronoun
                pairs = [(found[i][0], found[j][0]) for i in range(len(found)) for j in range(i + 1, len(found)) if found[i][2] <= cpos <= found[j][1]]
                if selfname: pairs += [(a, b) for b, st, _ in found if st >= cpos]
                pairs = [p_ for p_ in dict.fromkeys(pairs) if p_[0] != p_[1]]
                for p_ in pairs:
                    if p_ in linked or p_ in seen or (p_[1], p_[0]) in seen: continue
                    seen.add(p_); k += 1; n += 1
                    f.write(json.dumps({'a': p_[0], 'b': p_[1], 'hint': cue[1], 'cue': cue[0], 's': s.strip()}, ensure_ascii=False) + '\n')
                    if k >= per_note: break
    print(json.dumps({'notes': len(notes), 'names': len(names), 'candidates': n}))
if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[4]) if len(sys.argv) > 4 else 12)
