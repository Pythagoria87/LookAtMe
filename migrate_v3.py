#!/usr/bin/env python3
"""migrate_v3: kb/snippets (v2, YAML frontmatter, two-way typed links) -> v3 store (schema in notes_v3.py).
usage: migrate_v3.py SRC_SNIPPETS DST_ROOT   (idempotent: same input -> same bytes; nums kept from DST_ROOT/registry.json)
v2 -> v3 link types (inverse v2 links are flipped onto their source note; duplicates merged at max confidence):
  see-also/same-as -> related*  part-of -> member-of  has-part -> member-of (flipped)  example-of -> exemplifies
  has-example -> exemplifies (flipped)  refines -> is-a  refined-by -> is-a (flipped)  contrasts-with -> tension*
  causes -> causes  caused-by -> causes (flipped)  supersedes A B -> B precedes A  superseded-by -> precedes
  enables, depends-on unchanged.   * symmetric: stored once on the lower num."""
import json, os, re, sys, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notes_v3 as V

MAP = {'see-also': ('related', 0), 'same-as': ('related', 0), 'part-of': ('member-of', 0), 'has-part': ('member-of', 1),
       'example-of': ('exemplifies', 0), 'has-example': ('exemplifies', 1), 'refines': ('is-a', 0), 'refined-by': ('is-a', 1),
       'contrasts-with': ('tension', 0), 'causes': ('causes', 0), 'caused-by': ('causes', 1), 'supersedes': ('precedes', 1),
       'superseded-by': ('precedes', 0), 'enables': ('enables', 0), 'depends-on': ('depends-on', 0)}

def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    notes = {}
    for f in sorted(os.listdir(src)):
        if not f.endswith('.md'): continue
        s = open(os.path.join(src, f), encoding='utf-8').read()
        m = re.match(r'---\n(.*?)\n---\n?(.*)\Z', s, re.S)
        notes[yaml.safe_load(m.group(1))['token']] = (yaml.safe_load(m.group(1)), m.group(2))
    regp = os.path.join(dst, 'registry.json')
    reg = json.load(open(regp)) if os.path.exists(regp) else {'next_num': 1, 'nums': {}}
    for t in sorted(notes):
        if t not in reg['nums']:
            reg['nums'][t] = reg['next_num']; reg['next_num'] += 1
    num = reg['nums']
    edges = {}; dangling = 0; unknown = {}
    for t, (d, _) in notes.items():
        for r in d.get('relations') or []:
            tgt = r.get('token')
            if tgt not in notes: dangling += 1; continue
            if tgt == t: continue
            if r['rel'] not in MAP: unknown[r['rel']] = unknown.get(r['rel'], 0) + 1; continue
            typ, flip = MAP[r['rel']]
            a, b = (tgt, t) if flip else (t, tgt)
            if typ in V.SYMMETRIC and num[a] > num[b]: a, b = b, a
            c = float(r.get('confidence', 1.0)); src_ = (r.get('via') or r.get('source') or 'gt').replace(' ', '_')
            k = (a, typ, b); old = edges.get(k)
            if old is None or c > old[0]: edges[k] = (c, src_)
    out = {t: [] for t in notes}
    for (a, typ, b), (c, s_) in edges.items():
        out[a].append((V.TYPE_NUM[typ], num[b], typ, b, c, s_))
    written = 0
    for t, (d, body) in notes.items():
        title = d.get('term') or t
        meta = {k: v for k, v in d.items() if k not in ('token', 'taxonomy', 'term', 'aliases', 'author', 'source', 'created', 'definition', 'relations')}
        rels = []
        for _, _, typ, b, c, s_ in sorted(out[t]):
            bt = notes[b][0].get('term') or b
            rels.append((typ, b, None, round(c, 3), s_))
        n = {'id': t, 'num': num[t], 'home': d['taxonomy'], 'title': title, 'aliases': d.get('aliases') or [],
             'author': 'user' if d.get('author') == 'user' else 'import', 'source': d.get('source'),
             'created': str(d.get('created')) if d.get('created') is not None else None,
             'definition': d.get('definition'), 'meta': json.loads(json.dumps(meta, default=str)), 'body': body, 'relations': rels}
        s = V.dumps(n); p = V.path_for(dst, t)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p) or open(p, encoding='utf-8').read() != s:
            open(p, 'w', encoding='utf-8').write(s); written += 1
    json.dump(reg, open(regp, 'w'), ensure_ascii=False, sort_keys=True, indent=0)
    print(json.dumps({'notes': len(notes), 'written': written, 'links': len(edges), 'dangling_dropped': dangling, 'unknown_types': unknown,
                      'next_num': reg['next_num']}))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
