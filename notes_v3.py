"""notes_v3: grokthought note schema v3 (Super Charge Phase 1) - the single source of truth for one note.
File: ---\n<key>: <json>\n...\n---\n<body>\n\n## Relations\n- <type> [[<id>|<alias>]] c=<conf> src=<src>\n
Frontmatter keys, in order: id, num, home, title, aliases, author, source, created, definition, meta (everything else, kept verbatim).
Values are JSON (valid YAML flow scalars), so parse/write needs no YAML library and round-trips byte for byte.
Relations are forward-only, typed from the closed 16-type vocabulary (Phase 3); symmetric types live on the lower num.
Path is derived, never stored: notes/<c1>/<c1c2>/<id>.md (two levels of ID-prefix sharding)."""
import json, os, re, unicodedata

TYPES = ['is-a', 'part-of', 'has-property', 'located-in', 'member-of', 'precedes', 'causes', 'enables', 'prevents',
         'depends-on', 'exemplifies', 'critiques', 'tension', 'analogy', 'paradox', 'related']
TYPE_NUM = {t: i for i, t in enumerate(TYPES)}
SYMMETRIC = {'tension', 'analogy', 'paradox', 'related'}
KEYS = ['id', 'num', 'home', 'title', 'aliases', 'author', 'source', 'created', 'definition', 'meta']
NUM_WIDTH = 10   # 10-digit padding, u32 nums
REL_RE = re.compile(r'^- (\S+) \[\[([^\]|]+)(?:\|([^\]]*))?\]\] c=([0-9.]+) src=(\S+)$')

def _fold(ch):
    a = unicodedata.normalize('NFKD', ch).encode('ascii', 'ignore').decode().lower()
    return a if a and (a.isalnum()) else '_'

def shard(note_id):
    s = note_id.lstrip('#_-.') or note_id
    c1 = _fold(s[0]) if s else '_'; c2 = _fold(s[1]) if len(s) > 1 else '_'
    return f'{c1}/{c1}{c2}'

def path_for(root, note_id):
    return os.path.join(root, 'notes', shard(note_id), note_id + '.md')

def dumps(n):
    """n: dict with KEYS (missing optional keys omitted), 'body' (str), 'relations' [(type, id, alias|None, conf, src)]."""
    out = ['---']
    for k in KEYS:
        if k in n and n[k] not in (None, [], {}, ''):
            out.append(f'{k}: ' + json.dumps(n[k], ensure_ascii=False, separators=(', ', ': ')))
    out.append('---')
    body = n.get('body', '').strip('\n')
    s = '\n'.join(out) + '\n' + body + '\n'
    if n.get('relations'):
        s += '\n## Relations\n' + ''.join(f'- {t} [[{i}' + (f'|{a}' if a else '') + f']] c={c:g} src={src}\n' for t, i, a, c, src in n['relations'])
    return s

def loads(s):
    m = re.match(r'---\n(.*?)\n---\n(.*)\Z', s, re.S)
    if not m: raise ValueError('no frontmatter')
    n = {}
    for line in m.group(1).split('\n'):
        k, v = line.split(': ', 1); n[k] = json.loads(v)
    rest = m.group(2); rels = []
    i = rest.rfind('\n## Relations\n')
    if i >= 0:
        for line in rest[i + len('\n## Relations\n'):].rstrip('\n').split('\n'):
            r = REL_RE.match(line)
            if not r: raise ValueError('bad relation line: ' + line)
            rels.append((r.group(1), r.group(2), r.group(3), float(r.group(4)), r.group(5)))
        rest = rest[:i]
    n['body'] = rest.rstrip('\n'); n['relations'] = rels
    return n

def iter_notes(root):
    base = os.path.join(root, 'notes')
    for d, _, fs in os.walk(base):
        for f in fs:
            if f.endswith('.md'): yield os.path.join(d, f)
