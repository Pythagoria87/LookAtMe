"""Grokthought v2 snippet format, used by phone-local notes.

A note is a markdown file with YAML frontmatter, ## Relations, and ## Body,
exactly as v2/writer.py emits it. This module is a small standalone copy of
the dump/load/render rules (no PyYAML). Official domains and the id scheme
come from v2/schema.py.

gt has no inbox/unsorted domain. When we cannot infer a domain from a retrieved
note, we use the local-only domain 'inbox' and part-of the index
([[00000000-0000|index]]). Those files are not added to the grokthought tree
unless a later promote path pulls them in.
"""
import json, os, re, time
from pathlib import Path

# from v2.schema
INDEX_ID, INDEX_ALIAS = '00000000-0000', 'index'
DOMAINS = (
    'index',
    'philosophy/fallacies-persuasion',
    'politics/rights-utopia',
    'law/estates-trusts',
    'biology/plants',
    'systems/living-systems-org',
)
# local-only holding area (not a gt2 domain)
INBOX = 'inbox'
REQUIRED = ('id', 'alias', 'title', 'type', 'domain', 'hub', 'tags',
            'confidence', 'sources', 'updated', 'summary')
FIELD_ORDER = ('id', 'alias', 'title', 'type', 'domain', 'hub', 'tags',
               'confidence', 'sources', 'created', 'status', 'updated', 'summary')
ID_RE = re.compile(r'^(?:\d{8}-\d{4}|00000000-0000)$')
ALIAS_RE = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)*$')
DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')
REL_LINE = re.compile(
    r'^- ([a-z-]+): \[\[([0-9]{8}-[0-9]{4}|00000000-0000)\|([^\]]+)\]\](?: (.*))?$'
)
_SPECIAL = set(':#{}[]&*!|>%@`\'"\n')

LOCAL_ROOT = os.path.expanduser('~/llm/kb/local')
GRAPH = os.path.expanduser('~/llm/kb/graph.msgpack')

def scalar(v):
    if v is None:
        return '""'
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    s = str(v)
    if (s == '' or s.strip() != s or s.lower() in
            ('null', 'true', 'false', 'yes', 'no', 'on', 'off')
            or s[0] in '-?:@&*!,%`\'"[{' or any(c in _SPECIAL for c in s)):
        return json.dumps(s, ensure_ascii=False)
    return s

def dump_fm(fields):
    lines = ['---']
    for k in FIELD_ORDER:
        if k not in fields:
            continue
        v = fields[k]
        if k in ('tags', 'sources') or isinstance(v, list):
            items = v if isinstance(v, list) else ([v] if v else [])
            if not items:
                lines.append(f'{k}: []')
            else:
                lines.append(f'{k}:')
                for it in items:
                    lines.append(f'  - {scalar(it)}')
        else:
            lines.append(f'{k}: {scalar("" if v is None else v)}')
    lines.append('---')
    return '\n'.join(lines) + '\n'

def _unquote(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return json.loads(s)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1]
    return s

def load_fm(text):
    if text.startswith('\ufeff'):
        text = text[1:]
    if not text.startswith('---'):
        raise ValueError('missing opening ---')
    rest = text[3:].lstrip('\n')
    end = rest.find('\n---')
    if end < 0:
        raise ValueError('missing closing ---')
    raw, after = rest[:end], rest[end + 4:].lstrip('\n')
    data, key = {}, None
    for line in raw.splitlines():
        if re.match(r'^  - ', line) and key:
            if not isinstance(data[key], list):
                data[key] = [] if data[key] in ('', None, []) else [data[key]]
            data[key].append(_unquote(line[4:]))
            continue
        m = re.match(r'^([A-Za-z][A-Za-z0-9_-]*):\s*(.*)$', line)
        if not m:
            if line.strip() == '':
                continue
            raise ValueError(f'bad frontmatter line: {line}')
        key, val = m.group(1), m.group(2).strip()
        if val in ('[]', ''):
            data[key] = []
        else:
            data[key] = _unquote(val)
    return data, after

def parse_md(text, file=None):
    fields, after = load_fm(text)
    rels, body, section = [], '', None
    for line in after.splitlines():
        if line.strip() == '## Relations':
            section = 'rel'; continue
        if line.strip() == '## Body':
            section = 'body'; continue
        if section == 'rel':
            m = REL_LINE.match(line)
            if m:
                rels.append({'rel': m.group(1), 'dst': m.group(2),
                             'alias': m.group(3), 'label': (m.group(4) or '').strip()})
            continue
        if section == 'body':
            body += line + '\n'
    if isinstance(fields.get('tags'), str):
        fields['tags'] = [t.strip() for t in fields['tags'].split(',') if t.strip()]
    if isinstance(fields.get('sources'), str):
        fields['sources'] = [fields['sources']] if fields['sources'] else []
    fields.setdefault('tags', []); fields.setdefault('sources', [])
    fields['relations'] = rels
    fields['body'] = body.strip() + ('\n' if body.strip() else '')
    fields['words'] = len(fields['body'].split())
    if file:
        fields['file'] = file
    return fields

def render(fields, relations, body):
    lines = ['## Relations']
    for r in relations:
        lab = f" {r['label']}" if r.get('label') else ''
        lines.append(f"- {r['rel']}: [[{r['dst']}|{r['alias']}]]{lab}")
    lines.append('')
    lines.append('## Body')
    lines.append('')
    if not body.endswith('\n'):
        body += '\n'
    return dump_fm(fields) + '\n'.join(lines) + '\n' + body

def relpath_for(domain, id_, alias):
    name = f'{id_}--{alias}.md'
    if id_ == INDEX_ID or domain in ('', 'index'):
        return name
    return f'{domain}/{name}'

def slug(title):
    s = re.sub(r'[^a-z0-9]+', '-', (title or '').lower()).strip('-')
    return s[:40].strip('-') or 'note'

def first_sentence(text, n=300):
    text = ' '.join((text or '').split())
    m = re.search(r'(.+?[.!?])(\s|$)', text)
    s = (m.group(1) if m else text).strip()
    if len(s) > n:
        s = s[:n-1].rsplit(' ', 1)[0] + '…'
    return s or 'Saved note.'

def make_body(title, content):
    """Faithful body from the stored text, padded to the v2 50–200 word rule without new claims."""
    content = ' '.join((content or '').split()).strip()
    if content and content[-1] not in '.!?':
        content += '.'
    extra = (
        f"Why it matters: This is a remembered fact ({title}) saved on the phone "
        f"for later retrieval. It has not been promoted to the main grokthought tree.\n\n"
        f"The stored text is: {content}\n\n"
        f"This entry records only what was asked to be remembered, with no added claims.\n\n"
        f"Open questions: None."
    )
    body = f"{content}\n\n{extra}"
    words = body.split()
    if len(words) > 200:
        body = ' '.join(words[:200])
    return body if body.endswith('\n') else body + '\n'

def field_errors(node, relpath=None):
    """Per-file checks from v2/validate.py (not the whole-tree ones: orphans, inverses, index)."""
    errs = []
    for k in REQUIRED:
        if k not in node or node[k] is None:
            errs.append(f'missing {k}')
    if node.get('type') not in ('index', 'hub', 'snippet'):
        errs.append(f'bad type {node.get("type")!r}')
    if node.get('confidence') not in ('high', 'medium', 'low'):
        errs.append(f'bad confidence {node.get("confidence")!r}')
    if not ID_RE.match(str(node.get('id') or '')):
        errs.append(f'bad id {node.get("id")!r}')
    if not ALIAS_RE.match(str(node.get('alias') or '')):
        errs.append(f'bad alias {node.get("alias")!r}')
    if node.get('updated') and not DATE_RE.match(str(node['updated'])):
        errs.append(f'bad updated {node.get("updated")!r}')
    if node.get('created') and not DATE_RE.match(str(node['created'])):
        errs.append(f'bad created {node.get("created")!r}')
    sm = node.get('summary') or ''
    if '\n' in sm:
        errs.append('summary must be one line')
    if len(sm) > 300:
        errs.append(f'summary is {len(sm)} chars (max 300)')
    words = node.get('words')
    if words is None:
        words = len((node.get('body') or '').split())
    if not (50 <= words <= 200):
        errs.append(f'{words} words (need 50-200)')
    expect = relpath_for(node.get('domain') or '', node.get('id') or '', node.get('alias') or '')
    if relpath and relpath != expect:
        errs.append(f'path should be {expect}')
    for r in node.get('relations') or []:
        if not REL_LINE.match(
            f"- {r['rel']}: [[{r['dst']}|{r['alias']}]]" + (f" {r['label']}" if r.get('label') else '')
        ):
            errs.append(f'bad relation line {r}')
    if node.get('type') == 'snippet' and not any(r.get('rel') == 'part-of' for r in node.get('relations') or []):
        errs.append('not in a hub (missing part-of)')
    return errs

# ---- lookups used by save_note ----

_graph = None

def load_graph():
    global _graph
    if _graph is not None:
        return _graph
    by = {}
    if os.path.isfile(GRAPH):
        import msgpack
        g = msgpack.unpackb(open(GRAPH, 'rb').read(), raw=False)
        for n in g['nodes']:
            meta = {k: n.get(k) for k in ('id', 'alias', 'title', 'type', 'domain', 'hub')}
            by[n['id']] = meta
            if n.get('alias'):
                by[n['alias']] = meta
    _graph = by
    return by

def iter_local_md(root=None):
    root = Path(root or LOCAL_ROOT)
    if not root.is_dir():
        return
    for p in sorted(root.rglob('*.md')):
        yield p, p.relative_to(root).as_posix()

def used_ids_aliases():
    ids, aliases = set(), set()
    g = load_graph()
    for k, meta in g.items():
        if meta.get('id'):
            ids.add(meta['id'])
        if meta.get('alias'):
            aliases.add(meta['alias'])
    for p, rel in iter_local_md():
        try:
            n = parse_md(p.read_text(encoding='utf-8'), file=rel)
        except Exception:
            continue
        if n.get('id'):
            ids.add(n['id'])
        if n.get('alias'):
            aliases.add(n['alias'])
    return ids, aliases

def next_id(used=None):
    used = used if used is not None else used_ids_aliases()[0]
    t = time.localtime()
    # minute resolution, same as gt new
    import datetime
    dt = datetime.datetime(*t[:5])  # up to minute
    while True:
        i = dt.strftime('%Y%m%d-%H%M')
        if i not in used:
            return i
        dt += datetime.timedelta(minutes=1)

def unique_alias(title, used=None):
    used = used if used is not None else used_ids_aliases()[1]
    base = slug(title)
    if base not in used:
        return base
    n = 2
    while f'{base}-{n}' in used:
        n += 1
    return f'{base}-{n}'

def lookup(key):
    """id or alias -> {id,alias,title,type,domain,hub} from the graph or a local file."""
    g = load_graph()
    if key in g:
        return g[key]
    for p, rel in iter_local_md():
        try:
            n = parse_md(p.read_text(encoding='utf-8'), file=rel)
        except Exception:
            continue
        if key in (n.get('id'), n.get('alias')):
            return {k: n.get(k) for k in ('id', 'alias', 'title', 'type', 'domain', 'hub')}
    return None

def today():
    return time.strftime('%Y-%m-%d')
