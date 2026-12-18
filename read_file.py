"""read_file: read a .txt/.md/.pdf file from the allowed folders (LLM_FILE_DIRS) in ~2500-char parts.
~/downloads and ~/hemp-token are always refused. PDFs need pdftotext (pkg install poppler)."""
import os, re, shutil, subprocess
NAME = 'read_file'
DESC = 'read a .txt/.md/.pdf file from the allowed folders (notes, Documents, Download)'
ARGS = {'path': 'file name or path', 'part': 'part number, default 1'}
CONFIRM = False
FOLLOW = 'Answer the user using the tool_response (text from their file). Reply with ANSWER:. Do not call a tool again.'
CHUNK = 2500
ROUTES = [
    (r'^(?:please\s+)?(?:summari[sz]e|read|open)\s+(?:the\s+|my\s+)?(?:notes?\s+)?(?:(?:file|document|doc|pdf)\s+)?["\']?([^\s"\']+\.(?:txt|md|pdf))["\']?[\s?.!]*$',
     lambda m: {'path': m.group(1), 'summarize': True}),
    (r'^(?:please\s+)?(?:summari[sz]e|read|open)\s+(?:the\s+|my\s+)?file\s+["\']?(.+?)["\']?[\s?.!]*$',
     lambda m: {'path': m.group(1), 'summarize': True}),
]
EXTS = ('.txt', '.md', '.pdf')
HOME = os.path.expanduser('~')
DENY = [os.path.realpath(os.path.join(HOME, d)) for d in ('downloads', 'hemp-token', '.ssh', '.cloudflared')]

def allowed_dirs():
    raw = os.environ['LLM_FILE_DIRS']   # config.env
    return [os.path.realpath(os.path.expanduser(d)) for d in raw.split(':') if d.strip() and os.path.isdir(os.path.expanduser(d))]

def _inside(p, d):
    return p == d or p.startswith(d.rstrip('/') + '/')

def resolve(path):
    """-> (realpath, None) or (None, error). Bare names are searched (case-insensitive) in the allowed folders."""
    dirs = allowed_dirs()
    if not dirs:
        return None, 'no allowed folders exist (LLM_FILE_DIRS in ~/llm/config.env)'
    path = (path or '').strip().strip('"\'')
    cands = []
    if os.sep in path or path.startswith('~'):
        cands = [os.path.realpath(os.path.expanduser(path))]
    else:
        for d in dirs:
            for root, sub, files in os.walk(d):
                sub[:] = [s for s in sub if not s.startswith('.')]
                for f in files:
                    if f.lower() == path.lower():
                        cands.insert(0, os.path.join(root, f))
                    elif path.lower() in f.lower() and f.lower().endswith(EXTS):
                        cands.append(os.path.join(root, f))
        cands = [os.path.realpath(c) for c in cands]
        if not cands:
            return None, f'no file matching {path!r} in {", ".join(dirs)}'
        exact = [c for c in cands if os.path.basename(c).lower() == path.lower()]
        if not exact and len(cands) > 1:
            return None, 'several files match: ' + ', '.join(os.path.basename(c) for c in cands[:6])
        cands = exact[:1] or cands[:1]
    p = cands[0]
    if any(_inside(p, d) for d in DENY) or not any(_inside(p, d) for d in dirs):
        return None, f'{path} is outside the allowed folders ({", ".join(dirs)})'
    if not os.path.isfile(p):
        return None, f'{path} not found'
    if not p.lower().endswith(EXTS):
        return None, 'only .txt, .md and .pdf files are supported'
    return p, None

def read_text(p):
    if p.lower().endswith('.pdf'):
        if not shutil.which('pdftotext'):
            raise RuntimeError('pdftotext missing: run  pkg install poppler  to read PDFs')
        r = subprocess.run(['pdftotext', '-layout', '-l', '40', p, '-'], capture_output=True, text=True, timeout=60)
        if r.returncode:
            raise RuntimeError(r.stderr.strip()[:120])
        txt = r.stdout
    else:
        with open(p, encoding='utf-8', errors='replace') as f:
            txt = f.read(2_000_000)
    return re.sub(r'[ \t]+', ' ', re.sub(r'\n{3,}', '\n\n', txt)).strip()

def run(path, part=1, summarize=False):
    p, err = resolve(path)
    if err:
        return f'Error: {err}'
    try:
        txt = read_text(p)
    except Exception as e:
        return f'Error: {e}'
    n = max(1, -(-len(txt) // CHUNK))
    try:
        k = min(max(1, int(part or 1)), n)
    except ValueError:
        k = 1
    body = txt[(k - 1) * CHUNK:k * CHUNK]
    more = f' (part {k} of {n}; ask for part={k + 1} for more)' if n > k else (f' (part {k} of {n})' if n > 1 else '')
    return f'File: {p}{more}\n\n{body}'

def routed(args, question, generate):
    """Script-routed 'summarize <file>': map-reduce summary over up to LLM_FILE_MAX_CHUNKS parts."""
    import tools as T
    p, err = resolve(args['path'])
    if err:
        return f'Error: {err}'
    try:
        txt = read_text(p)
    except Exception as e:
        return f'Error: {e}'
    if not txt:
        return f'{os.path.basename(p)} is empty.'
    return f'{os.path.basename(p)}: ' + T.summarize_chunks(txt, generate, chunk_chars=CHUNK)
