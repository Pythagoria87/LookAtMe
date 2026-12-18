#!/usr/bin/env python3
"""llm doctor: read-only health check of ~/llm. Exit 1 if any FAIL.
  --kb        only the knowledge-base checks (used after llm reindex)
  --manifest  print sha256 + relpath of the files mirrored on the box (for /workspace/tools/llm-mirror)"""
import hashlib, os, re, sqlite3, struct, subprocess, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf

E = os.environ
HOME = llmconf.LLM_HOME
SNIP, DAT, LEX = E['LLM_SNIPPETS'], E['LEXDAT_DAT'], E['LEXDAT']
# phone-only paths (data, binaries, logs): not part of the box mirror
SKIP_DIRS = {'models', 'logs', 'slots', '__pycache__', 'target', '.git'}
SKIP_FILES = {'kb/graph.msgpack', 'kb/map-index.json', 'kb/notes.db', 'kb/snippets.dat', 'kb/snippets.dat.idx',
              'bin/lexdat', 'lib/vec0.so'}
fails = warns = 0

def say(level, msg):
    global fails, warns
    fails += level == 'FAIL'; warns += level == 'WARN'
    print(f'{level:4}  {msg}')

def manifest():
    for root, dirs, files in os.walk(HOME):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for f in sorted(files):
            p = os.path.join(root, f); rel = os.path.relpath(p, HOME)
            if rel in SKIP_FILES or f.endswith('.pyc'):
                continue
            yield hashlib.sha256(open(p, 'rb').read()).hexdigest(), rel

def dat_entries(dat):
    b = open(dat + '.idx', 'rb').read()
    if b[:4] != b'LXSD':
        raise ValueError('bad side file')
    n, dl = struct.unpack_from('<II', b, 5)
    d = b[13:13 + dl].decode(); o = 13 + dl
    offs = struct.unpack_from(f'<{n + 1}I', b, o); blob = b[o + 4 * (n + 1):]
    ents = set()
    for i in range(n):
        for e in blob[offs[i]:offs[i + 1]].decode().split('\t'):
            tid, _, tok = e.partition('\x1f'); ents.add(f'{tid}_{tok}')
    return d, n, ents

def check_kb():
    files = {f[:-3] for f in os.listdir(SNIP) if f.startswith('#') and f.endswith('.md') and '_' in f}
    try:
        d, n, ents = dat_entries(DAT)
        miss, extra = sorted(files - ents), sorted(ents - files)
        if os.path.realpath(d) != os.path.realpath(SNIP):
            say('FAIL', f'snippets.dat points at {d}, not {SNIP}')
        if miss or extra:
            say('FAIL', f'snippets.dat drift: {len(miss)} files not in dat {miss[:3]}, {len(extra)} dat entries without file {extra[:3]} (fix: llm reindex)')
        else:
            say('OK', f'snippets.dat: {n} keys cover all {len(files)} snippet files')
    except Exception as e:
        say('FAIL', f'snippets.dat unreadable: {type(e).__name__}: {e}')
    try:
        import build_db, msgpack, gtformat as G
        sys.path.insert(0, E['LEXDAT_DIR']); from snip import read_fm
        raw = open(E['GT_KB'], 'rb').read() if os.path.exists(E['GT_KB']) else msgpack.packb({'nodes': [], 'edges': []})   # grokthought store: no gt2 graph
        graph_ids = {n['id'] for n in msgpack.unpackb(raw, raw=False)['nodes']}
        local_ids = {G.parse_md(p.read_text(encoding='utf-8'), file=r)['id'] for p, r in G.iter_local_md(build_db.LOCAL_ROOT)}
        phone, imp = build_db._snippet_kinds()
        own_ids = {n['id'] for n in build_db.own_nodes()}
        want = (graph_ids | local_ids | own_ids | {'snip:' + os.path.basename(p)[:-3] for p in phone}
                | {build_db.import_id(p) for p in imp})
        c = sqlite3.connect(f"file:{E['GT_NOTES_DB']}?mode=ro", uri=True)
        have = {r[0] for r in c.execute('SELECT id FROM notes')}
        meta = dict(c.execute('SELECT key, value FROM meta'))
        c.close()
        if have != want:
            say('FAIL', f'notes.db drift: missing {sorted(want - have)[:4]} extra {sorted(have - want)[:4]} (fix: llm reindex)')
        else:
            say('OK', f'notes.db: {len(have)} rows = {len(own_ids)} own (author: user) + {len(graph_ids)} graph + {len(local_ids)} local + {len(phone)} phone + {len(imp)} imported snippets ({sum(build_db.import_id(p).startswith('gen:') for p in imp)} general)')
        if meta.get('graph_sha256') != hashlib.sha256(raw).hexdigest() or meta.get('local_sha256') != build_db.local_sha():
            say('FAIL', 'notes.db meta sha differs from graph.msgpack / local notes (fix: llm reindex)')
        else:
            say('OK', f"notes.db meta in sync (built {meta.get('built', '?')})")
        srcs = {}  # gt2snip + phone snippet sources (imports cite web URLs, so they are left out)
        for f in sorted(files):
            with open(os.path.join(SNIP, f + '.md'), encoding='utf-8') as fh:
                head = fh.read().split('\n---', 1)[0]
            if '\ngenerator: dap-import' in head:
                continue
            m = re.search(r'^source: *(.*)$', head, re.M)
            src = (m.group(1).strip().strip('"\'') if m else '')
            srcs.setdefault(src, []).append(f)
        gt_src = {s for s in srcs if not s.startswith('phone:')}
        orphan = sorted(gt_src - graph_ids - local_ids)
        unsnipped = sorted((graph_ids | local_ids) - gt_src)
        if orphan or unsnipped:
            say('WARN', f'snippet sources vs notes: {len(orphan)} snippets with unknown source {orphan[:3]}, {len(unsnipped)} notes without a snippet {unsnipped[:3]} (fix: llm reindex)')
        else:
            say('OK', f'snippet sources: every note has a snippet, every snippet source is a note ({len(srcs)} sources)')
    except Exception as e:
        say('FAIL', f'notes.db check failed: {type(e).__name__}: {str(e)[:120]}')

def check_env():
    say('OK' if llmconf.LOADED else 'WARN', f'config: {llmconf.CONF}' + ('' if llmconf.LOADED else ' missing (built-in defaults)'))
    for k in ('LLM_CHAT_MODEL', 'LLM_EMB_MODEL', 'LEXDAT', 'GT_NOTES_DB'):
        p = E.get(k, '')
        say('OK' if os.path.exists(p) else 'FAIL', f'{k}: {p.replace(os.path.expanduser("~"), "~")}' + ('' if os.path.exists(p) else ' (missing)'))
    try:
        r = subprocess.run([LEX, 'stem', 'running'], capture_output=True, text=True, timeout=10)
        say('OK' if r.returncode == 0 else 'FAIL', f'lexdat binary runs (stem running -> {r.stdout.strip()})')
    except Exception as e:
        say('FAIL', f'lexdat: {e}')
    try:
        import retrieve
        c = sqlite3.connect(':memory:'); c.enable_load_extension(True); c.load_extension(retrieve.VEC_SO)
        say('OK', f'sqlite-vec loads ({c.execute("select vec_version()").fetchone()[0]}, {os.path.relpath(retrieve.VEC_SO, HOME)})')
    except Exception as e:
        say('FAIL', f'sqlite-vec: {type(e).__name__}: {e}')
    for name, url in (('chat', E['LLM_CHAT_URL']), ('emb', E['LLM_EMB_URL'])):
        try:
            urllib.request.urlopen(url + '/health', timeout=1); st = 'up'
        except Exception:
            st = 'down (spawn fallback)'
        say('OK', f'server {name} {url}: {st}')
    st = os.statvfs(HOME); free = st.f_bavail * st.f_frsize / 2**30
    say('OK' if free > 2 else 'WARN', f'disk free: {free:.1f} GiB')
    mem = dict(l.split(':', 1) for l in open('/proc/meminfo') if ':' in l)
    avail = int(mem['MemAvailable'].split()[0]) / 2**20; tot = int(mem['MemTotal'].split()[0]) / 2**20
    say('OK' if avail > 1.5 else 'WARN', f'RAM available: {avail:.1f} / {tot:.1f} GiB (chat server needs about 1.3)')
    pyc = [os.path.join(r, f) for r, _, fs in os.walk(HOME) for f in fs if f.endswith('.pyc') and 'cpython-312' not in f]
    if pyc:
        say('WARN', f'{len(pyc)} stray non-3.12 .pyc files, e.g. {os.path.relpath(pyc[0], HOME)}')

def check_help():
    """Every `llm` subcommand (bin/llm case arm) and every ~/llm/bin executable needs a "# help:" line;
    chat.py SLASH_COMMANDS must match the slash commands handled in chat.py."""
    missing, subs, bins = [], [], []
    llm = os.path.join(HOME, 'bin', 'llm')
    lines = open(llm, encoding='utf-8').read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('case "$cmd" in'))
    block = []
    for l in lines[start + 1:]:
        if l.startswith('esac'):
            break
        if re.match(r'\s*[a-z][a-z0-9|_-]*\)', l):
            if block:
                subs.append(block)
            block = [l]
        elif block:
            block.append(l)
    if block:
        subs.append(block)
    for blk in subs:
        name = re.match(r'\s*([a-z][a-z0-9|_-]*)\)', blk[0]).group(1)
        if not any('# help: ' in l for l in blk):
            missing.append(f'llm {name}')
    for f in sorted(os.listdir(os.path.join(HOME, 'bin'))):
        p = os.path.join(HOME, 'bin', f)
        if not (os.path.isfile(p) and os.access(p, os.X_OK)):
            continue
        bins.append(f)
        if open(p, 'rb').read(4) == b'\x7fELF':
            continue  # compiled binary cannot carry a help line
        if not any(l.startswith('# help: ') for l in open(p, encoding='utf-8', errors='replace').read().splitlines()[:5]):
            missing.append(f'bin/{f}')
    chat = open(os.path.join(HOME, 'rag', 'chat.py'), encoding='utf-8').read()
    tbl = chat[chat.index('SLASH_COMMANDS = ('):]
    listed = set()
    for l in tbl[:tbl.index('\n)')].splitlines()[1:]:
        if not l.strip().startswith('#'):
            listed |= set(re.findall(r"\('(/[a-z-]+)'", l))
    handled = set(re.findall(r"line (?:in|=) \(?'(/[a-z-]+)'", chat)) | set(re.findall(r"c == '(/[a-z-]+)'", chat))
    handled -= {'/exit'}  # alias of /quit
    drift = sorted(handled ^ listed)
    if missing:
        say('WARN', f'help lines missing: {", ".join(missing)} (add "# help: ..." so llm help lists it)')
    if drift:
        say('WARN', f'chat slash commands: handled vs SLASH_COMMANDS differ: {drift}')
    if not missing and not drift:
        say('OK', f'help: {len(subs)} llm subcommands and {len(bins)} bin executables have help lines; '
                  f'{len(listed)} chat slash commands match the code')

def check_tools():
    """~/llm/tools registry: folder exists, every tool file loads with NAME/DESC/ARGS/run; skills folder; termux-api present."""
    import shutil, tools as T
    files = sorted(f for f in os.listdir(T.TOOLS_DIR) if f.endswith('.py') and not f.startswith('_')) if os.path.isdir(T.TOOLS_DIR) else []
    if not files:
        say('FAIL', f'tools: no tool files in {T.TOOLS_DIR}')
        return
    reg = T.registry()
    bad = [f for f in files if f[:-3] not in reg]
    conf = sorted(n for n, m in reg.items() if m.CONFIRM)
    say('FAIL' if bad else 'OK', f'tools: {len(reg)} loaded from {os.path.relpath(T.TOOLS_DIR, HOME)}' +
        (f'; failed to load: {", ".join(bad)}' if bad else f' (confirm: {", ".join(conf)})'))
    sk = [f for f in os.listdir(T.SKILLS_DIR) if f.endswith('.md')] if os.path.isdir(T.SKILLS_DIR) else []
    say('OK' if sk else 'WARN', f'skills: {len(sk)} in {os.path.relpath(T.SKILLS_DIR, HOME)}')
    miss = [c for c in ('termux-notification', 'termux-clipboard-get', 'termux-battery-status') if not shutil.which(c)]
    pdf = shutil.which('pdftotext')
    say('WARN' if miss else 'OK', f'phone tools: ' + (f'missing {", ".join(miss)} (pkg install termux-api)' if miss else 'termux-api commands present')
        + ('' if pdf else '; PDFs need pdftotext (pkg install poppler)'))

if __name__ == '__main__':
    if '--manifest' in sys.argv:
        for h, rel in manifest():
            print(h, rel)
        sys.exit(0)
    if '--kb' not in sys.argv:
        check_env()
    check_help()
    if '--kb' not in sys.argv:
        check_tools()
    check_kb()
    print(f'doctor: {fails} FAIL, {warns} WARN' + ('' if '--kb' in sys.argv else '; mirror: run llm-mirror check on the box'))
    sys.exit(1 if fails else 0)
