import os, re
p = os.path.expanduser('~/llm/rag/agent.py'); s = open(p).read()
i = s.index('def save_note('); j = s.index('\ndef ', i + 10)
new = '''def save_note(title, content, domain=None, tags=None, index=True, definition=None):
    """Save a chat note into the v3 store through the one growth recipe (gt3/gtcli.py new: tree, links, lint, quarantine,
    build, eval). Home #3.2 (Personal / Local); related links to the top recall hits. Returns '#<home>_<id>'."""
    import subprocess, sys, time, unicodedata
    import recall_store
    base = re.sub(r'[^a-z0-9]+', '-', unicodedata.normalize('NFKD', title).encode('ascii', 'ignore').decode().lower()).strip('-')[:60] or 'note'
    reg = __import__('json').load(open(os.path.expanduser('~/llm/kb/v3/registry.json')))['nums']
    nid, k = base, 2
    while nid in reg: nid, k = f'{base}-{k}', k + 1
    try:
        hits = recall_store.recall(f'{title}. {content}', k=3)
    except Exception as e:
        _log(f'recall for links failed ({type(e).__name__}); no related links'); hits = []
    cmd = [sys.executable, os.path.expanduser('~/llm/gt3/gtcli.py'), 'new', nid, title, '--home', '#3.2', '--body', content,
           '--definition', definition or G.first_sentence(content)]
    for n, _ in hits: cmd += ['--link', 'related:' + n['id']]
    t = time.perf_counter(); r = subprocess.run(cmd, capture_output=True, text=True)
    _log(f'saved {nid} via growth recipe {"ok" if r.returncode == 0 else "FAILED: " + (r.stderr or r.stdout).strip()[-120:]} in {(time.perf_counter() - t) * 1000:.0f} ms')
    return f'#3.2_{nid}'
'''
s = s[:i] + new + s[j:]
s = s.replace("save_note writes a lexdat snippet  ~/llm/kb/snippets/#<taxonomy>_<token>.md  (mksnip conventions, default #3.2)", "save_note writes a v3 note (kb/v3) through the growth recipe in gt3/gtcli.py (home #3.2)")
open(p, 'w').write(s); print('ok')
