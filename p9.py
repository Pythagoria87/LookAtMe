import os, re, shutil, subprocess
H = os.path.expanduser('~/llm'); A = os.path.join(H, 'archive', 'pre-supercharge')
os.makedirs(A, exist_ok=True)
if not os.path.isdir(os.path.join(A, 'rag')):
    shutil.copytree(os.path.join(H, 'rag'), os.path.join(A, 'rag'), ignore=shutil.ignore_patterns('__pycache__', '*.bak-*'))
for f in ('config.env', 'bin/llm', 'bin/llm-serve'):
    os.makedirs(os.path.dirname(os.path.join(A, f)), exist_ok=True); shutil.copy(os.path.join(H, f), os.path.join(A, f))
# 1. slim retrieve.py: server/HTTP utilities only; hybrid() is a shim over the v3 answer mode
src = open(os.path.join(H, 'rag/retrieve.py')).read()
head = src[:src.index('def connect(')]
head = head.replace('import gate, plan\n', '')
head = re.sub(r'^"""[\s\S]*?"""', '"""retrieve: chat/embedding server utilities (server_up, http_json, server_rss) for dap. Retrieval itself is\nrag/gt3.py (v3 store); the pre-refactor hybrid/keyword/planner code is archived in ~/llm/archive/pre-supercharge/rag."""', head, count=1)
head += '''timing = {}

def hybrid(question, k=DEFAULT_K, min_rrf=None, min_score=None, **_):
    """Shim: the v3 answer mode (recall_store -> gt3.recall, or the archived v2 code with DAP_STORE=v2)."""
    import recall_store
    hits = recall_store.recall(question, k=k); timing.update(recall_store.timing); return hits
'''
open(os.path.join(H, 'rag/retrieve.py'), 'w').write(head)
# 2. superseded modules leave rag/ (kept in the archive for DAP_STORE=v2)
for m in ('plan.py', 'trie.py', 'gate.py', 'gt2snip.py', 'build_db.py'):
    p = os.path.join(H, 'rag', m)
    if os.path.exists(p): os.unlink(p)
for f in os.listdir(os.path.join(H, 'rag')):
    if '.bak-' in f: shutil.move(os.path.join(H, 'rag', f), os.path.join(A, 'rag', f))
for f in os.listdir(os.path.join(H, 'run')):
    if f.endswith(('.sh', '.py', '.txt')) and f != 'memguard.sh':
        os.makedirs(os.path.join(A, 'run'), exist_ok=True); shutil.move(os.path.join(H, 'run', f), os.path.join(A, 'run', f))
# 3. eval scripts use the store switch
for f in os.listdir(os.path.join(H, 'rag')):
    if f.startswith('eval') and f.endswith('.py'):
        p = os.path.join(H, 'rag', f); s = open(p).read()
        s2 = re.sub(r'^(\s*)import trie\s*$', r'\1import recall_store as trie', s, flags=re.M)
        if s2 != s: open(p, 'w').write(s2)
# 4. bin/llm: reindex = the one build (+ lint)
b = open(os.path.join(H, 'bin/llm')).read()
i = b.index('  reindex)'); j = b.index('  tools)', i)
b = b[:i] + '  reindex) "$PY" "$LLM_HOME/gt3/gtcli.py" build "$@" && exec "$PY" "$LLM_HOME/gt3/gtcli.py" lint ;;  # help: the one build of the v3 store (trie, vectors, graph; incremental; --full snapshots first), then lint\n  gt)      exec "$PY" "$LLM_HOME/gt3/gtcli.py" "$@" ;;  # help: grokthought CLI: llm gt new|link|unlink|rm|find|explore|deep|lint|build|regions|log\n' + b[j:]
open(os.path.join(H, 'bin/llm'), 'w').write(b)
# 5. config.env: planner flags retired
c = open(os.path.join(H, 'config.env')).read()
c = re.sub(r'# grokthought planner \(2026-12-10\).*\nDAP_REGIONS=.*\nDAP_PLAN_LOG=.*\n', '', c)
open(os.path.join(H, 'config.env'), 'w').write(c)
print('phase9 ok')
