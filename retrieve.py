"""retrieve: chat/embedding server utilities (server_up, http_json, server_rss) for dap. Retrieval itself is
rag/gt3.py (v3 store); the pre-refactor hybrid/keyword/planner code is in the box archive (/workspace/dap-archive/)."""
import json, os, re, sqlite3, struct, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf

HOME = os.path.expanduser('~/llm')
DB = os.environ['GT_NOTES_DB']
# sqlite-vec loadable extension. Absolute path next to this file (~/llm/lib/vec0.so).
# Python's sqlite3 accepts the path with or without the .so suffix; we pass the real file.
# rebuild: sqlite-vec.c (github.com/asg017/sqlite-vec; copy in ~/llm-snapshots/llm-20261208-2223.tar.gz) -> clang -shared -fPIC -O3 -o ~/llm/lib/vec0.so sqlite-vec.c
#          (do not define SQLITE_CORE; the .so must use the extension API)
VEC_SO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib', 'vec0.so'))
EMB_MODEL = os.environ['GT_EMB_MODEL']
DIM = 768
DEFAULT_K = 2          # hybrid budget: at most this many notes in the prompt
MIN_RRF = 0.5          # drop a hit if its RRF is < MIN_RRF * top score; always keep the top hit
MIN_SCORE = 0.018      # absolute gate: if the top RRF is below this, return no notes
VEC_SOLO = float(os.environ.get('DAP_VEC_SOLO', '0.14'))   # import top vector hit this close passes the absolute gate even if FTS missed it (bigger store dilutes FTS)
RRF_K = 60             # Reciprocal Rank Fusion k
SEP = '<#sep#>'
QUERY_PREFIX, DOC_PREFIX = 'search_query: ', 'search_document: '
CHAT_URL = os.environ['LLM_CHAT_URL']
EMB_URL = os.environ['LLM_EMB_URL']
STOP = set('a an the of in on to for and or is are was were be by as at it its from with that this these those '
           'what which who whom how why when where do does did can could should would may might will than then '
           'into about not no if but so there their them they you your we our i me my have has had'.split())

timing = {}  # last-call ms: embed_ms, keyword_ms, vector_ms, retrieval_ms (read by ask.py)

def use_server():
    return not os.environ.get('ASK_NO_SERVER')

def server_up(base, timeout=0.4):
    """True when llama-server at `base` answers /health. False on timeout, refuse, or --no-server."""
    if not use_server():
        return False
    try:
        urllib.request.urlopen(base.rstrip('/') + '/health', timeout=timeout)
        return True
    except Exception:
        return False

def http_json(url, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def server_rss():
    """{'chat': MB, 'emb': MB} from pidfiles + /proc/<pid>/status VmRSS; missing servers omitted."""
    out = {}
    for name in ('chat', 'emb'):
        pf = os.path.join(HOME, 'run', f'llama-{name}.pid')
        try:
            pid = open(pf).read().strip()
            for line in open(f'/proc/{pid}/status'):
                if line.startswith('VmRSS:'):
                    out[name] = int(line.split()[1]) / 1024.0
                    break
        except (FileNotFoundError, ValueError, ProcessLookupError, PermissionError, OSError):
            pass
    return out

timing = {}

def hybrid(question, k=DEFAULT_K, min_rrf=None, min_score=None, **_):
    """Shim: the v3 answer mode (recall_store -> gt3.recall)."""
    import recall_store
    hits = recall_store.recall(question, k=k); timing.update(recall_store.timing); return hits
