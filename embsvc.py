"""embsvc: the embedding server (llama-server :8081) per use (2026-12-15).
ensure(url): start it on first need (bin/llm-serve start-emb, waits for /health) and register this process as a user.
release(): drop this process as a user; the last user that started it stops it. Runs at process exit too (atexit; SIGTERM/SIGHUP
become SystemExit), so llm ask / llm deep / gtcli stop it when they finish or fail. chat.py calls release() after each turn.
LLM_EMB_RESIDENT=1: never stop it (old always-on behaviour; llm serve start boots it)."""
import atexit, os, signal, subprocess, sys, time, urllib.request
HOME = os.path.expanduser(os.environ.get('LLM_HOME', '~/llm'))
USERS = os.path.join(HOME, 'run', 'emb-users')
_mine = False; _hooked = False; timing = {}

def _up(url):
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/health', timeout=2) as r: return r.status == 200
    except Exception:
        return False

def _users():
    out = []
    for f in os.listdir(USERS) if os.path.isdir(USERS) else []:
        try: os.kill(int(f), 0); out.append(int(f))
        except (ValueError, ProcessLookupError, PermissionError): 
            try: os.unlink(os.path.join(USERS, f))
            except OSError: pass
    return out

def _hook():
    global _hooked
    if _hooked: return
    _hooked = True; atexit.register(release)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            if signal.getsignal(sig) in (signal.SIG_DFL, None): signal.signal(sig, lambda *a: sys.exit(128 + sig))
        except (ValueError, OSError): pass   # not the main thread

def ensure(url='http://127.0.0.1:8081'):
    global _mine
    os.makedirs(USERS, exist_ok=True); open(os.path.join(USERS, str(os.getpid())), 'w').close(); _hook()
    if _up(url): return
    t = time.perf_counter()
    subprocess.run([os.path.join(HOME, 'bin', 'llm-serve'), 'start-emb'], stdout=subprocess.DEVNULL, stderr=sys.stderr)
    timing['emb_start_s'] = time.perf_counter() - t; _mine = True
    print(f'embsvc: started embedding server in {timing["emb_start_s"]:.1f} s', file=sys.stderr)

def release():
    global _mine
    try: os.unlink(os.path.join(USERS, str(os.getpid())))
    except OSError: pass
    if os.environ.get('LLM_EMB_RESIDENT') == '1' or _users(): return
    if _mine or os.environ.get('LLM_EMB_STOP_ANY') == '1':
        subprocess.run([os.path.join(HOME, 'bin', 'llm-serve'), 'stop-emb'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _mine = False
