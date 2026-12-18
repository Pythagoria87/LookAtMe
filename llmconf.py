"""Shared config: load ~/llm/config.env into os.environ (values already in the environment win)
and expose the constants every script shares. Import it before reading any LLM_/GT_/LEXDAT env var."""
import os, re

LLM_HOME = os.environ.get('LLM_HOME') or os.path.expanduser('~/llm')
CONF = os.environ.get('LLM_CONFIG') or os.path.join(LLM_HOME, 'config.env')
_VAR = re.compile(r'\$\{(\w+)(?::-((?:[^{}]|\$\{[^}]*\})*))?\}|\$(\w+)')

def _expand(v):
    def sub(m):
        val = os.environ.get(m.group(1) or m.group(3), '')
        if m.group(1) and not val and m.group(2) is not None:
            return _expand(m.group(2))
        return val
    return _VAR.sub(sub, v)

def load(path=CONF):
    if not os.path.exists(path):
        return False
    for line in open(path, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.removeprefix('export ').split('=', 1)
        v = v.strip()
        if v[:1] in ('"', "'") and v.find(v[0], 1) > 0:  # quoted value; ignore anything after the closing quote (e.g. # comment)
            v = v[1:v.find(v[0], 1)] if v[0] == "'" or '${' not in v else v[1:v.rfind(v[0])]
        elif ' #' in v:
            v = v.split(' #', 1)[0].strip()
        os.environ.setdefault(k.strip(), _expand(v))
    return True

LOADED = load()
NO_NOTES = os.environ.get('LLM_NO_NOTES', '')


# ---------- the ONE config source (2026-12-16 unify): every value below comes from config.env (or the caller's environment). ----------
# No defaults live in code: a missing key is a config error, reported by bin/llm-check.
def need(k):
    v = os.environ.get(k)
    if v is None or v == '':
        raise KeyError(f'{k} is not set in {CONF}')
    return v

def model_template(model_dir):
    """Prompt template for a model dir, from its config.json model_type. The wire format is ChatML for every supported model;
    smol_server.py translates ChatML markers to Granite's role markers for granitemoe."""
    import json
    try:
        mt = json.load(open(os.path.join(model_dir, 'config.json'))).get('model_type', '')
    except Exception:
        return 'unknown'
    return {'granitemoe': 'granite', 'granite': 'granite', 'llama': 'chatml'}.get(mt, 'unknown:' + mt)

def template():
    t = need('LLM_TEMPLATE')
    return model_template(need('LLM_CHAT_MODEL')) if t == 'auto' else t

def speedup_key(model):
    """config.env key holding the server flags SCThinker speedup promoted for this model."""
    return 'SPEEDUP_FLAGS_' + re.sub(r'[^A-Za-z0-9]', '_', os.path.basename(model.rstrip('/')))

def _int(k): return int(re.match(r'\s*(\d+)', need(k)).group(1))
CHAT_MODEL = os.environ.get('LLM_CHAT_MODEL', '')
CHAT_URL = os.environ.get('LLM_CHAT_URL', '')
def knobs():
    """Pipeline knobs (all from config.env)."""
    return dict(budget=_int('DAP_PROMPT_BUDGET'), notes_tokens=_int('DAP_NOTES_TOKENS'), n_first=_int('DAP_N_FIRST'),
                n_follow=_int('DAP_N_FOLLOW'), max_ex=_int('DAP_MAX_EXCHANGES'), ponder_n=_int('DAP_PONDER_N'),
                summary_n=_int('DAP_SUMMARY_N'), gen_timeout=_int('LLM_GEN_TIMEOUT'))
REQUIRED = ('LLM_HOME', 'LLM_PY', 'LLM_CHAT_MODEL', 'LLM_EMB_MODEL', 'LLM_CHAT_URL', 'LLM_EMB_URL', 'LLM_TEMPLATE', 'LLM_SLOT_DIR',
            'LLM_TOOLS_DIR', 'LLM_SKILLS_DIR', 'LLM_GEN_TIMEOUT', 'LLM_NO_NOTES', 'DAP_PROMPT_BUDGET', 'DAP_NOTES_TOKENS', 'DAP_N_FIRST',
            'DAP_N_FOLLOW', 'DAP_MAX_EXCHANGES', 'DAP_PONDER_N', 'DAP_SUMMARY_N', 'GT_SAVE', 'LEXDAT', 'GT_V3', 'GT_TAU', 'GT_AUTHOR',
            'GT_NOTES_DB', 'GT_EMB_MODEL', 'GT_KB', 'LEXDAT_DAT', 'LLM_SNIPPETS', 'LLM_PAGE_CHARS', 'LLM_SHELL_ALLOW', 'LLM_FILE_DIRS',
            'DAP_FC_SOURCES', 'DAP_FC_MIN_SOURCES', 'DAP_FC_SIM', 'DAP_FC_CONTRA_SIM', 'DAP_FC_MAX_CLAIMS', 'DAP_FC_CLAIM_N', 'DAP_FC_OVERLAP', 'DAP_FC_BLOCKLIST', 'DAP_FC_FAIL_MAX', 'DAP_FC_MAX_FETCH',
            'DAP_EDGE_STATS', 'DAP_EDGE_MAX', 'DAP_EDGE_CONF_MAX', 'DAP_EDGE_CONF_MIN', 'DAP_EDGE_SAMPLE')
