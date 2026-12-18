"""fact_check: answer a plain question from the web, cross-checked: search, read the top distinct-domain pages (read_page),
extract claims, keep only claims that >= DAP_FC_MIN_SOURCES independent sources support (tools/_factcheck.py). The model then answers
from the kept claims only, citing [n]. Added 2026-12-16."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _factcheck as F

NAME = 'fact_check'
DESC = 'answer a question from several web sources, keeping only facts 2+ independent sources agree on'
ARGS = {'question': 'the question or claim to check'}
CONFIRM = False
ROUTE_ORDER = 6   # before web_search
FOLLOW = ('Answer the user using only the cross-checked claims in the tool_response and cite them as [n] with the URL. '
          'If it says nothing was cross-checked, say the answer could not be verified. Reply with ANSWER:. Do not call a tool again.')
ROUTES = [(r'^\s*(?:please\s+)?(?:fact[- ]?check|verify|cross[- ]?check|double[- ]?check)(?:\s+(?:that|whether|if))?[\s:]+(.+?)[\s?.!]*$',
           lambda m: {'question': m.group(1)}),
          (r'^\s*(?:verified|cross[- ]?checked|fact[- ]?checked)\s+answer[\s:]+(.+?)[\s?.!]*$', lambda m: {'question': m.group(1)})]

def run(question):
    q = (question or '').strip()
    if not q:
        return 'Error: empty question'
    info = F.check(q, question=True)
    if not info['verified']:
        src = ', '.join(p['url'] for p in info['pages']) or 'none'
        return f'Nothing was cross-checked for {q!r} ({info["reason"]}). Sources read: {src}'
    text, urls = F.cite(info)
    out = (f'Cross-checked claims (each supported by {F.knobs()["min_src"]}+ independent sources; {info["dropped"]} single-source '
           f'or contradicted claims dropped):\n{text}\nSources:\n' + '\n'.join(f'[{i + 1}] {u}' for i, u in enumerate(urls)))
    return out[:1600]
