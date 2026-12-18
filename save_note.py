"""save_note: store a note as a lexdat snippet (agent.save_note). Model-initiated saves need confirmation unless the
user's own message asked to remember/save; script-routed 'remember that ...' is the user's explicit request."""
import os, sys
NAME = 'save_note'
DESC = 'save a note to your knowledge base (lexdat snippet)'
ARGS = {'title': 'short title', 'content': 'text to store'}
CONFIRM = True
DIRECT = True
IN_PROMPT = False  # described in agent.TOOL_SYSTEM already
EXPLICIT = True    # a routed call is the user's explicit request
ROUTE_ORDER = 5
def _r(m):
    c = m.group(1).strip()
    c = c[0].upper() + c[1:]
    return {'title': ' '.join(c.split()[:6]).rstrip('.,;:'), 'content': c if c.endswith(('.', '!', '?')) else c + '.'}
ROUTES = [(r'^(?:please\s+)?(?:remember|note|keep in mind|save this|store this)(?:\s+that)?[:\s]+(.+?)\s*$', _r)]
def run(title, content):
    sys.path.insert(0, os.path.join(os.environ.get('LLM_HOME') or os.path.expanduser('~/llm'), 'rag'))
    import agent
    return f'Note saved as ID {agent.save_note(title, content)}'
