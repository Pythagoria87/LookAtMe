"""recall: search your saved notes (agent.recall_tool)."""
import os, sys
NAME = 'recall'
DESC = 'search your saved notes'
ARGS = {'query': 'short search words'}
CONFIRM = False
IN_PROMPT = False
ROUTE_ORDER = 3   # before web_search: "search my notes ..." is a local notes search (2026-12-16)
DIRECT = True     # print the matching notes
ROUTES = [(r'^\s*(?:please\s+|can\s+you\s+)?(?:search|find|look\s*up|lookup|check)\s+(?:in\s+|through\s+)?(?:my|the|saved|local)\s+(?:saved\s+)?notes(?:\s+(?:for|about|on|regarding))?[:\s]+(.+?)[\s?.!]*$',
           lambda m: {'query': m.group(1)}),
          (r'^\s*(?:please\s+)?(?:search|find|look\s*up)\s+(?:for\s+)?(.+?)\s+in\s+(?:my|the|saved)\s+notes[\s?.!]*$',
           lambda m: {'query': m.group(1)}),
          (r'^\s*(?:my\s+)?notes\s+(?:search|about|on)\s+(.+?)[\s?.!]*$', lambda m: {'query': m.group(1)})]
def run(query):
    sys.path.insert(0, os.path.join(os.environ.get('LLM_HOME') or os.path.expanduser('~/llm'), 'rag'))
    import agent
    return agent.recall_tool(query)
