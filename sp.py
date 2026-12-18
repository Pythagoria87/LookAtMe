import os
p = os.path.expanduser('~/llm/rag/agent.py'); s = open(p).read()
rep = [
 ('"You are a local assistant with two tools: save_note and recall.\\n"', '"You are a local assistant with tools: save_note and others listed below. Relevant notes are already provided in the prompt; answer from them.\\n"'),
 ('    "- If the user asks about their own saved notes or memory and the Notes shown do not answer it, call recall with a short query.\\n"\n', '    "- Never call recall; the notes are already in the prompt.\\n"\n'),
 ('    "or\\n"\n    "TOOL:\\n"\n    \'{"name": "recall", "arguments": {"query": "short search words"}}\\n\'\n', ''),
 ('    "User: What did I save about the garage code?\\n"\n    "TOOL:\\n"\n    \'{"name": "recall", "arguments": {"query": "garage code"}}\\n\'\n', '    "User: What did I save about the garage code?\\n"\n    "ANSWER:\\n"\n    "<answer from the Notes>\\n"\n'),
]
for a, b in rep:
    assert a in s, a[:60]; s = s.replace(a, b, 1)
old = """    if payload['tool'] == 'recall':
        try:
            result = recall_tool(payload['query'])
        except Exception as e:
            result = f'Error: recall failed ({type(e).__name__})'
        call = {'name': 'recall', 'arguments': {'query': payload['query']}}
        ask_for = 'Answer the user using the tool_response. Reply with ANSWER:. Do not call a tool again.'"""
new = """    if payload['tool'] == 'recall':
        # Single pass (2026-12-15): retrieval already ran before the model, so never re-prompt on a recall call.
        # Use text the model wrote before the call, else the Notes already in the prompt.
        _log(f"recall call ignored (single pass): {payload['query']!r}")
        marks = list(_MARK.finditer(text))
        pre = text[:marks[-1].start()].strip() if marks else ''
        pre = pre.split('ANSWER:', 1)[-1].strip() if 'ANSWER:' in pre else pre
        if pre:
            return pre, code, None
        m = re.search(r'(?:^|\\n)Notes:\\n(.*?)(?:\\n\\nQuestion: |\\n\\n|$)', prompt, re.S)
        return (m.group(1).strip() if m else 'No relevant notes found.'), code, None"""
assert old in s; s = s.replace(old, new, 1)
open(p, 'w').write(s); print('patched')
