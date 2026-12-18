"""Agent stage of dap's one pipeline (rag/pipeline.py): parse_output, save_note, run_turn (one tool call per turn).

The model ends its turn with exactly one block:  ANSWER:\\n<text>   or   TOOL:\\n{"name": "save_note", ...}
save_note writes a v3 note (kb/v3) through the growth recipe in gt3/gtcli.py (home #3.2)
and rebuilds kb/snippets.dat.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf, gtformat as G
import tools as T
import time as _time
try:
    import scthinker_speedup as SP   # SCThinker speedup: tool timings (kill switch SPEEDUP=0)
except Exception:
    import types as _t
    SP = _t.SimpleNamespace(end=lambda *a, **k: None, begin=lambda *a, **k: None, lap=lambda *a, **k: None, mark=lambda *a, **k: None, embed_ms=lambda: 0, memo_recall=lambda fn, q, **k: fn(q, **k))

N_FIRST = llmconf.knobs()['n_first']    # config.env DAP_N_FIRST: must fit the JSON tool call
N_FOLLOW = llmconf.knobs()['n_follow']  # config.env DAP_N_FOLLOW

TOOL_SYSTEM = (   # trimmed 2026-12-15 (int4 pass): same rules, fewer tokens; old text in agent.py.bak-pre-int4
    "You are a local assistant. Relevant notes are already in the prompt: answer from them and never call recall.\n"
    "- If the user asks you to remember, note or save something, you must call save_note.\n"
    "- To make, add, write or create a note or entries about a topic, call create_notes(topic, count, title, body, definition).\n"
    "  \"Search my notes\" means recall(query), not web_search.\n"
    "- Other tools (same TOOL: format, these argument names): " + T.prompt_line() + ".\n"
    "- web_search: news, recent or unknown facts (never claim a search without calling it); fact_check: when the user asks to verify "
    "or accuracy matters; read_page: a given URL; "
    "calc: arithmetic; convert: units; read_file: the user's files; shell: system info. Never invent tool calls.\n"
    "End your turn with exactly one block, nothing after it:\n"
    "ANSWER:\n<text>\n"
    "or\n"
    "TOOL:\n"
    '{"name": "save_note", "arguments": {"title": "short title", "content": "the text to store"}}\n'
    "Examples:\n"
    "User: Remember that the spare key is under the blue pot.\n"
    "TOOL:\n"
    '{"name": "save_note", "arguments": {"title": "Spare key location", "content": "The spare key is under the blue pot."}}\n'
    "User: Search the web for the latest Android version.\n"
    "TOOL:\n"
    '{"name": "web_search", "arguments": {"query": "latest Android version"}}\n'
    "User: What is 2+2?\n"
    "ANSWER:\n"
    "4"
)

_MARK = re.compile(r'^[ \t]*(TOOL|ANSWER)[ \t]*:[ \t]*', re.M)

def _log(msg):
    print(f'agent: {msg}', file=sys.stderr)

def _parse_call(body):
    """First {...} JSON in body -> {'title','content'} or None when it is not a valid save_note call."""
    i = body.find('{')
    if i < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(body[i:])
    except ValueError:
        return None
    args = obj.get('arguments') if isinstance(obj, dict) else None
    if isinstance(obj, dict) and obj.get('name') == 'recall' and isinstance(args, dict):
        q = args.get('query')
        return {'tool': 'recall', 'query': q.strip()} if isinstance(q, str) and q.strip() else None
    if isinstance(obj, dict) and obj.get('name') not in ('save_note', 'recall') and isinstance(args, dict):
        reg = T.registry()
        name = obj.get('name')
        if name in reg:
            return {'tool': name, 'args': {k: v for k, v in args.items() if k in reg[name].ARGS}}
        return None
    if not (isinstance(obj, dict) and obj.get('name') == 'save_note' and isinstance(args, dict)):
        return None
    title, content = args.get('title'), args.get('content')
    if not (isinstance(title, str) and isinstance(content, str) and title.strip() and content.strip()):
        return None
    call = {'tool': 'save_note', 'title': title.strip(), 'content': content.strip()}
    if isinstance(args.get('domain'), str) and args['domain'].strip():
        call['domain'] = args['domain'].strip()
    tags = args.get('tags')
    if isinstance(tags, str) and tags.strip():
        call['tags'] = [x.strip() for x in tags.split(',') if x.strip()]
    elif isinstance(tags, list):
        call['tags'] = [str(x).strip() for x in tags if str(x).strip()]
    return call

def ask_clean(text):
    """Safety net: cut generated text at the first leaked chat-template token (<|im_start|>, <|im_end|>)."""
    m = re.search(r'<\|im_(?:start|end)\|>', text or '')
    return text[:m.start()] if m else text

def parse_output(text):
    """-> ('answer', text) or ('tool', {'title','content'}). Uses the LAST TOOL:/ANSWER: block.
    No marker, or an invalid tool call, is treated as a plain answer (invalid calls are logged)."""
    text = text or ''
    marks = list(_MARK.finditer(text))
    if not marks:
        return 'answer', text.strip()
    m = marks[-1]
    body = text[m.end():].strip()
    if m.group(1) == 'ANSWER':
        return 'answer', body
    call = _parse_call(body)
    if call is None:
        _log(f'invalid tool call, treating as plain answer: {body[:120]!r}')
        return 'answer', text.strip()
    return 'tool', call

def save_note(title, content, domain=None, tags=None, index=True, definition=None):
    """Save a chat note into the v3 store through the one growth recipe (gt3/gtcli.py new: tree, links, lint, quarantine,
    build, eval). Home #3.2 (Personal / Local); related links to the top recall hits. Returns '#<home>_<id>'."""
    import subprocess, sys, time, unicodedata
    import recall_store
    base = re.sub(r'[^a-z0-9]+', '-', unicodedata.normalize('NFKD', title).encode('ascii', 'ignore').decode().lower()).strip('-')[:60] or 'note'
    root = os.environ.get('GT_V3') or os.path.join(llmconf.need('LLM_HOME'), 'kb', 'v3')
    reg = __import__('json').load(open(os.path.join(root, 'registry.json')))['nums']
    nid, k = base, 2
    while nid in reg: nid, k = f'{base}-{k}', k + 1
    try:
        hits = recall_store.recall(f'{title}. {content}', k=3)
    except Exception as e:
        _log(f'recall for links failed ({type(e).__name__}); no related links'); hits = []
    cmd = [sys.executable, os.path.join(llmconf.need('LLM_HOME'), 'gt3', 'gtcli.py'), 'new', nid, title, '--home', '#3.2', '--body', content,
           '--definition', definition or G.first_sentence(content)]
    for n, _ in hits: cmd += ['--link', 'related:' + n['id']]
    t = time.perf_counter(); r = subprocess.run(cmd, capture_output=True, text=True)
    _log(f'saved {nid} via growth recipe {"ok" if r.returncode == 0 else "FAILED: " + (r.stderr or r.stdout).strip()[-120:]} in {(time.perf_counter() - t) * 1000:.0f} ms')
    return f'#3.2_{nid}'

def recall_tool(query):
    """Run the default recall path; return a compact tool_response (<= ~900 chars)."""
    import recall_store as trie
    hits, source = trie.smart_recall(query)
    _log(f'recall({query!r}) source={source} notes={len(hits)}')
    if not hits:
        return 'No matching notes found.'
    out, n = [], 0
    for note, _ in hits:
        line = f"{note['alias']}: {(note.get('summary') or '').strip()}"
        if out and n + len(line) > 900:
            break
        out.append(line[:500]); n += len(line)
    return '\n'.join(out)

_ASKED_SAVE = re.compile(r'\b(remember|note|save|store|keep|write down)\b', re.I)

def _last_user(prompt):
    i = prompt.rfind('<|im_start|>user\n')
    return prompt[i:] if i >= 0 else prompt

def run_turn(prompt, generate, confirm=None):
    """prompt: the built chat prompt (ends at the assistant turn). generate(prompt, n_predict) -> (text, code).
    Returns (answer_text, exit_code, saved_note_id_or_None). At most one tool call per turn; the follow-up cannot call a tool."""
    text, code = generate(prompt, N_FIRST)
    if os.environ.get('ASK_VERBOSE'):
        _log(f'raw: {text!r}')
    kind, payload = parse_output(ask_clean(text))
    if kind == 'answer':
        return payload, code, None
    nid = None
    if payload['tool'] == 'recall':
        # Single pass (2026-12-15): retrieval already ran before the model, so never re-prompt on a recall call.
        # Use text the model wrote before the call, else the Notes already in the prompt.
        _log(f"recall call ignored (single pass): {payload['query']!r}")
        marks = list(_MARK.finditer(text))
        pre = text[:marks[-1].start()].strip() if marks else ''
        pre = pre.split('ANSWER:', 1)[-1].strip() if 'ANSWER:' in pre else pre
        if pre:
            return pre, code, None
        m = re.search(r'(?:^|\n)Notes:\n(.*?)(?:\n\nQuestion: |\n\n|$)', prompt, re.S)
        return (m.group(1).strip() if m else 'No relevant notes found.'), code, None
    elif payload['tool'] == 'save_note':
        args = {k: v for k, v in payload.items() if k != 'tool'}
        asked = bool(_ASKED_SAVE.search(_last_user(prompt)))
        if not asked:
            # Plain question (2026-12-16 fix): Granite can answer with an unasked save_note call. Never prompt to save then;
            # show what the model wrote (text before the call), else the proposed note text as the answer.
            _log('save_note call without a save request; answering instead, nothing saved')
            marks = list(_MARK.finditer(text))
            pre = text[:marks[-1].start()].strip() if marks else ''
            pre = pre.split('ANSWER:', 1)[-1].strip() if 'ANSWER:' in pre else pre
            return (pre or args['content']), code, None
        try:
            _t0 = _time.perf_counter(); nid = save_note(**args); SP.mark('tool_exec', (_time.perf_counter() - _t0) * 1000, tool='save_note')
            result = f'Note saved as ID {nid}'
        except Exception as e:
            nid, result = None, f'Error: could not save the note ({type(e).__name__})'
        call = {'name': 'save_note', 'arguments': args}
        ask_for = 'Confirm briefly in one sentence using ANSWER:. Do not call a tool again.'
    else:
        name, args = payload['tool'], payload['args']
        _log(f'tool {name}({json.dumps(args, ensure_ascii=False)[:120]})')
        _t0 = _time.perf_counter(); result = T.call(name, args, confirm); SP.mark('tool_exec', (_time.perf_counter() - _t0) * 1000, tool=name)
        _log(f'tool result: {result[:100]!r}')
        m = T.registry()[name]
        if m.DIRECT or result.startswith(('Refused:', 'Error:')):
            return result, code, None  # the tool output is the answer; skip a second generation
        call = {'name': name, 'arguments': args}
        ask_for = getattr(m, 'FOLLOW', 'Answer the user using the tool_response. Reply with ANSWER:. Do not call a tool again.')
    follow = (prompt + 'TOOL:\n' + json.dumps(call, ensure_ascii=False)
              + '<|im_end|>\n<|im_start|>user\n<tool_response>\n' + result
              + '\n</tool_response> ' + ask_for + '<|im_end|>\n'
              + '<|im_start|>assistant\n')
    text2, code2 = generate(follow, N_FOLLOW)
    if os.environ.get('ASK_VERBOSE'):
        _log(f'raw follow-up: {text2!r}')
    kind2, payload2 = parse_output(ask_clean(text2))
    if kind2 == 'tool':  # one tool call per turn: ignore a second call
        _log('follow-up tried to call a tool again; ignored')
        payload2 = result
    return (payload2 or result), (code2 or code), nid
