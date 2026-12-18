#!/usr/bin/env python3
"""Tool registry, script routing and skills for dap's pipeline (agent.py, pipeline.py, `llm tools`).

Tools: one module per tool in $LLM_TOOLS_DIR (~/llm/tools/*.py) with
  NAME (str), DESC (one line), ARGS ({arg: description}), CONFIRM (bool: changes state -> needs y/n / --yes),
  run(**args) -> str, and optional ROUTES = [(regex, fn(match) -> args dict)] for obvious intents,
  DIRECT (bool: a routed call prints the tool output without the model; else the output is handed to the model).
Every tool runs locally or fetches plain data; none calls another LLM.
Skills: $LLM_SKILLS_DIR (~/llm/skills/*.md), short how-to notes with a "keywords:" line; the best match (word overlap
>= SKILL_MIN) is added to the user turn only when relevant.
CLI:  tools.py list [--brief]   |   tools.py run NAME key=value ... [--yes]   |   tools.py route "text"   |   tools.py skill "text"
Switches: DAP_ROUTE=0 (no script routing), DAP_SKILLS=0 (no skills), DAP_YES=1 (pre-confirm, like --yes)."""
import importlib.util, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf

HOME = llmconf.LLM_HOME
TOOLS_DIR = llmconf.need('LLM_TOOLS_DIR')
SKILLS_DIR = llmconf.need('LLM_SKILLS_DIR')
SKILL_MIN = 2
_REG = {}

def registry():
    """{name: module}, loaded once from TOOLS_DIR (sorted by file name); a broken tool file is skipped with a warning."""
    if _REG:
        return _REG
    if not os.path.isdir(TOOLS_DIR):
        return _REG
    for f in sorted(os.listdir(TOOLS_DIR)):
        if not f.endswith('.py') or f.startswith('_'):
            continue
        try:
            spec = importlib.util.spec_from_file_location('dap_tool_' + f[:-3], os.path.join(TOOLS_DIR, f))
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            assert isinstance(m.NAME, str) and isinstance(m.DESC, str) and isinstance(m.ARGS, dict) and callable(m.run)
            m.CONFIRM = bool(getattr(m, 'CONFIRM', False)); m.DIRECT = bool(getattr(m, 'DIRECT', False))
            _REG[m.NAME] = m
        except Exception as e:
            print(f'tools: skipped {f} ({type(e).__name__}: {str(e)[:80]})', file=sys.stderr)
    return _REG

def prompt_line():
    """Deterministic one-line tool list for agent.TOOL_SYSTEM (sorted names; part of the cached prefix)."""
    return ', '.join(f"{n}({', '.join(m.ARGS)})" for n, m in sorted(registry().items()) if getattr(m, 'IN_PROMPT', True))

def needs_confirm(name, args):
    m = registry()[name]
    f = getattr(m, 'needs_confirm', None)
    return bool(f(**args)) if callable(f) else m.CONFIRM

def call(name, args, confirm=None):
    """Run a tool. confirm(prompt) -> bool is asked for CONFIRM tools; None = refuse unless DAP_YES=1. Never raises."""
    reg = registry()
    if name not in reg:
        return f'Error: unknown tool {name!r}. Known: {", ".join(sorted(reg))}'
    m = reg[name]
    args = {k: v for k, v in (args or {}).items() if k in m.ARGS}
    try:
        if needs_confirm(name, args):
            desc = f'{name}({", ".join(f"{k}={v!r}" for k, v in args.items())})'
            ok = os.environ.get('DAP_YES') == '1' or (confirm is not None and confirm(desc))
            if not ok:
                return f'Refused: {name} changes state and needs confirmation (llm chat asks y/n; one-shot turns need --yes).'
        return str(m.run(**args))
    except TypeError as e:
        return f'Error: bad arguments for {name}: {str(e)[:120]}. Expected: {", ".join(m.ARGS)}'
    except Exception as e:
        return f'Error: {name} failed ({type(e).__name__}: {str(e)[:160]})'

def route(text):
    """Script routing: the first tool ROUTE regex that matches the whole request -> (name, args); else None. DAP_ROUTE=0 disables."""
    if os.environ.get('DAP_ROUTE', '1') == '0':
        return None
    t = text.strip()
    for name, m in sorted(registry().items(), key=lambda kv: getattr(kv[1], 'ROUTE_ORDER', 50)):
        for rx, fn in getattr(m, 'ROUTES', ()):
            mt = re.match(rx, t, re.I | re.S)
            if mt:
                try:
                    a = fn(mt)
                except Exception:
                    a = None
                if a is not None:
                    return name, a
    return None

_W = re.compile(r"[a-z0-9]+")
def _words(s):
    return {w[:6] for w in _W.findall(s.lower()) if len(w) > 2}

def skills():
    out = []
    if os.path.isdir(SKILLS_DIR):
        for f in sorted(os.listdir(SKILLS_DIR)):
            if f.endswith('.md'):
                txt = open(os.path.join(SKILLS_DIR, f), encoding='utf-8').read().strip()
                kw = re.search(r'^keywords:\s*(.*)$', txt, re.M)
                body = re.sub(r'^keywords:.*\n?', '', txt, flags=re.M).strip()
                out.append((f[:-3], _words((kw.group(1) if kw else '') + ' ' + f[:-3].replace('-', ' ')), body))
    return out

def skill_for(text):
    """Best matching skill body (word-prefix overlap with its keywords/name >= SKILL_MIN), or ''. DAP_SKILLS=0 disables."""
    if os.environ.get('DAP_SKILLS', '1') == '0':
        return ''
    q = _words(text); best, bs = '', 0
    for name, kw, body in skills():
        s = len(q & kw)
        if s > bs:
            best, bs = body, s
    return best if bs >= SKILL_MIN else ''

def handle_routed(name, args, question, generate, confirm=None):
    """Run a script-routed call -> final answer text. DIRECT tools print their output; a module routed() hook handles
    its own flow (read_file summaries); other tools hand the output to the model with the cached prefix."""
    m = registry()[name]
    if getattr(m, 'EXPLICIT', False):
        confirm = lambda d: True  # the user's own words ("remember that ...") are the request
    if callable(getattr(m, 'routed', None)) and args.get('summarize'):
        return m.routed(args, question, generate)
    result = call(name, args, confirm)
    if m.DIRECT or result.startswith(('Error:', 'Refused:')):
        return result
    import core
    follow = getattr(m, 'FOLLOW', 'Answer the user using the tool_response. Reply with ANSWER:.')
    user = f'<tool_response>\n{result}\n</tool_response>\n{follow}\n\nQuestion: {question}'
    import agent
    text, _ = generate(core.prompt(core.cache_system(), user), agent.N_FIRST)
    kind, ans = agent.parse_output(agent.ask_clean(text))
    if kind != 'answer' or not ans.strip():
        return result
    return ans.strip()

def summarize_chunks(text, generate, question=None, chunk_chars=2500, max_chunks=None):
    """Map-reduce summary with the local model: each chunk (<= chunk_chars) -> 2-3 sentences, then one combined summary."""
    max_chunks = max_chunks or int(os.environ.get('LLM_FILE_MAX_CHUNKS') or 4)
    paras, chunks, cur = re.split(r'\n\s*\n', text), [], ''
    for p in paras:
        while len(p) > chunk_chars:
            chunks.append((cur + '\n' + p[:chunk_chars]).strip()); cur = ''; p = p[chunk_chars:]
        if len(cur) + len(p) > chunk_chars and cur:
            chunks.append(cur.strip()); cur = ''
        cur += '\n\n' + p
    if cur.strip():
        chunks.append(cur.strip())
    total = len(chunks); chunks = chunks[:max_chunks]
    task = f'Answer from this text: {question}' if question else 'Summarize this text in 2-3 sentences.'
    parts = []
    for c in chunks:
        p = f"<|im_start|>user\n{task}\n\nText:\n{c} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        parts.append((generate(p, 160)[0] or '').strip())
    if len(parts) == 1:
        out = parts[0]
    else:
        p = ("<|im_start|>user\nCombine these partial summaries into one short summary:\n" + '\n'.join(f'- {x}' for x in parts)
             + " /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        out = (generate(p, 200)[0] or '').strip()
    if total > len(chunks):
        out += f'\n(Summary covers the first {len(chunks)} of {total} parts; set LLM_FILE_MAX_CHUNKS for more.)'
    return out

def _cli(argv):
    if not argv or argv[0] in ('list', '-l'):
        reg = registry()
        for n, m in sorted(reg.items()):
            if '--brief' in argv:
                print(f"  {n:<16} {m.DESC}{' [confirm]' if m.CONFIRM else ''}")
            else:
                print(f"{n}({', '.join(m.ARGS)}){' [confirm]' if m.CONFIRM else ''}: {m.DESC}")
                for a, d in m.ARGS.items():
                    print(f'    {a}: {d}')
        if not reg:
            print(f'no tools in {TOOLS_DIR}')
        return 0
    if argv[0] == 'run' and len(argv) >= 2:
        args, yes = {}, '--yes' in argv
        for kv in argv[2:]:
            if kv == '--yes':
                continue
            k, _, v = kv.partition('=')
            args[k] = v
        confirm = (lambda d: True) if yes else (lambda d: sys.stdin.isatty() and input(f'Run {d}? [y/N] ').strip().lower() in ('y', 'yes'))
        print(call(argv[1], args, confirm))
        return 0
    if argv[0] == 'route' and len(argv) >= 2:
        print(json.dumps(route(' '.join(argv[1:]))))
        return 0
    if argv[0] == 'skill' and len(argv) >= 2:
        print(skill_for(' '.join(argv[1:])) or '(no skill)')
        return 0
    print(__doc__.split('CLI:')[1].split('Switches')[0].strip(), file=sys.stderr)
    return 2

if __name__ == '__main__':
    sys.exit(_cli(sys.argv[1:]))
