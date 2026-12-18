#!/usr/bin/env python3
"""assembly_check (bin/llm-check, 'llm check'): verifies dap is assembled as ONE pipeline with ONE entry point and ONE config source.
Static + dynamic; never writes notes, never changes config; stub turns use a temp Ponder dir and do not log speedup timings.
Prints PASS / WARN / FAIL lines and a summary; exit 1 on any FAIL. --no-server skips the server check;
--smoke "question" runs one real one-shot turn through llm chat at the end."""
import importlib, inspect, json, os, re, subprocess, sys, tempfile, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llmconf as C
H = C.need('LLM_HOME')
R = {'PASS': 0, 'WARN': 0, 'FAIL': 0}
def out(level, name, detail=''):
    R[level] += 1
    print(f'{level:<4} {name}' + (f': {detail}' if detail else ''), flush=True)
def check(name, fn):
    try:
        r = fn()
        if isinstance(r, tuple): out(*r)
        else: out('PASS', name, r or '')
    except AssertionError as e:
        out('FAIL', name, str(e)[:400])
    except Exception as e:
        out('FAIL', name, f'{type(e).__name__}: {str(e)[:250]}')

ALL = ('bin', 'rag', 'tools', 'gt3', 'spectral', 'skills')
def live(dirs=ALL):
    """Live files: not backups, caches or binaries."""
    fs = []
    for d in dirs:
        p = os.path.join(H, d)
        for root, ds, files in os.walk(p):
            ds[:] = [x for x in ds if x not in ('__pycache__', 'i8k', 'build')]
            for f in files:
                if '.bak' in f or f.endswith(('.pyc', '.so', '.o', '.staged', '.off', '.part')) or '.orig' in f: continue
                fp = os.path.join(root, f)
                try:
                    with open(fp, 'rb') as fh:
                        if b'\0' in fh.read(4096): continue
                except OSError: continue
                fs.append(fp)
    return fs + ([os.path.join(H, 'README.md'), os.path.join(H, 'config.env')] if dirs == ALL else [])
def rd(p): return open(p, encoding='utf-8', errors='replace').read()
def rel(p): return os.path.relpath(p, H)

# 1. ONE config source
def c_config_keys():
    miss = [k for k in C.REQUIRED if not os.environ.get(k)]
    assert not miss, 'missing in config.env: ' + ', '.join(miss)
    return f'{len(C.REQUIRED)} required keys set from {rel(C.CONF)}'
def c_config_single():
    bad = []
    for root, ds, files in os.walk(H):
        ds[:] = [d for d in ds if d not in ('models', 'kb', 'logs', '__pycache__', 'snapshots', 'notes', '.git', 'lexdat')]
        for f in files:
            if '.bak' in f: continue
            fp = os.path.join(root, f)
            if f.endswith(('.env', '.conf', '.ini', '.toml', '.cfg')) and fp != C.CONF: bad.append(rel(fp))
    for d in ('kb/speedup', 'kb'):
        for f in os.listdir(os.path.join(H, d)) if os.path.isdir(os.path.join(H, d)) else []:
            if f.endswith('.env'): bad.append(f'{d}/{f}')
    for fp in live(('bin',)):   # shell scripts may source config.env only
        for m in re.finditer(r'(?m)^[^#\n]*?(?:^|[;&|{(]\s*|\s)(?:\.|source)\s+"?([^"\s;]+)', rd(fp)):
            if not m.group(1).endswith('config.env'): bad.append(f'{rel(fp)} sources {m.group(1)}')
    for fp in [f for f in live(('rag', 'tools', 'gt3')) if f.endswith('.py')]:
        if re.search(r'''open\([^)]*['"][^'"]*\.env['"]''', rd(fp)): bad.append(f'{rel(fp)} opens an .env file')
    assert not bad, 'other config sources: ' + '; '.join(sorted(set(bad)))
    return 'config.env is the only config file (llmconf parses it; bin scripts source only it)'
TOP = ('rag/pipeline.py', 'rag/core.py', 'rag/chat.py', 'rag/agent.py', 'rag/tools.py', 'rag/ponder.py', 'rag/recall_store.py', 'rag/llmconf.py')
HARD = re.compile(r"""127\.0\.0\.1|:808[01]\b|models/(?:SmolLM|granite|Qwen|SmallThinker)|expanduser\(['"]~/llm""")
def c_config_hardcoded():
    bad = [f'{f}:{i + 1}' for f in TOP for i, l in enumerate(rd(os.path.join(H, f)).split('\n'))
           if HARD.search(l) and not l.lstrip().startswith('#') and f != 'rag/llmconf.py']
    assert not bad, 'hardcoded host/port/model/path in the pipeline: ' + ', '.join(bad)
    soft = []
    for fp in [f for f in live(('rag', 'tools', 'gt3', 'bin')) if rel(f) not in TOP and not rel(f).startswith('rag/eval')]:
        n = sum(1 for l in rd(fp).split('\n') if re.search(r"""os\.environ\.get\(['"](?!LLM_HOME|LLM_CONFIG)(LLM_|GT_|LEXDAT)\w*['"]\s*(,|\)\s*or)(?!\s*['"][01]['"])""", l))
        if n: soft.append(f'{rel(fp)} x{n}')
    if soft:
        return ('WARN', 'config: env fallback defaults outside the pipeline (dormant: config.env always loads first)', ', '.join(soft))
    return 'no hardcoded values'

# 2. entry points
def c_llm_subcommands():
    s = rd(os.path.join(H, 'bin', 'llm')); body = s[s.index('case "$cmd" in'):]
    bad, n = [], 0
    for m in re.finditer(r'(?m)^\s*([a-z][a-z|_-]*)\)\s*(.*?);;', body):
        n += 1
        for t in re.findall(r'\$LLM_HOME/([\w./-]+)', m.group(2)):
            p = os.path.join(H, t)
            if not os.path.exists(p): bad.append(f'{m.group(1)} -> {t} missing')
            elif t.startswith('bin/') and not os.access(p, os.X_OK): bad.append(f'{m.group(1)} -> {t} not executable')
    r = subprocess.run([os.path.join(H, 'bin', 'llm'), 'help'], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, 'llm help failed: ' + r.stderr[-200:]
    assert not bad, '; '.join(bad)
    return f'{n} subcommands resolve; llm help ok'
def c_one_entry():
    s = rd(os.path.join(H, 'bin', 'llm')); lines = [l for l in s.split('\n') if re.match(r'\s*(ask|chat|deep)\)', l)]
    assert len(lines) == 3 and all('rag/chat.py' in l for l in lines), 'ask/chat/deep must all exec rag/chat.py: ' + ' | '.join(l.strip()[:80] for l in lines)
    assert '--once --deep' in [l for l in lines if l.strip().startswith('deep)')][0], 'deep alias must be chat --once --deep'
    allowed = ('rag/core.py', 'rag/smol_server.py', 'rag/gt3.py', 'rag/scthinker_speedup.py', 'bin/smolbench', 'bin/llm-serve', 'rag/assembly_check.py', 'README.md')
    others = [rel(f) for f in live(('bin', 'rag')) if re.search(r'/completion', rd(f)) and rel(f) not in allowed]
    assert not others, 'other code calls the model directly: ' + ', '.join(others)
    return 'llm chat is the only entry; ask and deep are aliases into it'
def c_wrappers():
    bad = []
    for w in ('ab-ask', 'ab-chat', 'chat'):
        p = os.path.join(H, 'bin', w)
        if os.path.exists(p) and re.search(r'rag/ask\.py|gt3\.py deep', rd(p)): bad.append(w)
    assert not bad, 'scripts bypass chat: ' + ', '.join(bad)
    return 'ab-ask / ab-chat / bin/chat go through llm'

# 3. modules
MODS = ('llmconf', 'core', 'pipeline', 'chat', 'agent', 'tools', 'ponder', 'recall_store', 'retrieve', 'embsvc', 'gtformat', 'gt3', 'scthinker_speedup', 'doctor')
def c_compile():
    import py_compile
    bad = []
    for f in [f for f in live(('rag', 'tools', 'gt3', 'spectral')) if f.endswith('.py')]:
        try: py_compile.compile(f, cfile=os.path.join(tempfile.gettempdir(), 'llmcheck.pyc'), doraise=True)
        except Exception as e: bad.append(f'{rel(f)}: {str(e)[:80]}')
    for f in [f for f in live(('bin', 'rag')) if f.endswith('.sh') or rd(f).startswith(('#!/bin/bash', '#!/data/data/com.termux/files/usr/bin/bash'))]:
        r = subprocess.run(['bash', '-n', f], capture_output=True, text=True)
        if r.returncode: bad.append(f'{rel(f)}: {r.stderr.strip()[:80]}')
    assert not bad, '; '.join(bad)
    return 'all live .py compile, all bash scripts parse'
def c_imports():
    bad = []
    for m in MODS:
        try: importlib.import_module(m)
        except Exception as e: bad.append(f'{m}: {type(e).__name__} {str(e)[:80]}')
    assert not bad, '; '.join(bad)
    return f'{len(MODS)} modules import (smol_server compiled only: it loads torch)'

# 4. tools
WRITE_ARGS = {'clipboard': {'action': 'set', 'text': 'llm-check'}}   # args that make a tool change state
SAFE_RUN = {'calc': {'expr': '2+2'}, 'convert': {'value': '1', 'from_unit': 'km', 'to_unit': 'm'}}
def c_tools():
    import tools as T, agent
    files = sorted(f[:-3] for f in os.listdir(C.need('LLM_TOOLS_DIR')) if f.endswith('.py') and not f.startswith('_'))
    reg = T.registry(); bad = []
    names = {os.path.basename(m.__file__)[:-3]: n for n, m in reg.items()}
    for f in files:
        if f not in names: bad.append(f'{f}.py not registered')
    line = T.prompt_line()
    for n, m in reg.items():
        try: inspect.signature(m.run).bind(**{k: 'x' for k in m.ARGS})
        except TypeError as e: bad.append(f'{n}: run() does not take ARGS ({e})')
        if n not in line and n not in agent.TOOL_SYSTEM: bad.append(f'{n} missing from the agent tool prompt')
    ran = []
    for n, a in SAFE_RUN.items():
        if n in reg:
            r = T.call(n, a); ran.append(f'{n}={r[:20]!r}')
            if r.startswith(('Error', 'Refused')): bad.append(f'{n}: {r[:80]}')
    for n, m in reg.items():   # write tools: must refuse without confirmation (nothing written)
        if m.CONFIRM:
            os.environ.pop('DAP_YES', None)
            r = T.call(n, WRITE_ARGS.get(n) or {k: 'llm-check' for k in m.ARGS}, confirm=lambda d: False)
            if not r.startswith('Refused'): bad.append(f'{n}: ran without confirmation ({r[:60]})')
    if 'create_notes' in reg:   # dry run: plans the note, writes nothing
        r = reg['create_notes'].run(topic='llm-check', title='llm-check', body='assembly check dry run', definition='dry run', dry=True, user_text=True)
        ran.append('create_notes(dry)=' + repr(str(r)[:40]))
    if 'recall' in reg:
        r = T.call('recall', {'query': 'sleep'}); ran.append(f'recall={len(r)} chars')
    assert not bad, '; '.join(bad)
    return f'{len(reg)} tools registered = {len(files)} files; confirm tools refuse unconfirmed; ' + ', '.join(ran)

# 4b. fact check + typed edges (tools/_factcheck.py, tools/_edges.py, tools/fact_check.py, gtcli --link rel:id@conf): offline checks only
def c_factcheck():
    import importlib.util
    td = C.need('LLM_TOOLS_DIR'); mods = {}
    for n in ('_factcheck', '_edges'):
        sp = importlib.util.spec_from_file_location('chk' + n, os.path.join(td, n + '.py')); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); mods[n] = m
    F, E = mods['_factcheck'], mods['_edges']
    k = F.knobs(); ek = E.knobs(); bad = []
    if k['min_src'] < 2: bad.append('DAP_FC_MIN_SOURCES < 2')
    if F.domain('https://en.m.wikipedia.org/wiki/X') != 'wikipedia.org' or F.domain('https://www.bbc.co.uk/a') != 'bbc.co.uk': bad.append('domain()')
    d = 'Falconry is the hunting of wild animals in their natural state and habitat by means of a trained bird of prey.'
    got = [E.type_of(d, '', t)[0] for t in ('Hunting', 'Bird of prey', 'Falcon')]
    if got != ['is-a', 'depends-on', 'related']: bad.append(f'type_of falconry -> {got}')
    import tools as T
    r = T.route('fact check falconry is 4000 years old')
    if not r or r[0] != 'fact_check': bad.append(f'route fact check -> {r}')
    h = subprocess.run([sys.executable, os.path.join(H, 'gt3', 'gtcli.py'), 'new', '--help'], capture_output=True, text=True).stdout
    if '--meta' not in h or '@conf' not in h: bad.append('gtcli new lacks --meta / rel:id@conf')
    if not os.path.exists(ek['stats']):
        assert not bad, '; '.join(bad)
        return ('WARN', 'edge stats', f"{ek['stats']} missing (built on first create_notes; or python tools/_edges.py --build)")
    st = E.stats()['types']
    c1 = E.calibrate('related', 1.0, 1.0, 1.0)[0]; c0 = E.calibrate('related', 0.0, 0.4, 0.0)[0]
    if c1 >= 1.0 or c1 > ek['cap'] or c0 >= c1: bad.append(f'calibration related {c0}..{c1}')
    assert not bad, '; '.join(bad)
    return (f"min {k['min_src']} sources of {k['sources']}; type_of ok; route ok; gtcli conf/meta ok; edge stats {len(st)} types "
            f"(related n={st.get('related', {}).get('n')}), related conf range {c0}..{c1}")

# 5. pipeline wiring
def c_static_order():
    s = rd(os.path.join(HERE, 'pipeline.py')); t = s[s.index('    def turn('):s.index('    def summarize(')]
    keys = ["SP.begin('chat'", 'deep_request(msg)', 'self.T.route(msg)', "SP.lap('parse_route')", 'self.recall(msg)', "SP.lap('retrieval'", 'self.build(', "SP.lap('prompt_build')", 'agent.run_turn', 'ponder_stage(msg, [', "SP.lap('agent')", 'SP.end()']
    at, miss = 0, []
    for k in keys:   # each stage must appear after the previous one
        p = t.find(k, at)
        if p < 0: miss.append(k)
        else: at = p
    assert not miss, 'missing or out of order in Pipeline.turn: ' + ', '.join(miss)
    return 'Pipeline.turn: begin > deep? > route > recall > build > agent (inside Ponder) > end'
def c_pipeline():
    import pipeline as P, core, ponder
    steps, gens = [], []
    class FakeSP:
        def begin(self, *a, **k): steps.append('begin')
        def lap(self, s, **k): steps.append(s)
        def mark(self, s, *a, **k): steps.append('mark:' + s)
        def end(self): steps.append('end')
        def embed_ms(self): return 0
        def memo_recall(self, fn, q, **k): return fn(q, **k)
    real = (P.SP, core.run_llm_http, ponder.D)
    tmp = tempfile.mkdtemp()
    try:
        P.SP = FakeSP(); ponder.D = tmp
        def fake(prompt, n_predict=160, **k):
            gens.append(prompt); return 'ANSWER:\nstub answer', 0
        core.run_llm_http = fake
        p = P.Pipeline(confirm=lambda d: False)
        a = p.turn('What is apical dominance?')
        order = [s for s in steps if s in P.STAGES or s in ('begin', 'end')]
        assert a == 'stub answer', f'answer {a!r}'
        assert order == ['begin', 'parse_route', 'retrieval', 'prompt_build', 'agent', 'end'], f'normal turn order {order}'
        assert gens and gens[0].startswith(core.prefix_prompt()), 'prompt does not start with the cached prefix'
        assert '/no_think' not in gens[0] and '<think>' not in gens[0], 'Qwen3 bits in the prompt'
        assert os.path.exists(os.path.join(tmp, 'active_output')) and json.load(open(os.path.join(tmp, 'chat_state')))['last_task'], 'Ponder did not run'
        assert P.deep_request('/deep sleep + memory') == 'sleep + memory' and P.deep_request('what is deep sleep?') is None, 'deep wording'
        steps.clear(); gens.clear()
        d = P.deep_stage(['sleep', 'memory'], save=False, gen=lambda pr, n: (gens.append(pr), 'stub section')[1])
        dorder = [s for s in steps if s in P.STAGES]
        assert dorder == ['retrieval', 'prompt_build', 'ponder', 'deep'], f'deep order {dorder}'
        assert d.count('## ') == 4, 'deep did not expand 4 Ponder sections'
        assert json.load(open(os.path.join(tmp, 'chat_state'))).get('last_deep'), 'deep did not fold into chat_state'
        assert all('<|im_start|>' in g for g in gens), 'deep prompt format'
        return f'normal: {" > ".join(order[1:-1])} (Ponder 1 section); deep: considerations > {" > ".join(dorder)} ({len(gens)} stubbed model calls)'
    finally:
        P.SP, core.run_llm_http, ponder.D = real

# 6. model + template
def c_model():
    m = C.need('LLM_CHAT_MODEL'); bad = []
    if not os.path.isdir(m): bad.append(f'{m} missing')
    else:
        fs = os.listdir(m)
        if not any(f.endswith(('.safetensors', '.bin', '.pt')) for f in fs): bad.append('no weights in model dir')
        for f in ('config.json', 'tokenizer.json'):
            if f not in fs: bad.append(f'{f} missing')
    for k in ('LLM_EMB_MODEL', 'LLM_PY', 'LEXDAT'):
        if not os.path.exists(C.need(k)): bad.append(f'{k}={C.need(k)} missing')
    if not os.path.isdir(os.path.join(H, 'kb', 'v3')): bad.append('kb/v3 store missing')
    lines = rd(C.CONF).split('\n')
    act = [l for l in lines if l.startswith('LLM_CHAT_MODEL=')]
    if len(act) != 1: bad.append(f'{len(act)} active LLM_CHAT_MODEL lines')
    rb = os.path.join(H, 'models', 'LFM2.5-1.2B-Thinking-Q6_K.gguf')
    if not os.path.exists(rb) or not any(l.lstrip('#').startswith('LLM_CHAT_MODEL=') and 'models/LFM2.5-1.2B-Thinking-Q6_K.gguf}' in l for l in lines):
        bad.append('SmolLM2 int8k rollback (llm-model smol) not available')
    assert not bad, '; '.join(bad)
    return f'{os.path.basename(m)} + embedder + lexdat + kb/v3 exist; llm-model smol rollback ready'
def c_template():
    t = C.template(); m = C.need('LLM_CHAT_MODEL')
    mt = json.load(open(os.path.join(m, 'config.json'))).get('model_type')
    assert not t.startswith('unknown'), f'no template for model_type {mt}'
    assert C.need('LLM_TEMPLATE') == 'auto' or t == C.model_template(m), f'LLM_TEMPLATE={t} but the model is {C.model_template(m)}'
    srv = rd(os.path.join(HERE, 'smol_server.py'))
    if t == 'granite': assert 'start_of_role' in srv and "'granitemoe'" in srv, 'server lacks the ChatML -> Granite translation'
    import agent
    assert 'template' not in inspect.signature(agent.run_turn).parameters, 'agent.run_turn still takes a template'
    return f'model_type {mt} -> {t}' + (' (ChatML on the wire; smol_server translates to Granite roles)' if t == 'granite' else '')

# 7. SCThinker speedup hooks
def c_speedup():
    bad = []
    need = {'rag/pipeline.py': ["SP.begin('chat'", 'SP.lap(', 'SP.end()'], 'rag/core.py': ["SP.mark('llm_http'", 'import scthinker_speedup'],
            'rag/agent.py': ["SP.mark('tool_exec'"], 'rag/smol_server.py': ['scthinker_speedup', 'SP.observe_server('],
            'bin/llm-serve': ['scthinker_speedup.py" daemon', 'SPEEDUP_FLAGS_'], 'config.env': ['# >>> speedup flags', '# <<< speedup flags']}
    for f, keys in need.items():
        s = rd(os.path.join(H, f))
        bad += [f'{f}: {k}' for k in keys if k not in s]
    r = subprocess.run([C.need('LLM_PY'), os.path.join(HERE, 'scthinker_speedup.py'), 'selftest'], capture_output=True, text=True, timeout=120)
    if r.returncode or 'selftest ok' not in r.stdout: bad.append('selftest: ' + (r.stderr or r.stdout).strip()[-150:])
    assert not bad, 'missing hooks: ' + '; '.join(bad)
    return 'hooks in pipeline/core/agent/smol_server/llm-serve; flags block in config.env; selftest ok'

# 8. archived / Qwen-only refs, orphans
DEAD = [r'rag/ask\.py', r'\bimport ask\b', r'\bask\.(?:run_llm|chat_prompt|build_context|cache_system|load_graph|retrieve_keyword)', r'rag/ask\b',
        r'pre-supercharge', r'~/llm/archive|LLM_HOME/archive|(?<![\w-])archive/', r'\btrie\.py\b', r'\bimport trie\b', r'llama-completion',
        r'DAP_STORE', r'qwen3|Qwen3', r'kb/speedup/[^ ]*\.env', r'SmallThinker-4BA0\.6B-int', r'gt3\.py deep']
OK_REFS = {'rag/smol_server.py', 'rag/assembly_check.py', 'rag/recall_store.py'}
def c_dead_refs():
    hits = []
    for fp in live():
        r = rel(fp)
        if r in OK_REFS: continue
        for i, l in enumerate(rd(fp).split('\n')):
            for pat in DEAD:
                if re.search(pat, l): hits.append(f'{r}:{i + 1} [{pat}]'); break
    if os.path.isdir(os.path.join(H, 'archive')): hits.append('~/llm/archive still on the phone (the archive lives on the box)')
    assert not hits, f'{len(hits)} refs: ' + ', '.join(hits[:30])
    return 'no live file references archived or Qwen-only code (smol_server Qwen strip is server-internal)'
def c_orphans():
    fs = [f for f in live(('bin', 'rag')) if not f.endswith('.md')]
    texts = {f: rd(f) for f in live()}
    orphan = []
    for f in fs:
        b = os.path.basename(f); stem = b[:-3] if b.endswith('.py') else b
        if b in ('llm', 'assembly_check.py'): continue
        pat = re.compile(r'(?<![\w-])' + re.escape(stem) + r'(?![\w-])')
        if not any(pat.search(t) for g, t in texts.items() if g != f): orphan.append(rel(f))
    if orphan: return ('WARN', 'orphans (not referenced by any other live file)', ', '.join(orphan))
    return 'every bin/ and rag/ file is referenced'

# 9. server
def c_server():
    url = C.need('LLM_CHAT_URL').rstrip('/') + '/props'
    try: p = json.load(urllib.request.urlopen(url, timeout=10))
    except Exception as e: return ('WARN', 'server', f'chat server not answering /props ({type(e).__name__}); llm serve start-chat')
    assert p.get('model') == os.path.basename(C.need('LLM_CHAT_MODEL').rstrip('/')), f"server runs {p.get('model')}, config says {os.path.basename(C.need('LLM_CHAT_MODEL'))}"
    return f"/props ok: {p.get('model')} n_ctx {p.get('n_ctx')} i8k_attention {p.get('i8k_attention')} fused {p.get('fused')} prefetch {p.get('prefetch')} prompt_cache {p.get('prompt_cache')}"

def main():
    a = sys.argv[1:]
    print(f'llm-check {time.strftime("%Y-%m-%d %H:%M %Z")} ({rel(C.CONF)}, model {os.path.basename(C.need("LLM_CHAT_MODEL"))})')
    for n, f in [('config: required keys', c_config_keys), ('config: one source', c_config_single), ('config: no hardcoded values', c_config_hardcoded),
                 ('entry: bin/llm subcommands', c_llm_subcommands), ('entry: one entry point', c_one_entry), ('entry: scripts', c_wrappers),
                 ('modules: compile', c_compile), ('modules: import', c_imports), ('tools', c_tools), ('tools: fact check + edges', c_factcheck),
                 ('pipeline: stage order (static)', c_static_order), ('pipeline: stub run', c_pipeline),
                 ('model files', c_model), ('template', c_template), ('speedup hooks', c_speedup),
                 ('no archived/Qwen refs', c_dead_refs), ('orphans', c_orphans)] + ([] if '--no-server' in a else [('server', c_server)]):
        check(n, f)
    if '--smoke' in a and a.index('--smoke') + 1 < len(a):
        q = a[a.index('--smoke') + 1]; t = time.time()
        r = subprocess.run([os.path.join(H, 'bin', 'llm'), 'chat', '--once', q], capture_output=True, text=True, timeout=900)
        ok = r.returncode == 0 and r.stdout.strip() and 'turn failed' not in r.stdout
        last = r.stderr.strip().splitlines()[-1][:120] if r.stderr.strip() else ''
        out('PASS' if ok else 'FAIL', 'smoke turn', f'{time.time() - t:.0f} s: {r.stdout.strip()[:200]!r} {last}')
    print(f"summary: {R['PASS']} pass, {R['WARN']} warn, {R['FAIL']} fail")
    sys.exit(1 if R['FAIL'] else 0)

if __name__ == '__main__':
    main()
