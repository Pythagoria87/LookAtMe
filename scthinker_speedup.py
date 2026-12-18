#!/usr/bin/env python3
"""SCThinker speedup for dap (Douglas's spec, 2026-12-16): observe -> rank -> learn -> gate -> apply -> demote.

Observe: rag/pipeline.py (parse_route, retrieval, prompt_build, agent, ponder, deep, llm_http, tool_exec, total) and rag/smol_server.py
(tokenize, prefill_dense, expert_prefill, gen_dense, expert_gen) append one JSON line per request to logs/speedup-steps.jsonl;
every step carries MemAvailable (free_mb) read when it was measured.
Catalog: kb/speedup/catalog.db (SQLite). Active state: kb/speedup/active.json -> the SPEEDUP_FLAGS_<model> line in config.env (the one config source; bin/llm-serve applies it).
Rules: never shrink the context window; accuracy equal to or better than the records; speed compared only inside one 250 MB
free-RAM bucket; a pass is universal (all buckets); 5 fails in total (all buckets) demote it and restore the original.
Kill switch: SPEEDUP=0 in the environment, or llm-speedup off (creates kb/speedup/OFF).
CLI: llm-speedup status|rank|variants|enable ID|disable ID|rollback ID|all|off|on|add-file TARGET CANDIDATE [STEP]|run-once [--dry-run]|daemon|selftest
"""
import atexit, hashlib, json, os, pickle, py_compile, shutil, sqlite3, statistics, subprocess, sys, time, urllib.request

LLM = os.environ.get('LLM_HOME') or os.path.expanduser('~/llm')
D = os.environ.get('SPEEDUP_DIR') or os.path.join(LLM, 'kb', 'speedup')
CONF = os.environ.get('LLM_CONFIG') or os.path.join(LLM, 'config.env')
DB = os.path.join(D, 'catalog.db'); ACTIVE = os.path.join(D, 'active.json'); OFF = os.path.join(D, 'OFF')
STEPS = os.environ.get('SPEEDUP_STEPS') or os.path.join(LLM, 'logs', 'speedup-steps.jsonl')
PIDF = os.path.join(LLM, 'run', 'speedup.pid')
CHAT_URL = os.environ['LLM_CHAT_URL'].rstrip('/')   # config.env (llm-serve / bin/llm-speedup / llmconf load it)
BUCKET_MB = 250; DEMOTE_FAILS = 5
CFG = dict(idle_s=900, min_free_mb=900, test_every_s=3600, loop_s=300, window=5, noise=0.05, rank_requests=50, probe_ngen=32)
for _k in CFG:
    _v = os.environ.get('SPEEDUP_' + _k.upper())
    if _v: CFG[_k] = type(CFG[_k])(_v)
VARIANT_KEYS = ('LLM_FUSED', 'LLM_PREFETCH')            # server env flags a variant may set (config.env SPEEDUP_FLAGS_<model>)
CTX_KEYS = ('LLM_CHAT_CTX', 'LLM_CTX')                  # hard rule: never lowered
LEAF = ('parse_route', 'retrieval', 'prompt_build', 'tool_exec', 'tokenize', 'prefill_dense', 'expert_prefill', 'gen_dense', 'expert_gen')
RECORDS = {'general': (28, 30), 'cannabis': (32, 32), 'personal': (10, 10), 'paraphrase': (6, 10), 'tools': (2, 2), 'bpb': (0.9334, 0)}
_EXP = [('fused', 'env', {'LLM_FUSED': '1'}), ('prefetch-pread', 'env', {'LLM_PREFETCH': 'pread'}), ('prefetch-madvise', 'env', {'LLM_PREFETCH': 'madvise'})]
POOL = {'expert_gen': _EXP, 'expert_prefill': _EXP, 'retrieval': [('retcache', 'client', {'retcache': True})]}
PROBES = ['<|im_start|>user\n' + ' '.join(('terpenes cannabis economics plant chemistry memory river stone light ' * 30).split()[:180]) + '<|im_end|>\n<|im_start|>assistant\n',
          '<|im_start|>user\nIn which city was Galileo born? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n']

# ---------- shared helpers ----------
def enabled(): return os.environ.get('SPEEDUP', '1') != '0' and not os.path.exists(OFF)
def free_mb():
    try:
        with open('/proc/meminfo') as f:
            for l in f:
                if l.startswith('MemAvailable:'): return int(l.split()[1]) // 1024
    except OSError: pass
    return -1
def bucket(mb):
    if mb is None or mb < 0: return 'unknown'
    b = int(mb) // BUCKET_MB * BUCKET_MB; return f'{b}-{b + BUCKET_MB - 1}'
def model_name(): return os.path.basename((os.environ.get('LLM_CHAT_MODEL') or 'unknown').rstrip('/'))
def load_active():
    try:
        with open(ACTIVE) as f: return json.load(f)
    except (OSError, ValueError): return {}
def active_for(model=None):
    a = load_active().get(model or model_name()) or {}
    return {'env': dict(a.get('env') or {}), 'client': list(a.get('client') or []), 'files': list(a.get('files') or [])}
def tag_from(env, files=()):
    t = ','.join(f'{k}={v}' for k, v in sorted(env.items()) if v not in ('', '0')) + ''.join('+' + f for f in sorted(files))
    return t or 'base'
def config_tag(side='server', model=None):
    a = active_for(model)
    if side == 'server': return tag_from({k: os.environ[k] for k in VARIANT_KEYS if k in os.environ}, a['files'])
    forced = [x for x in (os.environ.get('SPEEDUP_FORCE_CLIENT') or '').split(',') if x]
    return ','.join(sorted(set(a['client'] + forced))) or 'base'
def client_on(name, model=None):
    return enabled() and (name in active_for(model)['client'] or name in (os.environ.get('SPEEDUP_FORCE_CLIENT') or '').split(','))

# ---------- observe (called from ask.py / agent.py / smol_server.py; never raises) ----------
_R = None
def begin(kind, question=None):
    global _R
    if _R is not None or not enabled(): return
    t = time.perf_counter()
    _R = {'ts': round(time.time(), 3), 'kind': kind, 'model': model_name(), 'config': config_tag('client'), 'q': (question or '')[:300], 'steps': [], 't0': t, 'lap': t}
    atexit.register(end)
def mark(step, ms, **extra):
    if _R is not None: _R['steps'].append(dict(step=step, ms=round(ms, 2), free_mb=free_mb(), **extra))
def lap(step, **extra):
    if _R is None: return
    t = time.perf_counter(); mark(step, (t - _R['lap']) * 1000, **extra); _R['lap'] = t
def embed_ms():
    r = sys.modules.get('retrieve'); tm = getattr(r, 'timing', None) or {}
    return round(float(tm.get('embed_ms') or 0), 1)
def end():
    global _R
    r, _R = _R, None
    if not r: return
    r['steps'].append({'step': 'total', 'ms': round((time.perf_counter() - r.pop('t0')) * 1000, 2), 'free_mb': free_mb()}); r.pop('lap', None)
    _append(r)
def _append(obj):
    try:
        os.makedirs(os.path.dirname(STEPS), exist_ok=True)
        with open(STEPS, 'a') as f: f.write(json.dumps(obj, separators=(',', ':')) + '\n')
    except Exception: pass
def observe_server(model, tok_ms, prompt_ms, xp_ms, gen_ms, xg_ms, prompt_n, cache_n, predicted_n, n_ctx):
    try:
        if not enabled(): return
        fm = free_mb(); s = lambda n, ms: {'step': n, 'ms': round(max(ms, 0.0), 2), 'free_mb': fm}
        _append({'ts': round(time.time(), 3), 'kind': 'server', 'model': model, 'config': config_tag('server', model), 'prompt_n': prompt_n, 'cache_n': cache_n,
                 'predicted_n': predicted_n, 'n_ctx': n_ctx, 'steps': [s('tokenize', tok_ms), s('prefill_dense', prompt_ms - xp_ms), s('expert_prefill', xp_ms),
                                                                     s('gen_dense', gen_ms - xg_ms), s('expert_gen', xg_ms)]})
    except Exception: pass

# ---------- learned client variant: retrieval cache for recurring questions (exact: keyed on the KB files' mtime/size and the code) ----------
def _kb_sig():
    kb = os.path.join(LLM, 'kb'); nd = os.environ['GT_NOTES_DB']
    ps = [nd, nd + '-wal', os.environ['LEXDAT_DAT'], os.environ['GT_KB'],
          os.environ['LLM_SNIPPETS'], os.environ['GT_V3']] + [os.path.join(LLM, 'rag', f) for f in ('recall_store.py', 'retrieve.py', 'gt3.py', 'pipeline.py')]
    out = []
    for p in ps:
        try: st = os.stat(p); out.append((p, st.st_mtime_ns, st.st_size))
        except OSError: pass
    return out
def memo_recall(fn, question, **kw):
    if not client_on('retcache'): return fn(question, **kw)
    try:
        key = hashlib.sha1(json.dumps([question, {k: v for k, v in sorted(kw.items()) if not callable(v)}, _kb_sig()], default=str).encode()).hexdigest()
        p = os.path.join(D, 'retcache', key + '.pkl'); t = time.perf_counter()
        if os.path.exists(p):
            with open(p, 'rb') as f: r = pickle.load(f)
            mark('retcache_hit', (time.perf_counter() - t) * 1000); return r
    except Exception: p = None
    r = fn(question, **kw)
    if p:
        try:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + '.part', 'wb') as f: pickle.dump(r, f)
            os.replace(p + '.part', p)
        except Exception: pass
    return r

# ---------- catalog ----------
SCHEMA = """
create table if not exists requests(id integer primary key, ts real, kind text, model text, config text, q text, extra text);
create table if not exists samples(id integer primary key, ts real, kind text, model text, config text, step text, ms real, free_mb int, bucket text, req int);
create index if not exists samples_ix on samples(model, step, config, bucket);
create index if not exists samples_req on samples(req);
create table if not exists variants(model text, id text, kind text, step text, spec text, state text, fails int default 0, passes int default 0,
  base_config text, var_config text, activated_req int, created real, updated real, note text, primary key(model, id));
create table if not exists results(id integer primary key, ts real, model text, variant text, bucket text, verdict text, metric text, value real, record real, detail text);
create table if not exists probes(id integer primary key, ts real, model text, config text, bucket text, free_mb int, total_ms real, prompt_tps real, gen_tps real, out_hash text, n_ctx int);
create table if not exists accuracy(metric text primary key, value real, total real, updated real);
create table if not exists kv(k text primary key, v text);
"""
def db():
    os.makedirs(D, exist_ok=True); c = sqlite3.connect(DB, timeout=15); c.row_factory = sqlite3.Row; c.executescript(SCHEMA)
    if not c.execute('select 1 from accuracy limit 1').fetchone():
        c.executemany('insert into accuracy values(?,?,?,?)', [(m, v, t, time.time()) for m, (v, t) in RECORDS.items()])
    c.commit(); return c
def kv(c, k, d=None):
    r = c.execute('select v from kv where k=?', (k,)).fetchone(); return r[0] if r else d
def setkv(c, k, v): c.execute('insert or replace into kv values(?,?)', (k, str(v))); c.commit()
def log(*a): print(time.strftime('%Y-%m-%d %H:%M:%S'), *a, flush=True)

def ingest(c):
    off = int(kv(c, 'steps_offset', 0) or 0)
    try: size = os.path.getsize(STEPS)
    except OSError: return 0
    if size < off: off = 0
    n = 0
    with open(STEPS, 'rb') as f:
        f.seek(off)
        for line in f:
            if not line.endswith(b'\n'): break
            off += len(line)
            try: r = json.loads(line)
            except ValueError: continue
            ex = {k: r[k] for k in ('prompt_n', 'cache_n', 'predicted_n', 'n_ctx') if k in r}
            rid = c.execute('insert into requests(ts,kind,model,config,q,extra) values(?,?,?,?,?,?)',
                            (r.get('ts'), r.get('kind'), r.get('model'), r.get('config'), r.get('q'), json.dumps(ex) if ex else None)).lastrowid
            for s in r.get('steps', []):
                c.execute('insert into samples(ts,kind,model,config,step,ms,free_mb,bucket,req) values(?,?,?,?,?,?,?,?,?)',
                          (r.get('ts'), r.get('kind'), r.get('model'), r.get('config'), s.get('step'), s.get('ms'), s.get('free_mb', -1), bucket(s.get('free_mb', -1)), rid))
            n += 1
    c.execute('insert or replace into kv values(?,?)', ('steps_offset', str(off))); c.commit(); return n

def rank(c, model):
    """[(step, total_ms, n)] over the last rank_requests requests of each kind, biggest first."""
    ids = [r[0] for r in c.execute('select id from requests where model=? order by id desc limit ?', (model, CFG['rank_requests'] * 2))]
    if not ids: return []
    q = f"select step, sum(ms), count(*) from samples where req in ({','.join('?' * len(ids))}) and step in ({','.join('?' * len(LEAF))}) group by step order by 2 desc"
    return [tuple(r) for r in c.execute(q, ids + list(LEAF))]

def recurring_questions(c, model, n=10):
    rows = c.execute("select q, count(*) k from (select q from requests where kind in ('ask', 'chat') and q != '' order by id desc limit 300) group by q having k >= 2 order by k desc limit ?", (n,))
    return [r[0] for r in rows]

def variant(c, model, vid): return c.execute('select * from variants where model=? and id=?', (model, vid)).fetchone()
def add_variant(c, model, vid, kind, step, spec, note=''):
    if kind == 'env':
        for k in CTX_KEYS:
            if k in spec and int(spec[k]) < int(os.environ.get(k) or 4096): raise ValueError('refused: would shorten the context window')
    c.execute('insert or ignore into variants(model,id,kind,step,spec,state,created,updated,note) values(?,?,?,?,?,?,?,?,?)',
              (model, vid, kind, step, json.dumps(spec), 'candidate', time.time(), time.time(), note)); c.commit()

def learn(c, model, ranked):
    """Target the most expensive step that has something left to try; returns (step, variant row) or (step, None)."""
    act = active_for(model); first = ranked[0][0] if ranked else None
    for step, _ms, _n in ranked:
        for vid, kind, spec in POOL.get(step, []):
            if kind == 'client' and vid == 'retcache' and not recurring_questions(c, model): continue   # learn only from recurring patterns
            add_variant(c, model, vid, kind, step, spec, 'auto')
        rows = c.execute("select * from variants where model=? and state='candidate' and (step=? or step='any') order by created", (model, step)).fetchall()
        for v in rows:
            spec = json.loads(v['spec'])
            if v['kind'] == 'env' and any(k in act['env'] for k in spec): continue   # same flag already decided by an active variant
            return step, v
    return first, None

# ---------- verdicts (pure; used by the gate, the passive check and selftest) ----------
def speed_verdict(records, value, lower_is_better=True):
    if not records: return 'incomparable', None
    rec = statistics.median(records)
    ok = value <= rec if lower_is_better else value >= rec
    return ('pass' if ok else 'fail'), rec
def window_verdict(base, new, noise):
    if len(base) < 3 or not new: return 'incomparable', None
    rec = statistics.median(base)
    return ('fail' if statistics.median(new) > rec * (1 + noise) else 'pass'), rec

def record(c, model, vid, bkt, verdict, metric, value, rec, detail=''):
    c.execute('insert into results(ts,model,variant,bucket,verdict,metric,value,record,detail) values(?,?,?,?,?,?,?,?,?)',
              (time.time(), model, vid, bkt, verdict, metric, value, rec, detail))
    if verdict == 'fail': c.execute('update variants set fails=fails+1, updated=? where model=? and id=?', (time.time(), model, vid))
    if verdict == 'pass': c.execute('update variants set passes=passes+1, updated=? where model=? and id=?', (time.time(), model, vid))
    c.commit(); log(f'{model} {vid} [{bkt}] {verdict} {metric}={value} record={rec} {detail}')
    v = variant(c, model, vid)
    if v and v['fails'] >= DEMOTE_FAILS and v['state'] in ('candidate', 'active'): deactivate(c, model, vid, 'demoted', f'{v["fails"]} fails across all RAM buckets')

# ---------- apply / restore ----------
def write_active(model, a):
    allm = load_active(); allm[model] = a; os.makedirs(D, exist_ok=True)
    with open(ACTIVE + '.part', 'w') as f: json.dump(allm, f, indent=1)
    os.replace(ACTIVE + '.part', ACTIVE)
    write_flags(model, ' '.join(f'{k}={v}' for k, v in sorted(a['env'].items())))
def write_flags(model, flags):
    """Rewrite this model's line in the '# >>> speedup flags' block of config.env (the one config source; bin/llm-serve applies the
    active model's line before the chat server starts; an env var you set yourself wins)."""
    import re as _re
    key = 'SPEEDUP_FLAGS_' + _re.sub(r'[^A-Za-z0-9]', '_', model)
    line = key + '="${' + key + ':-' + flags + '}"'
    txt = open(CONF).read() if os.path.exists(CONF) else ''
    if '# >>> speedup flags' not in txt:
        txt = txt.rstrip('\n') + '\n\n# >>> speedup flags (written by rag/scthinker_speedup.py; one line per model)\n# <<< speedup flags\n'
    lines = [l for l in txt.split('\n') if not l.startswith(key + '=')]
    i = next(n for n, l in enumerate(lines) if l.startswith('# <<< speedup flags'))
    lines.insert(i, line)
    with open(CONF + '.part', 'w') as f: f.write('\n'.join(lines))
    os.replace(CONF + '.part', CONF)
def _backup(target, vid): return f'{target}.bak-speedup-{vid}'
def apply_file(spec, vid):
    b = _backup(spec['target'], vid)
    if not os.path.exists(b): shutil.copy2(spec['target'], b)
    shutil.copy2(spec['candidate'], spec['target'])
def restore_file(spec, vid):
    b = _backup(spec['target'], vid)
    if os.path.exists(b): shutil.copy2(b, spec['target'])
def activate(c, model, v, base_cfg, var_cfg):
    a = active_for(model); spec = json.loads(v['spec'])
    if v['kind'] == 'env': a['env'].update(spec)
    elif v['kind'] == 'client': a['client'] = sorted(set(a['client']) | {v['id']})
    elif v['kind'] == 'file': a['files'] = sorted(set(a['files']) | {v['id']}); apply_file(spec, v['id'])
    write_active(model, a)
    last = c.execute('select max(id) from requests').fetchone()[0] or 0
    c.execute("update variants set state='active', base_config=?, var_config=?, activated_req=?, updated=? where model=? and id=?",
              (base_cfg, var_cfg, last, time.time(), model, v['id'])); c.commit()
    log(f'{model} {v["id"]} ACTIVE (universal); original kept for rollback')
def deactivate(c, model, vid, state, why=''):
    v = variant(c, model, vid)
    if not v: raise SystemExit(f'no variant {vid} for {model}')
    a = active_for(model); spec = json.loads(v['spec'])
    if v['kind'] == 'env':
        for k in spec: a['env'].pop(k, None)
    elif v['kind'] == 'client': a['client'] = [x for x in a['client'] if x != vid]
    elif v['kind'] == 'file':
        a['files'] = [x for x in a['files'] if x != vid]; restore_file(spec, vid)
    write_active(model, a)
    c.execute('update variants set state=?, note=?, updated=? where model=? and id=?', (state, why, time.time(), model, vid))
    if v['kind'] in ('env', 'file') and v['state'] == 'active': setkv(c, 'restart_pending', model)
    c.commit(); log(f'{model} {vid} -> {state} {why}')

# ---------- server control (daemon only) ----------
def http(path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(CHAT_URL + path, data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.loads(r.read())
def _busy_procs():
    try:
        out = subprocess.run(['pgrep', '-af', r'rag/(ask|chat|eval-[a-z]+)\.py|smolbench|ab-chat|ab-ask|memprobe|llm-model'], capture_output=True, text=True, timeout=10).stdout
        return [l for l in out.splitlines() if 'scthinker_speedup' not in l and 'pgrep' not in l]
    except Exception: return []
def idle_state(need_server=True):
    p = None
    try: p = http('/props', timeout=5)
    except Exception:
        if need_server: return False, 'chat server down'
    if p is not None:
        sp = p.get('speedup')
        if sp is None: return False, 'server runs pre-speedup code (restart it)'
        now = time.time()
        if sp.get('busy'): return False, 'request in flight'
        if now - (sp.get('last_req') or 0) < CFG['idle_s'] or now - (sp.get('started') or now) < CFG['idle_s']: return False, 'not idle long enough'
    bp = _busy_procs()
    if bp: return False, 'busy: ' + bp[0][:80]
    fm = free_mb()
    if fm < CFG['min_free_mb']: return False, f'free RAM {fm} MB below {CFG["min_free_mb"]} MB'
    return True, p
def _clean_env(extra, test):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LLM_', 'GT_', 'DAP_', 'LEX', 'SPEEDUP'))}   # config.env decides model/ctx again
    env.update(extra)
    if test: env['SPEEDUP_TEST'] = '1'; env['LLM_WARM'] = '0'
    return env
def restart(extra=None, test=True):
    llm = os.path.join(LLM, 'bin', 'llm'); env = _clean_env(extra or {}, test)
    subprocess.run([llm, 'serve', 'stop-chat'], env=env, capture_output=True, timeout=180)
    return subprocess.run([llm, 'serve', 'start-chat'], env=env, capture_output=True, timeout=900).returncode == 0
def probe():
    fm0 = free_mb(); h = hashlib.sha1(); pms = gms = pn = gn = 0
    for p in PROBES:
        r = http('/completion', {'prompt': p, 'n_predict': CFG['probe_ngen'], 'temperature': 0, 'cache_prompt': False, 'stop': []})
        t = r['timings']; h.update((r.get('content') or '').encode()); pms += t['prompt_ms']; gms += t['predicted_ms']; pn += t['prompt_n']; gn += t['predicted_n']
    fm1 = free_mb(); props = http('/props', timeout=10)
    return dict(free_mb=fm0, bucket=bucket(fm0), stable=bucket(fm0) == bucket(fm1), total_ms=pms + gms, prompt_tps=pn / max(pms / 1000, 1e-9),
                gen_tps=gn / max(gms / 1000, 1e-9), out_hash=h.hexdigest(), n_ctx=props.get('n_ctx'), props=props)
def save_probe(c, model, cfg, x):
    c.execute('insert into probes(ts,model,config,bucket,free_mb,total_ms,prompt_tps,gen_tps,out_hash,n_ctx) values(?,?,?,?,?,?,?,?,?,?)',
              (time.time(), model, cfg, x['bucket'], x['free_mb'], x['total_ms'], x['prompt_tps'], x['gen_tps'], x['out_hash'], x['n_ctx'])); c.commit()

def gate_server(c, model, v, props):
    """env/file variant: baseline probe on the running server, restart with the variant, warm-up + measured probe, restore unless passed."""
    a = active_for(model); spec = json.loads(v['spec']); base_cfg = tag_from(a['env'], a['files'])
    if (props.get('speedup') or {}).get('config', 'base') != base_cfg: return log(f'skip {v["id"]}: server runs a manual config, not the catalog one')
    ctx0 = props.get('n_ctx') or 0; env, files = dict(a['env']), list(a['files'])
    if v['kind'] == 'env': env.update(spec)
    else:
        files.append(v['id'])
        try: py_compile.compile(spec['candidate'], doraise=True)
        except Exception as e: return record(c, model, v['id'], bucket(free_mb()), 'fail', 'compile', 0, None, str(e)[:120])
    var_cfg = tag_from(env, files); b = probe(); save_probe(c, model, base_cfg, b)
    verdict, detail, x = 'fail', '', None
    try:
        if v['kind'] == 'file': apply_file(spec, v['id'])
        if not restart(env, test=True): detail = 'server failed to start'
        else:
            pr = http('/props', timeout=10)
            if pr.get('model') != props.get('model'): verdict, detail = 'skip', 'model changed during the test'
            elif (pr.get('n_ctx') or 0) < ctx0: detail = f'context window shrank {ctx0} -> {pr.get("n_ctx")}'
            elif v['kind'] == 'env' and ('LLM_FUSED' in spec and not pr.get('fused') or 'LLM_PREFETCH' in spec and pr.get('prefetch') != spec['LLM_PREFETCH']):
                detail = 'flag not applicable to this model'
            else:
                probe(); x = probe(); save_probe(c, model, var_cfg, x)
                if not (b['stable'] and x['stable']) or x['bucket'] != b['bucket']: verdict, detail = 'incomparable', f'RAM bucket moved {b["bucket"]} -> {x["bucket"]}'
                elif x['out_hash'] != b['out_hash']: detail = 'greedy output differs from baseline (accuracy records need an exact match on the phone)'
                else:
                    recs = [r[0] for r in c.execute('select total_ms from probes where model=? and config=? and bucket=?', (model, base_cfg, x['bucket']))]
                    verdict, rec = speed_verdict(recs, x['total_ms']); detail = f'probe {x["total_ms"]:.0f} ms vs record {rec:.0f} ms'
    except Exception as e: detail = f'{type(e).__name__}: {e}'[:160]
    bk = x['bucket'] if x else b['bucket']
    if verdict == 'pass': activate(c, model, v, base_cfg, var_cfg)
    elif v['kind'] == 'file': restore_file(spec, v['id'])
    record(c, model, v['id'], bk, verdict, 'probe_total_ms', x['total_ms'] if x and verdict in ('pass', 'fail') else None, None, detail)
    restart({}, test=False)   # back to the catalog's active config (llm-serve applies config.env SPEEDUP_FLAGS_<model>), prefix warm-up on

def gate_retcache(c, model, v):
    qs = recurring_questions(c, model)
    if not qs: return log('retcache: no recurring questions yet')
    r = subprocess.run([sys.executable, os.path.abspath(__file__), 'shadow-retcache'] + qs, capture_output=True, text=True, timeout=1800)
    try: o = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception: return record(c, model, v['id'], bucket(free_mb()), 'fail', 'shadow', None, None, (r.stderr or r.stdout)[-160:])
    bk = bucket(o['free0'])
    if bk != bucket(o['free1']): return record(c, model, v['id'], bk, 'incomparable', 'retrieval_ms', None, None, 'RAM bucket moved')
    if not o['same']: return record(c, model, v['id'], bk, 'fail', 'retrieval_same', 0, 1, 'cached hits differ from fresh hits')
    verdict, rec = speed_verdict(o['fresh'], statistics.median(o['cached']))
    record(c, model, v['id'], bk, verdict, 'retrieval_ms', statistics.median(o['cached']), rec, f'{len(qs)} recurring questions, identical hits')
    if verdict == 'pass': activate(c, model, v, 'base', 'retcache')

def shadow_retcache(qs):
    os.environ['SPEEDUP_FORCE_CLIENT'] = 'retcache'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import recall_store as trie, retrieve
    hy = lambda q: retrieve.hybrid(q, k=max(1, retrieve.DEFAULT_K), min_rrf=retrieve.MIN_RRF, min_score=retrieve.MIN_SCORE)
    sig = lambda r: json.dumps([[n.get('alias'), round(float(n.get('score', n.get('rrf', 0)) or 0), 5)] for n, _ in r[0]] + [r[1]], default=str)
    f0 = free_mb(); fresh, cached, same = [], [], True
    for q in qs:
        kw = dict(k=max(1, trie.K), fallback=True, hybrid=lambda _q: hy(_q))
        t = time.perf_counter(); a = trie.smart_recall(q, **kw); fresh.append((time.perf_counter() - t) * 1000)
        memo_recall(trie.smart_recall, q, **kw)
        t = time.perf_counter(); b = memo_recall(trie.smart_recall, q, **kw); cached.append((time.perf_counter() - t) * 1000)
        same = same and sig(a) == sig(b)
    print(json.dumps({'fresh': fresh, 'cached': cached, 'same': same, 'free0': f0, 'free1': free_mb()}))

# ---------- passive check of active variants on real requests (demotion) ----------
def _per_req(c, model, cfg, metric, after):
    """{bucket: [values]} per request: gen ms/token (server) or retrieval ms (ask)."""
    out = {}
    if metric == 'gen_ms_per_tok':
        rows = c.execute("select r.id, r.extra, s.bucket, sum(s.ms) from requests r join samples s on s.req=r.id where r.kind='server' and r.model=? and r.config=? and r.id>? "
                         "and s.step in ('gen_dense','expert_gen') group by r.id", (model, cfg, after))
        for rid, ex, bk, ms in rows:
            n = (json.loads(ex) if ex else {}).get('predicted_n') or 0
            if n >= 8: out.setdefault(bk, []).append(ms / n)
    else:
        rows = c.execute("select s.bucket, s.ms from requests r join samples s on s.req=r.id where r.kind in ('ask', 'chat') and r.model=? and r.config=? and r.id>? and s.step='retrieval'", (model, cfg, after))
        for bk, ms in rows: out.setdefault(bk, []).append(ms)
    return out
def passive(c, model):
    for v in c.execute("select * from variants where model=? and state='active'", (model,)).fetchall():
        metric = 'retrieval_ms' if v['kind'] == 'client' else 'gen_ms_per_tok'
        seen = int(kv(c, f'passive:{model}:{v["id"]}', v['activated_req'] or 0) or 0)
        new = _per_req(c, model, v['var_config'], metric, seen); base = _per_req(c, model, v['base_config'], metric, 0)
        last = seen
        for bk, vals in new.items():
            if len(vals) < CFG['window']: continue
            verdict, rec = window_verdict(base.get(bk, []), vals, CFG['noise'])
            if verdict != 'incomparable': record(c, model, v['id'], bk, verdict, metric, round(statistics.median(vals), 2), round(rec, 2), f'{len(vals)} real requests')
            last = max(last, c.execute('select max(id) from requests').fetchone()[0] or 0)
        if last != seen: setkv(c, f'passive:{model}:{v["id"]}', last)

# ---------- daemon / cycle ----------
def cycle(dry=False):
    c = db(); n = ingest(c)
    if not enabled(): return f'off (ingested {n})'
    try: props = http('/props', timeout=5); model = os.path.basename((props.get('model') or model_name()).rstrip('/'))
    except Exception: props, model = None, model_name()
    passive(c, model)
    ok, st = idle_state(need_server=False)
    if kv(c, 'restart_pending') and ok and props is not None and not dry:
        setkv(c, 'restart_pending', ''); restart({}, test=False); return 'restarted to apply a demotion/rollback'
    ranked = rank(c, model); step, v = learn(c, model, ranked)
    if v is None: return f'target {step or "none"}: nothing left to try (ingested {n})'
    if dry: return f'target {step}: would test {v["id"]} ({v["kind"]}) when idle; idle={ok} {"" if ok else st}'
    if time.time() - float(kv(c, 'last_test', 0) or 0) < CFG['test_every_s']: return f'target {step}: next test of {v["id"]} after the test interval'
    if v['kind'] in ('env', 'file'):
        ok, st = idle_state(need_server=True)
        if not ok: return f'target {step}: waiting ({st})'
        setkv(c, 'last_test', time.time()); gate_server(c, model, v, st)
    else:
        if not ok: return f'target {step}: waiting ({st})'
        setkv(c, 'last_test', time.time()); gate_retcache(c, model, v)
    return f'tested {v["id"]}'
def daemon():
    try:
        with open(PIDF) as f: pid = int(f.read().strip())
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            if b'scthinker_speedup' in f.read() and pid != os.getpid(): return
    except (OSError, ValueError): pass
    os.makedirs(os.path.dirname(PIDF), exist_ok=True)
    with open(PIDF, 'w') as f: f.write(str(os.getpid()))
    log('speedup daemon started', CFG)
    last = ''
    while True:
        try:
            s = cycle()
            if s != last: log(s); last = s
        except Exception as e: log(f'cycle error {type(e).__name__}: {e}')
        time.sleep(CFG['loop_s'])

# ---------- CLI ----------
def status():
    c = db(); ingest(c); m = model_name()
    try: m = os.path.basename(http('/props', timeout=5).get('model', m).rstrip('/'))
    except Exception: pass
    fm = free_mb(); print(f'speedup: {"ON" if enabled() else "OFF (kill switch)"} | model {m} | free RAM {fm} MB, bucket {bucket(fm)} | catalog {DB}')
    a = active_for(m); print(f'active: env {a["env"] or "-"} | client {a["client"] or "-"} | files {a["files"] or "-"}')
    r = rank(c, m); tot = sum(x[1] for x in r) or 1
    print('time by step (recent): ' + (', '.join(f'{s} {ms / tot:.0%}' for s, ms, _ in r[:6]) or 'no requests yet'))
    for v in c.execute('select * from variants where model=? order by state, id', (m,)):
        fb = ', '.join(f'{b}:{k}' for b, k in c.execute("select bucket, count(*) from results where model=? and variant=? and verdict='fail' group by bucket", (m, v['id'])))
        print(f'  {v["id"]:<18} {v["kind"]:<6} {v["state"]:<9} passes {v["passes"]} fails {v["fails"]}/{DEMOTE_FAILS} {("[" + fb + "]") if fb else ""} {v["note"] or ""}'.rstrip())
    for x in c.execute('select * from results where model=? order by id desc limit 3', (m,)).fetchall():
        print(f'  last: {time.strftime("%m-%d %H:%M", time.localtime(x["ts"]))} {x["variant"]} [{x["bucket"]}] {x["verdict"]} {x["detail"] or ""}')
def selftest():
    import tempfile
    global D, DB, ACTIVE, OFF, STEPS, CONF
    t = tempfile.mkdtemp(); D = t; DB = t + '/c.db'; ACTIVE = t + '/a.json'; OFF = t + '/OFF'; STEPS = t + '/s.jsonl'; CONF = t + '/config.env'
    open(CONF, 'w').write('X="1"\n')
    os.environ['SPEEDUP'] = '1'
    observe_server('m', 2, 800, 500, 4000, 3200, 100, 0, 32, 4096)
    _append({'ts': 1, 'kind': 'ask', 'model': 'm', 'config': 'base', 'q': 'x', 'steps': [{'step': 'retrieval', 'ms': 300, 'free_mb': 1100}]})
    _append({'ts': 2, 'kind': 'ask', 'model': 'm', 'config': 'base', 'q': 'x', 'steps': [{'step': 'retrieval', 'ms': 310, 'free_mb': 1300}]})
    c = db(); assert ingest(c) == 3 and ingest(c) == 0
    r = rank(c, 'm'); assert r[0][0] == 'expert_gen', r
    step, v = learn(c, 'm', r); assert step == 'expert_gen' and v['id'] == 'fused', (step, v and v['id'])
    assert bucket(1100) == '1000-1249' and bucket(1249) == '1000-1249' and bucket(1250) == '1250-1499'
    assert speed_verdict([100, 110, 120], 110)[0] == 'pass' and speed_verdict([100, 110, 120], 111)[0] == 'fail' and speed_verdict([], 1)[0] == 'incomparable'
    assert window_verdict([10, 10, 10], [10.4] * 5, 0.05)[0] == 'pass' and window_verdict([10, 10, 10], [11] * 5, 0.05)[0] == 'fail'
    activate(c, 'm', v, 'base', 'LLM_FUSED=1'); assert active_for('m')['env'] == {'LLM_FUSED': '1'}
    assert 'SPEEDUP_FLAGS_m="${SPEEDUP_FLAGS_m:-LLM_FUSED=1}"' in open(CONF).read(), open(CONF).read()
    step, v2 = learn(c, 'm', r); assert v2['id'] == 'prefetch-pread', v2 and v2['id']
    for i in range(DEMOTE_FAILS): record(c, 'm', 'fused', ['1000-1249', '1250-1499'][i % 2], 'fail', 'x', 1, 0)
    assert variant(c, 'm', 'fused')['state'] == 'demoted' and active_for('m')['env'] == {}
    try: add_variant(c, 'm', 'ctx', 'env', 'any', {'LLM_CHAT_CTX': '2048'}); raise AssertionError('ctx shrink allowed')
    except ValueError: pass
    print('selftest ok:', t)
def main(argv):
    cmd = argv[0] if argv else 'status'
    if cmd == 'status': return status()
    if cmd == 'rank':
        c = db(); ingest(c)
        for s, ms, n in rank(c, model_name()): print(f'{s:<16} {ms:10.0f} ms  n={n}')
        return
    if cmd == 'variants':
        for v in db().execute('select * from variants order by model, id'): print(dict(v))
        return
    if cmd in ('off', 'on'):
        os.makedirs(D, exist_ok=True)
        if cmd == 'off':
            with open(OFF, 'w') as f: f.write('off\n')
            print('speedup OFF: hooks and the daemon stop acting; already-active changes stay until rollback all')
        else:
            if os.path.exists(OFF): os.replace(OFF, OFF + '.was')
            print('speedup ON')
        return
    if cmd == 'selftest': return selftest()
    if cmd == 'daemon': return daemon()
    if cmd == 'run-once': print(cycle(dry='--dry-run' in argv)); return
    if cmd == 'shadow-retcache': return shadow_retcache(argv[1:])
    c = db(); m = os.environ.get('SPEEDUP_MODEL') or model_name()
    if cmd == 'add-file':
        tgt, cand = os.path.abspath(argv[1]), os.path.abspath(argv[2]); step = argv[3] if len(argv) > 3 else 'any'
        with open(cand, 'rb') as f: vid = 'file-' + os.path.basename(tgt).split('.')[0] + '-' + hashlib.sha1(f.read()).hexdigest()[:6]
        add_variant(c, m, vid, 'file', step, {'target': tgt, 'candidate': cand}, 'queued by hand'); print(f'queued {vid} for {m}'); return
    if cmd == 'enable':
        v = variant(c, m, argv[1])
        if not v: raise SystemExit(f'no variant {argv[1]}')
        a = active_for(m); base = tag_from(a['env'], a['files']) if v['kind'] != 'client' else 'base'
        activate(c, m, v, base, '')
        a = active_for(m); c.execute('update variants set var_config=?, fails=0 where model=? and id=?',
                                     (tag_from(a['env'], a['files']) if v['kind'] != 'client' else 'retcache', m, v['id'])); c.commit()
        print(f'{argv[1]} active; restart the chat server to load it' if v['kind'] != 'client' else f'{argv[1]} active now'); return
    if cmd in ('disable', 'rollback'):
        ids = [r[0] for r in c.execute("select id from variants where model=? and state='active'", (m,))] if argv[1] == 'all' else [argv[1]]
        for vid in ids: deactivate(c, m, vid, 'disabled', f'{cmd} by hand')
        print(f'{cmd}: {", ".join(ids) or "nothing active"}; originals restored. Server flags/files take effect at the next chat restart (the daemon restarts it when idle)'); return
    raise SystemExit(__doc__)

if __name__ == '__main__':
    main(sys.argv[1:])
