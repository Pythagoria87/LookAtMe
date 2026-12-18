#!/usr/bin/env python3
"""RSI step 1: local Qwen proposes ONE small change to spectral_filter.py.

  python rsi_loop.py            propose, print, log (spectral_filter.py untouched)
  python rsi_loop.py --apply    also write a candidate copy, parse it, import-check it (haar_lowpass_1d on small arrays)
  python rsi_loop.py --keep     promote the candidate (previous version backed up with a timestamp)

Proposal format (strict, short):
  PARAM: name=value        set a default of haar_lowpass_1d (e.g. strength)
  REPLACE: <old line>      followed by WITH: <new line(s)>   exact single-line replacement
Dedupe: the last 5 distinct earlier proposals are shown in the prompt ("Already tried, do not repeat:"); a proposal
that repeats ANY earlier one, or is a known no-op, is rejected up front (logged with `rejected` reason).
Last stdout line: RSI_RESULT: candidate | rejected: <why> | parse-fail | apply-fail: <why> | syntax-fail | proposal-only
Menu mode (--menu): a numbered list of 4-6 precomputed edits built from the current file (rsi_menu.py); Qwen answers
CHOICE: <n>. Options already chosen on this exact file (log event menu-choice) are left out; when none remain the
list is rebuilt from the current file.
Log: spectral/rsi_log.jsonl (timestamp, proposal, parsed, applied, import_check, rejected, kept).
RSI_RESULT also: menu-exhausted | rejected: no valid choice.
"""
import argparse, ast, json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.join(HERE, 'spectral_filter.py')
CAND = os.path.join(HERE, 'spectral_filter.candidate.py')
LOG = os.path.join(HERE, 'rsi_log.jsonl')
sys.path.insert(0, os.path.expanduser('~/llm/rag'))
try:
    import llmconf  # noqa: F401  (loads ~/llm/config.env)
except ImportError:
    pass
MODEL = os.environ.get('LLM_CHAT_MODEL', '')   # from config.env (llmconf)
CHAT_URL = os.environ.get('LLM_CHAT_URL', 'http://127.0.0.1:8080')
N_PREDICT, SEED, TEMP = 200, 42, 0.2

SYSTEM = ("You improve a small NumPy function. Propose exactly ONE small change: a parameter default, a comment, "
          "or a tiny code tweak. Goal: the output should denoise a signal (low squared error against the clean signal) and keep "
          "the same length as the input. Use exactly one of these two formats and nothing else:\n"
          "PARAM: name=value\n"
          "or\n"
          "REPLACE: <one existing line copied exactly>\nWITH: <replacement line or lines>")

def server_up():
    try:
        urllib.request.urlopen(CHAT_URL + '/health', timeout=0.5); return True
    except Exception:
        return False

def norm(s):
    return re.sub(r'\s+', ' ', (s or '').replace('[end of text]', '')).strip()

def prop_key(p):
    return f'param {p[1]}={p[2].strip()}' if p[0] == 'param' else f'replace {norm(p[1])} => {norm(p[2])}'

def history():
    """[(one-line text, key or None)] distinct earlier proposals from the log, oldest first."""
    out, seen = [], set()
    if os.path.exists(LOG):
        for line in open(LOG):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            t = norm(rec.get('proposal'))
            if not t:
                continue
            p = parse(rec['proposal'])
            key = prop_key(p) if p[0] else None
            if (key or t) in seen:
                continue
            seen.add(key or t)
            if p[0] == 'param':
                t = f'set {p[1]} = {p[2].strip()}'
            elif p[0] == 'replace':
                t = f'change `{norm(p[1])}` to `{norm(p[2])}`'
            out.append((t, key))
    return out

KNOWN_DEFAULT_KW = r"order\s*=\s*['\"]C['\"]|copy\s*=\s*None|subok\s*=\s*False|like\s*=\s*None"

def noop_reason(src, p):
    if p[0] == 'param':
        m = re.search(r'def haar_lowpass_1d\([^)]*?\b' + re.escape(p[1]) + r'\s*=\s*([^,)\n]+)', src)
        if m:
            try:
                if float(m.group(1)) == float(p[2]):
                    return 'no-op: parameter already has that value'
            except ValueError:
                pass
        return None
    o, n = norm(p[1]), norm(p[2])
    squash = lambda t: re.sub(r'\s+', '', t)
    if squash(o) == squash(n):
        return 'no-op: REPLACE equals WITH'
    if squash(re.sub(r',\s*(?:' + KNOWN_DEFAULT_KW + r')(?=\s*[,)])', '', n)) == squash(o):
        return 'no-op: only adds a default argument'
    return None

def prompt_for(src, tried=()):
    seen = ''.join(f"- {t[:150]}\n" for t in tried)
    seen = f"Already tried, do not repeat:\n{seen}" if seen else ''
    user = f"Current file spectral_filter.py:\n```python\n{src}```\n{seen}Propose one small improvement. /no_think"
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")

def clean(out):
    out = re.sub(r'<think>.*?</think>', '', out, flags=re.S)
    for junk in ('<|im_end|>', '[end of text]'):
        out = out.replace(junk, '')
    return out.strip()

def generate(prompt, seed=SEED):
    body = {'prompt': prompt, 'n_predict': N_PREDICT, 'seed': seed, 'temperature': TEMP, 'top_k': 20,
            'top_p': 0.9, 'stop': ['<|im_end|>']}
    if server_up():
        req = urllib.request.Request(CHAT_URL + '/completion', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=600) as r:
            return clean(json.loads(r.read())['content']), 'http'
    raise SystemExit('rsi_loop: chat server is down; start it with llm serve start-chat (the GGUF spawn path was retired 2026-12-16)')

def parse(text):
    """-> ('param', name, value) | ('replace', old, new) | (None, reason)"""
    text = re.sub(r'```[a-z]*\n?|```', '', text).strip()
    m = re.search(r'PARAM:\s*([A-Za-z_]\w*)\s*=\s*([^\n]+)', text)
    if m:
        return ('param', m.group(1), m.group(2).strip())
    m = re.search(r'REPLACE:[ \t]*(.*?)(?:\n\s*|[ \t]+)WITH:[ \t]*\n?(.*)', text, re.S)  # WITH: may follow on the same line
    if m and m.group(1).strip() and m.group(2).strip():
        return ('replace', m.group(1).rstrip(), m.group(2).strip('\n'))
    return (None, 'no PARAM:/REPLACE: block')

def make_candidate(src, prop):
    if prop[0] == 'param':
        _, name, val = prop
        pat = re.compile(r'(def haar_lowpass_1d\([^)]*?\b' + re.escape(name) + r'\s*=\s*)([^,)\n]+)')
        if not pat.search(src):
            return None, f'no default parameter named {name}'
        return pat.sub(lambda m: m.group(1) + val, src, count=1), 'ok'
    _, old, new = prop
    lines = src.split('\n')
    idx = [i for i, l in enumerate(lines) if l.strip() == old.strip()]
    if len(idx) != 1:
        return None, f'REPLACE line matched {len(idx)} times'
    i = idx[0]
    indent = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
    new_lines = [l if l.startswith((' ', '\t')) or not l.strip() else indent + l for l in new.split('\n')]
    lines[i:i + 1] = new_lines
    return '\n'.join(lines), 'ok'

CHECK = ("import importlib.util, numpy as np, sys\n"
         "s = importlib.util.spec_from_file_location('cand', sys.argv[1]); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)\n"
         "for x in (np.arange(8, dtype=np.float32), np.arange(7, dtype=np.float32), np.arange(12, dtype=np.float32).reshape(3, 4)):\n"
         "    y = m.haar_lowpass_1d(x)\n"
         "    assert y.shape[:-1] == x.shape[:-1] and y.shape[-1] in (x.shape[-1], x.shape[-1] + x.shape[-1] % 2), (y.shape, x.shape)\n"
         "    assert np.isfinite(y).all()\n"
         "print('ok')\n")

def check(path):
    """import + haar_lowpass_1d on small arrays (even, odd, 2-D; odd length may grow by 1: the filter edge-pads) -> (ok, message)"""
    r = subprocess.run([sys.executable, '-c', CHECK, path], capture_output=True, text=True, timeout=120)
    if r.returncode == 0:
        return True, 'import+run ok'
    if "No module named 'numpy'" in r.stderr:
        return False, 'numpy not importable in this Python'
    return False, (r.stderr.strip().splitlines() or ['?'])[-1][:160]

def log(rec):
    with open(LOG, 'a') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')

MENU_SYSTEM = ("You choose ONE improvement for a small NumPy filter function from a numbered menu. "
               "Goal: the output should denoise a signal (low squared error against the clean signal) and keep the same length as the input. "
               "Answer with exactly: CHOICE: <number>   (optionally a one-line reason after it).")

def menu_main(a):
    import rsi_menu as M
    t0 = time.perf_counter()
    src = open(TARGET).read()
    if (a.apply or a.keep) and os.path.exists(CAND):
        os.unlink(CAND)
    options, base = M.build(src, LOG)
    rec = {'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'mode': 'menu', 'base_sha': base, 'applied': False, 'kept': False}
    if not options:
        print('menu: no untried options left for the current file'); print('RSI_RESULT: menu-exhausted')
        rec['rejected'] = 'menu exhausted'; log(rec); return
    menu_txt = M.render(options)
    print('--- menu ---\n' + menu_txt + '\n---')
    user = f"Current file spectral_filter.py:\n```python\n{src}```\nMenu of possible edits:\n{menu_txt}\nWhich one do you choose? Answer CHOICE: <number>. /no_think"
    prompt = (f"<|im_start|>system\n{MENU_SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
              f"<|im_start|>assistant\n<think>\n\n</think>\n\n")
    text, via = generate(prompt, seed=SEED + len(M.tried_ids(LOG, base)))
    t_gen = time.perf_counter() - t0
    print(f'--- answer ({via}, {t_gen:.1f} s) ---\n{text.strip()}\n---')
    rec.update(proposal=text.strip(), gen_s=round(t_gen, 1))
    k = M.parse_choice(text, len(options))
    if k is None:
        print('choice: FAILED - no valid number in range'); rec['rejected'] = 'no valid choice'; log(rec)
        print('RSI_RESULT: rejected: no valid choice'); return
    oid, desc, prop = options[k - 1]
    print(f'choice: {k} = {oid}: {desc}')
    rec.update(option_id=oid, choice=k, event='menu-choice')
    result = 'proposal-only'
    if a.apply or a.keep:
        cand, why = M.apply_option(src, prop, make_candidate)
        if cand is None:
            print('apply: FAILED -', why); result = f'apply-fail: {why}'
        else:
            try:
                ast.parse(cand); syntax = 'ok'
            except SyntaxError as e:
                syntax = f'SyntaxError: {e.msg} line {e.lineno}'
            open(CAND, 'w').write(cand)
            if a.no_check and syntax == 'ok':
                msg = 'not checked on phone (--no-check)'
            else:
                msg = (check(CAND) if syntax == 'ok' else (False, syntax))[1]
            rec.update(applied=True, import_check=msg)
            print(f'candidate: {CAND}\nsyntax: {syntax}\nimport check: {msg}')
            result = 'candidate' if syntax == 'ok' else 'syntax-fail'
            subprocess.run(['diff', '-u', TARGET, CAND])
    log(rec)
    print('RSI_RESULT:', result)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--apply', action='store_true', help='write candidate + checks (does not touch spectral_filter.py)')
    ap.add_argument('--keep', action='store_true', help='implies --apply; promote candidate, backup previous')
    ap.add_argument('--no-check', action='store_true', help='skip the import/run check (phone has no usable numpy; the box checks)')
    ap.add_argument('--menu', action='store_true', help='menu mode: Qwen picks one option from a numbered list (default for rsi run)')
    ap.add_argument('--free', action='store_true', help='free-form proposal mode (REPLACE/WITH or PARAM)')
    a = ap.parse_args()
    if a.menu:
        return menu_main(a)
    t0 = time.perf_counter()
    src = open(TARGET).read()
    if (a.apply or a.keep) and os.path.exists(CAND):
        os.unlink(CAND)  # never leave a stale candidate behind
    hist = history()
    text, via = generate(prompt_for(src, [t for t, _ in hist[-5:]]), seed=SEED + len(hist))
    t_gen = time.perf_counter() - t0
    print(f'--- proposal ({via}, {t_gen:.1f} s) ---\n{text.strip()}\n---')
    prop = parse(text)
    rec = {'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'proposal': text.strip(), 'parsed': prop[0] is not None,
           'applied': False, 'import_check': None, 'kept': False, 'gen_s': round(t_gen, 1)}
    result = 'proposal-only'
    why = None
    if prop[0] is not None:
        if prop_key(prop) in {k for _, k in hist if k}:
            why = 'repeats an earlier proposal'
        else:
            why = noop_reason(src, prop)
    if prop[0] is None:
        print('parse: FAILED -', prop[1]); result = 'parse-fail'
    elif why:
        print('parse: ok', prop[:3]); print('rejected:', why)
        rec['rejected'] = why; result = f'rejected: {why}'
    else:
        print('parse: ok', prop[:3])
        if a.apply or a.keep:
            cand, why = make_candidate(src, prop)
            if cand is None:
                print('apply: FAILED -', why); rec['import_check'] = why; result = f'apply-fail: {why}'
            else:
                try:
                    ast.parse(cand); syntax = 'ok'
                except SyntaxError as e:
                    syntax = f'SyntaxError: {e.msg} line {e.lineno}'
                open(CAND, 'w').write(cand)
                if a.no_check and syntax == 'ok':
                    ok, msg = False, 'not checked on phone (--no-check)'
                else:
                    ok, msg = check(CAND) if syntax == 'ok' else (False, syntax)
                rec.update(applied=True, import_check=msg)
                print(f'candidate: {CAND}\nsyntax: {syntax}\nimport check: {msg}')
                result = 'candidate' if syntax == 'ok' else 'syntax-fail'
                subprocess.run(['diff', '-u', TARGET, CAND])
                if a.keep and ok:
                    bak = TARGET + time.strftime('.bak-%Y%m%d-%H%M%S')
                    os.replace(TARGET, bak); os.replace(CAND, TARGET)
                    rec['kept'] = True
                    print(f'kept: promoted candidate; previous saved as {bak}')
                elif a.keep:
                    print('keep refused: candidate failed checks')
                else:
                    print('not kept (rollback = discard candidate)')
    log(rec)
    print('RSI_RESULT:', result)

if __name__ == '__main__':
    main()
