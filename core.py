#!/usr/bin/env python3
"""core: the model-facing layer of dap's one pipeline (rag/pipeline.py): ChatML prompt builder, /completion on the resident chat
server (rag/smol_server.py), output cleanup, notes block, and the prompt-prefix cache (slot 0 warm-up/restore; 'core.py --warm',
run by bin/llm-serve). Settings come only from config.env via llmconf. (Split out of the old one-shot script, 2026-12-16.)"""
import os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llmconf as C
try:
    import scthinker_speedup as SP   # SCThinker speedup: per-step timings + learned variants (kill switch SPEEDUP=0)
except Exception:
    import types as _t
    SP = _t.SimpleNamespace(begin=lambda *a, **k: None, lap=lambda *a, **k: None, mark=lambda *a, **k: None, end=lambda *a, **k: None,
                            embed_ms=lambda: 0, memo_recall=lambda fn, q, **k: fn(q, **k))

def prompt(system, user, history=()):
    """ChatML prompt (the wire format for every supported model; smol_server.py maps it to Granite role markers).
    history: [(user, answer)] oldest first. With no history the text starts with prefix_prompt(), so the cached slot-0 prefix is reused."""
    p = f"<|im_start|>system\n{system}<|im_end|>\n"
    for u, a in history:
        p += f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\nANSWER:\n{a}<|im_end|>\n"
    return p + f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"

# stop strings: ChatML turn markers plus Granite's role markers (a Granite turn that runs on into a new role stops here)
STOPS = ['<|im_end|>', '<|im_start|>', '<|start_of_role|>', '<|end_of_text|>']

def chat_prompt(system, user, template=None):   # template kept for old callers; one wire format
    return prompt(system, user)

def ntok(s):
    return max(1, len(s.split()))

def build_context(hits, cap=None):
    cap = cap or C.knobs()['notes_tokens']
    lines, used = [], 0
    for n, rel in hits:
        line = f"{n.get('alias') or n['id']}: {(n.get('summary') or '').strip()}"
        if rel:
            line += f" (related: {', '.join(rel)})"
        t = ntok(line)
        if lines and used + t > cap:
            break
        if not lines and t > cap:
            words = line.split()
            line = ' '.join(words[:cap])
            t = ntok(line)
        lines.append(line)
        used += t
    return lines, used

CACHE_LAYOUT = os.environ.get('DAP_PROMPT_CACHE', '1') != '0'   # DAP_PROMPT_CACHE=0: old prompt layout + no cache_prompt

def cache_system():
    import agent
    return agent.TOOL_SYSTEM

def prefix_prompt():
    """The constant start of every pipeline prompt: system turn + the opening of the user turn. Used by the warm-up (slot 0)."""
    return f"<|im_start|>system\n{cache_system()}<|im_end|>\n<|im_start|>user\n"

SLOT_DIR = C.need('LLM_SLOT_DIR')

SLOT_FORMAT = 'v1'

PREFIX_TOKENS_MIN = 200  # floor for a valid restore; the real check is prefix_tokens() (the server tokenizes the current prefix)

def prefix_tokens():
    """Token count of prefix_prompt() as the running server tokenizes it (changes when tools change); PREFIX_TOKENS_MIN on failure."""
    try:
        import retrieve
        r = retrieve.http_json(retrieve.CHAT_URL.rstrip('/') + '/tokenize', {'content': prefix_prompt()}, timeout=30)
        return max(PREFIX_TOKENS_MIN, len(r.get('tokens') or []) - 1)
    except Exception:
        return PREFIX_TOKENS_MIN

def _sha(path, n=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read(n)); f.seek(max(0, os.path.getsize(path) - n)); h.update(f.read(n))
    h.update(str(os.path.getsize(path)).encode())
    return h.hexdigest()

def slot_key():
    """16-hex hash of the chat model (size + first/last 1 MB), the exact prefix text, and the server settings that shape the KV
    cache (ctx, threads, parallel 1, llama-server build). A changed model, prefix, ctx, threads or build gets a new name."""
    import hashlib, subprocess
    model = C.need('LLM_CHAT_MODEL')
    try:
        ver = (subprocess.run(['llama-server', '--version'], capture_output=True, text=True, timeout=10).stdout + subprocess.run(['llama-server', '--version'], capture_output=True, text=True, timeout=10).stderr).strip()
    except Exception:
        ver = '?'
    num = lambda v, d: (re.match(r'\s*(\d+)', str(v)) or re.match(r'(\d+)', d)).group(1)   # ignore stray text (inline comments)
    model = os.path.join(model, 'model.safetensors') if os.path.isdir(model) else model
    parts = [SLOT_FORMAT, _sha(model), prefix_prompt(), num(C.need('LLM_CHAT_CTX'), '4096'), num(C.need('LLM_THREADS'), '4'), 'parallel=1', ver]
    return hashlib.sha256('\x00'.join(parts).encode()).hexdigest()[:16]

def _slot_post(action, filename, timeout=600):
    import retrieve
    return retrieve.http_json(retrieve.CHAT_URL.rstrip('/') + f'/slots/0?action={action}', {'filename': filename}, timeout=timeout)

def warm_server():
    """Make slot 0 hold the constant system prefix. If a saved slot for this key (slot_key()) exists, restore it (POST /slots/0?action=restore);
    otherwise pre-fill it (1 generated token) and save it (action=save). Old slot files are deleted. A failed restore falls back to the warm-up.
    DAP_SLOT_SAVE=0: never read or write slot files (warm-up only). Never raises: a failure only means no warm prefix.
    One warm/restore at a time (file lock), so a background warm-up and a concurrent start cannot race."""
    import time, fcntl
    t0 = time.time()
    try:
        lock = open(os.path.join(SLOT_DIR if os.path.isdir(SLOT_DIR) else '/tmp', '.warm.lock'), 'w')
        fcntl.flock(lock, fcntl.LOCK_EX)
        save = os.environ.get('DAP_SLOT_SAVE', '1') != '0' and os.path.isdir(SLOT_DIR)
        fn = path = None
        if save:
            fn = f'prefix-{slot_key()}.bin'; path = os.path.join(SLOT_DIR, fn)
            if os.path.exists(path):
                try:
                    t1 = time.time()
                    r = _slot_post('restore', fn)
                    n = int(r.get('n_restored') or 0)
                    need = prefix_tokens()
                    if n >= need:
                        print(f"restored: {fn} {n} tokens in {time.time() - t1:.1f} s ({os.path.getsize(path) / 2**20:.1f} MiB)")
                        _slot_clean(fn)
                        return
                    print(f"restore too short ({n} < {need}); warm-up instead")
                except Exception as e:
                    print(f'restore failed ({type(e).__name__}: {str(e)[:100]}); warm-up instead')
                try:
                    os.unlink(path)
                except OSError:
                    pass
        import retrieve
        body = retrieve.http_json(retrieve.CHAT_URL.rstrip('/') + '/completion',
                                  {'prompt': prefix_prompt(), 'n_predict': 1, 'cache_prompt': True, 'temperature': 0, 'id_slot': 0}, timeout=600)
        t = body.get('timings') or {}
        print(f"warm: prefix {body.get('tokens_evaluated')} tokens, prefill {float(t.get('prompt_ms') or 0) / 1000:.1f} s")
        if save:
            try:
                t1 = time.time()
                r = _slot_post('save', fn)
                print(f"saved: {fn} {r.get('n_saved')} tokens in {time.time() - t1:.1f} s ({os.path.getsize(path) / 2**20:.1f} MiB)")
                _slot_clean(fn)
            except Exception as e:
                print(f'slot save failed ({type(e).__name__}: {str(e)[:100]})')
    except Exception as e:
        print(f'warm-up skipped ({type(e).__name__}: {str(e)[:100]})')

def _slot_clean(keep):
    """Delete other prefix-*.bin files (stale keys) in SLOT_DIR."""
    for f in os.listdir(SLOT_DIR):
        if f.startswith('prefix-') and f.endswith('.bin') and f != keep:
            try:
                os.unlink(os.path.join(SLOT_DIR, f)); print(f'removed old slot file {f}')
            except OSError:
                pass

def print_perf(timings):
    """Write llama-style perf lines to stderr so bench.sh can parse t/s."""
    pn = int(timings.get('prompt_n') or 0)
    pms = float(timings.get('prompt_ms') or 0)
    pps = float(timings.get('prompt_per_second') or (1000.0 * pn / pms if pms else 0))
    tn = int(timings.get('predicted_n') or 0)
    tms = float(timings.get('predicted_ms') or 0)
    tps = float(timings.get('predicted_per_second') or (1000.0 * tn / tms if tms else 0))
    sys.stderr.write(
        f'prompt eval time = {pms:.2f} ms / {pn} tokens '
        f'({(pms / pn if pn else 0):.2f} ms per token, {pps:.2f} tokens per second)\n'
        f'eval time = {tms:.2f} ms / {tn} runs   '
        f'({(tms / tn if tn else 0):.2f} ms per token, {tps:.2f} tokens per second)\n'
    )

def run_llm_http(prompt, n_predict=160, seed=42, stop=None, temperature=0.8):
    """POST /completion on the resident chat server. Same seed, n_predict, and sampling as the spawn path."""
    import retrieve
    _t0 = time.perf_counter()
    body = retrieve.http_json(
        retrieve.CHAT_URL.rstrip('/') + '/completion',
        {
            'prompt': prompt,
            'cache_prompt': CACHE_LAYOUT,
            'id_slot': 0,
            'n_predict': n_predict,
            'seed': seed,
            'temperature': temperature,
            'top_k': 40,
            'top_p': 0.95,
            'min_p': 0.05,
            'stop': stop or STOPS,
        },
        timeout=C.knobs()['gen_timeout'],
    )
    SP.mark('llm_http', (time.perf_counter() - _t0) * 1000)
    if os.environ.get('ASK_VERBOSE') or not sys.stderr.isatty():
        print_perf(body.get('timings') or {})
        sys.stderr.write(f"prompt cache: {(body.get('timings') or {}).get('cache_n', '?')} of {body.get('tokens_evaluated', '?')} tokens reused\n")
        rss = retrieve.server_rss()
        if rss:
            parts = ' '.join(f'{k}={v:.1f}MB' for k, v in rss.items())
            sys.stderr.write(f'server_rss {parts}\n')
    return clean_output(body.get('content') or ''), 0

_TMPL = re.compile(r'<\|im_(?:start|end)\|>|<\|endoftext\|>|<\|start_of_role\|>|<\|end_of_text\|>')

def clean_output(text):
    """Strip llama.cpp log lines, think blocks and leaked chat-template tokens (<|im_start|>, <|im_end|>)."""
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            lines.append('')
            continue
        if s.startswith('warning:') or s.startswith('llama_') or s.startswith('load_backend'):
            continue
        if re.match(r'^\d+(\.\d+)+\s+[IWE](\s|$)', s) or line.startswith('\t'):
            continue
        if re.fullmatch(r'\.+', s):
            continue  # old llama-cli progress dots
        if s.startswith('common_') or s.startswith('ggml_') or s.startswith('build:'):
            continue
        lines.append(line)
    out = '\n'.join(lines).replace('[end of text]', '')
    out = re.sub(r'<think>.*?</think>', '', out, flags=re.S)
    out = re.sub(r'^.*?</think>', '', out, flags=re.S)  # unterminated opener already in prompt
    out = out.replace('<|eot_id|>', '')
    m = _TMPL.search(out)  # a leaked chat-template token ends the answer: drop it and anything after it
    if m:
        out = out[:m.start()]
    return out.strip()

if __name__ == '__main__':
    if sys.argv[1:] == ['--warm']:
        warm_server(); sys.exit(0)
    sys.exit('usage: core.py --warm')
