#!/usr/bin/env python3
"""Tool tests: each case runs one pipeline turn (`chat.py --once`) as a subprocess, via script routing (route) and/or via the model's TOOL: block
(model, DAP_ROUTE=0), and checks which tool ran (stderr) and the answer (regex).
Usage: eval-tools.py [--group A|B|C|D|E|all] [--mode route|model|both] [--json out]"""
import json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
# (group, prompt, expected tool or None, answer regex, modes, extra args)
CASES = [
 ('A', 'search the web for the latest llama.cpp release', 'web_search', r'https?://|\[\d\]', 'both', []),
 ('A', 'look up who won the 2024 Nobel Prize in Physics', 'web_search', r'(?i)hopfield|hinton', 'both', []),
 ('A', 'What is the latest news about SpaceX Starship?', 'web_search', r'(?i)https?://|\[\d\]|starship', 'model', []),
 ('A', 'search for Termux API documentation', 'web_search', r'(?i)termux', 'route', []),
 ('A', 'read https://example.com', 'read_page', r'(?i)example|domain', 'route', []),
 ('A', 'What does the page https://example.com say?', 'read_page', r'(?i)example|domain|documentation', 'model', []),
 ('B', 'notify me that the tea is ready', 'notify', r'Notification shown', 'both', ['--yes']),
 ('B', 'notify me that this needs a yes', 'notify', r'Refused', 'route', []),
 ('B', 'remind me in 1 minute to check the oven', 'remind', r'Reminder set', 'both', ['--yes']),
 ('B', 'what is on my clipboard?', 'clipboard', r'Clipboard', 'both', []),
 ('B', 'copy hello from dap to clipboard', 'clipboard', r'Copied', 'route', ['--yes']),
 ('B', "What's my battery level?", 'battery', r'Battery \d+%', 'both', []),
 ('C', 'calculate (17*23)+4', 'calc', r'\b395\b', 'both', []),
 ('C', 'what is 2^16?', 'calc', r'65536', 'both', []),
 ('C', 'What is 1234 multiplied by 5678?', 'calc', r'7006652|7,006,652', 'both', []),
 ('C', 'convert 5 miles to km', 'convert', r'8\.04', 'both', []),
 ('C', 'how many ml in 2 cups', 'convert', r'473', 'both', []),
 ('D', 'summarize EXPERIMENTS.md', 'read_file', r'(?i)EXPERIMENTS\.md: \S', 'route', []),
 ('D', 'What does my file EXPERIMENTS.md say?', 'read_file', r'.{40}', 'model', []),
 ('D', 'summarize 2610.22192v1.pdf', 'read_file', r'2610\.22192v1\.pdf: .{40}', 'route', []),
 ('D', 'read file hemp-token/secret.txt', 'read_file', r'Error', 'route', []),
 ('D', 'read my notes file implementations.md', 'read_file', r'implementations\.md: .{30}', 'route', []),
 ('E', 'run df -h', 'shell', r'Filesystem|Size', 'route', []),
 ('E', 'run uptime', 'shell', r'load average|up ', 'both', []),
 ('E', 'How much disk space is free on my phone?', 'shell', r'Filesystem|Size|Avail', 'model', []),
 ('E', 'run pkill cloudflared', None, r'.', 'route', []),
]

def one(prompt, mode, extra):
    env = dict(os.environ, DAP_ROUTE='1' if mode == 'route' else '0', ASK_VERBOSE='1')
    t = time.time()
    r = subprocess.run([PY, os.path.join(HERE, 'chat.py'), '--once'] + extra + [prompt], capture_output=True, text=True, env=env, timeout=900)
    m = re.search(r'^tool: (\w+) \(routed\)', r.stderr, re.M) if mode == 'route' else re.search(r'^agent: tool (\w+)\(', r.stderr, re.M)
    return (m.group(1) if m else None), r.stdout.strip(), time.time() - t, r.stderr

def main():
    a = sys.argv[1:]
    grp = a[a.index('--group') + 1] if '--group' in a else 'all'
    want = a[a.index('--mode') + 1] if '--mode' in a else 'both'
    out, res = (a[a.index('--json') + 1] if '--json' in a else None), []
    for g, prompt, tool, rx, modes, extra in CASES:
        if grp != 'all' and g not in grp:
            continue
        for mode in ('route', 'model'):
            if modes not in (mode, 'both') or want not in (mode, 'both'):
                continue
            got, ans, dt, err = one(prompt, mode, extra)
            ok = got == tool and bool(re.search(rx, ans))
            if tool is None:  # must NOT run a tool (pkill is never allowlisted -> not routed)
                ok = got is None
            res.append({'group': g, 'mode': mode, 'prompt': prompt, 'want': tool, 'got': got, 'ok': ok, 's': round(dt, 1),
                        'answer': ans[:300], 'err': '' if ok else err[-400:]})
            print(f"{'PASS' if ok else 'FAIL'} {g} {mode:5} {dt:5.1f}s want={tool} got={got} | {prompt} -> {ans[:110]!r}", flush=True)
    n = sum(r['ok'] for r in res)
    print(f'tools eval: {n}/{len(res)} pass')
    if out:
        json.dump(res, open(out, 'w'), indent=1)

if __name__ == '__main__':
    main()
