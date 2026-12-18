"""shell: run ONE allowlisted command (LLM_SHELL_ALLOW in ~/llm/config.env). No shell=True, no pipes, no kill/pkill.
Entries marked name:confirm ask first. Output is truncated."""
import os, re, shlex, shutil, subprocess
NAME = 'shell'
DESC = 'run one allowlisted read-only command (df, free, uptime, ls, date, ...)'
ARGS = {'cmd': 'command line, e.g. df -h'}
CONFIRM = False
DIRECT = True
NEVER = {'pkill', 'kill', 'killall', 'rm', 'rmdir', 'dd', 'mkfs', 'sudo', 'su', 'reboot', 'chmod', 'chown', 'mv'}
BAD_ARG = re.compile(r'(^|/)(downloads|hemp-token|\.ssh|\.cloudflared)(/|$)|[|;&<>`$]')

def allow():
    out = {}
    for e in os.environ['LLM_SHELL_ALLOW'].split():   # config.env
        n, _, flag = e.partition(':')
        if n and n not in NEVER:
            out[n] = flag == 'confirm'
    return out

def _route(m):
    try:
        argv = shlex.split(m.group(1))
    except ValueError:
        return None
    return {'cmd': m.group(1)} if argv and argv[0] in allow() else None
ROUTES = [(r'^(?:please\s+)?(?:run|exec|execute)\s+(?:the\s+command\s+)?[`"\']?(.+?)[`"\']?\s*$', _route)]

def check(cmd):
    try:
        argv = shlex.split(cmd or '')
    except ValueError as e:
        return None, f'cannot parse command ({e})'
    if not argv:
        return None, 'empty command'
    al = allow()
    if argv[0] not in al:
        return None, f'{argv[0]!r} is not on the allowlist ({", ".join(sorted(al))}); edit LLM_SHELL_ALLOW in ~/llm/config.env'
    if any(BAD_ARG.search(a) for a in argv[1:]):
        return None, 'argument refused (protected folder or shell syntax)'
    return argv, None

def needs_confirm(cmd=''):
    argv, err = check(cmd)
    return bool(argv) and allow().get(argv[0], False)

def run(cmd):
    argv, err = check(cmd)
    if err:
        return f'Refused: {err}'
    exe = shutil.which(argv[0])
    if not exe:
        return f'Error: {argv[0]} not installed'
    try:
        r = subprocess.run([exe] + argv[1:], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return f'Error: {argv[0]} timed out'
    out = (r.stdout + (('\n' + r.stderr) if r.stderr.strip() else '')).strip()
    if len(out) > 1500:
        out = out[:1500] + '\n[... truncated]'
    return f'$ {cmd}\n{out}' + (f'\n(exit {r.returncode})' if r.returncode else '')
