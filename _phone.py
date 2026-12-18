"""Termux:API helper: run a termux-* command with a timeout (hangs when the Termux:API Android app is missing)."""
import shutil, subprocess
def tx(args, timeout=15, stdin=None):
    if not shutil.which(args[0]):
        raise RuntimeError(f'{args[0]} not found (pkg install termux-api)')
    try:
        r = subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f'{args[0]} timed out: is the Termux:API app (F-Droid) installed and allowed?')
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip()[:160] or f'exit {r.returncode}')
    return r.stdout
