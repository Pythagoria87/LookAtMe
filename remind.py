"""remind: notification after a delay. A detached python sleeper (own session, survives closing the shell; not a reboot
or Termux being killed; keep termux-wake-lock on). Pending reminders are listed in ~/llm/run/reminders.log."""
import os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _phone import tx
NAME = 'remind'
DESC = 'phone notification after a delay (minutes)'
ARGS = {'minutes': 'delay in minutes (decimals ok)', 'text': 'reminder text'}
CONFIRM = True
DIRECT = True
_U = {'s': 1/60, 'sec': 1/60, 'second': 1/60, 'm': 1, 'min': 1, 'minute': 1, 'h': 60, 'hr': 60, 'hour': 60}
def _mins(n, u):
    u = u.lower().rstrip('s') or 'm'
    return float(n) * _U.get(u, _U.get(u[:3], 1))
ROUTES = [
    (r'^(?:please\s+)?remind me (?:in )?(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\s+(?:to |that |about )?(.+?)[\s.!]*$',
     lambda m: {'minutes': _mins(m.group(1), m.group(2)), 'text': m.group(3)}),
    (r'^(?:please\s+)?remind me (?:to |that |about )?(.+?)\s+in\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)[\s.!]*$',
     lambda m: {'minutes': _mins(m.group(2), m.group(3)), 'text': m.group(1)}),
]
LOG = os.path.join(os.environ.get('LLM_HOME') or os.path.expanduser('~/llm'), 'run', 'reminders.log')

def run(minutes, text):
    try:
        mins = float(minutes)
    except (TypeError, ValueError):
        return 'Error: minutes must be a number'
    text = (text or '').strip()
    if not text or not (0 < mins <= 24 * 60):
        return 'Error: need reminder text and 0 < minutes <= 1440'
    import shutil
    if not shutil.which('termux-notification'):
        return 'Error: termux-notification not found (pkg install termux-api)'
    due = time.time() + mins * 60
    subprocess.Popen([sys.executable, os.path.abspath(__file__), '--fire', str(due), text],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(due))}\t{text}\n")
    return f"Reminder set for {time.strftime('%H:%M', time.localtime(due))} ({mins:g} min): {text}"

if __name__ == '__main__' and sys.argv[1:2] == ['--fire']:
    due, text = float(sys.argv[2]), sys.argv[3]
    while time.time() < due:
        time.sleep(min(30, max(0.5, due - time.time())))
    try:
        tx(['termux-notification', '--title', 'Reminder', '--content', text, '--id', f'dap-remind-{int(due)}', '--vibrate', '300'], timeout=30)
    except Exception:
        pass
