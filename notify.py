"""notify: show an Android notification now (termux-notification)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _phone import tx
NAME = 'notify'
DESC = 'show a phone notification now'
ARGS = {'text': 'notification text', 'title': 'optional title'}
CONFIRM = True
DIRECT = True
ROUTES = [(r'^(?:please\s+)?(?:notify me|send (?:me )?a notification|show a notification|notification)\s*(?:that|saying|:)?\s*(.+?)\s*$',
           lambda m: {'text': m.group(1)})]
def run(text, title='dap'):
    text = (text or '').strip()
    if not text:
        return 'Error: empty notification text'
    tx(['termux-notification', '--title', title or 'dap', '--content', text, '--id', 'dap-notify'])
    return f'Notification shown: {text}'
