"""clipboard: read or set the Android clipboard (termux-clipboard-get / -set). Setting asks for confirmation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _phone import tx
NAME = 'clipboard'
DESC = 'read (action=get) or set (action=set, text) the phone clipboard'
ARGS = {'action': 'get or set', 'text': 'text to copy (set only)'}
CONFIRM = True
DIRECT = True
ROUTES = [
    (r"^(?:what(?:'s| is)|show(?: me)?|read|get|paste)\s+(?:on\s+|in\s+)?(?:my\s+|the\s+)?clipboard[\s?.!]*$", lambda m: {'action': 'get'}),
    (r'^copy\s+(.+?)\s+to\s+(?:my\s+|the\s+)?clipboard[\s.!]*$', lambda m: {'action': 'set', 'text': m.group(1).strip("\"'")}),
]
def needs_confirm(action='get', text=''):
    return (action or '').lower() in ('set', 'copy', 'write')
def run(action='get', text=''):
    a = (action or 'get').lower()
    a = 'set' if a in ('set', 'copy', 'write') else 'get'
    if a == 'get':
        s = tx(['termux-clipboard-get'])
        return f'Clipboard: {s[:1500]}' if s.strip() else 'Clipboard is empty.'
    if a == 'set':
        if not text:
            return 'Error: nothing to copy'
        tx(['termux-clipboard-set'], stdin=text)
        return f'Copied to clipboard: {text[:200]}'
    return 'Error: action must be get or set'
