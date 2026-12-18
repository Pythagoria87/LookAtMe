"""battery: phone battery level, charging state, temperature (termux-battery-status)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _phone import tx
NAME = 'battery'
DESC = 'phone battery level, charging state and temperature'
ARGS = {}
CONFIRM = False
DIRECT = True
ROUTES = [(r"^(?:what(?:'s| is)\s+)?(?:my\s+|the\s+)?battery(?:\s+(?:status|level|percentage|charge))?[\s?.!]*$|^how(?:'s| is| much)\s+(?:my\s+|the\s+)?battery(?:\s+left)?[\s?.!]*$",
           lambda m: {})]
def run():
    d = json.loads(tx(['termux-battery-status']))
    return (f"Battery {d.get('percentage')}%, {str(d.get('status', '?')).lower()}, "
            f"{str(d.get('plugged', '?')).lower().replace('_', ' ')}, {d.get('temperature')} C, health {str(d.get('health', '?')).lower()}")
