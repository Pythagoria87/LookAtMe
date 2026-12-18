"""calc: safe arithmetic via an AST whitelist (no eval): + - * / // % ** ^, parentheses, math functions and constants."""
import ast, math, operator as op, re
NAME = 'calc'
DESC = 'safe calculator: arithmetic, powers, sqrt/log/sin..., pi, e, percent'
ARGS = {'expr': 'expression, e.g. (3+4)*2 or sqrt(2) or 15% of 80'}
CONFIRM = False
DIRECT = True
ROUTE_ORDER = 20
_EXPR = r'([\d\s.+\-*/^%(),]*\d[\d\s.+\-*/^%(),]*(?:[+\-*/^%]|\*\*)[\d\s.+\-*/^%(),]*\d[\d\s.)]*)'
ROUTES = [
    (r'^(?:please\s+)?(?:calculate|calc|compute|evaluate)\s*:?\s*(.+?)[\s?=!]*$', lambda m: {'expr': m.group(1)}),
    (r'^(?:what(?:\'s| is)\s+)?' + _EXPR + r'[\s?=!]*$', lambda m: {'expr': m.group(1)}),
    (r'^(?:what(?:\'s| is)\s+)?(\d+(?:\.\d+)?\s*%\s*of\s*\d+(?:\.\d+)?)[\s?!]*$', lambda m: {'expr': m.group(1)}),
    (r'^(?:what(?:\'s| is)\s+)?(-?\d+(?:\.\d+)?(?:\s+(?:plus|minus|times|multiplied by|divided by|over|to the power of)\s+-?\d+(?:\.\d+)?)+)[\s?=!]*$',
     lambda m: {'expr': m.group(1)}),
]
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.FloorDiv: op.floordiv,
        ast.Mod: op.mod, ast.Pow: op.pow}
_UN = {ast.UAdd: op.pos, ast.USub: op.neg}
_FN = {k: getattr(math, k) for k in ('sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'log10', 'log2', 'exp',
                                     'floor', 'ceil', 'factorial', 'radians', 'degrees', 'hypot')}
_FN.update(abs=abs, round=round, min=min, max=max, log=math.log, ln=math.log)
_CONST = {'pi': math.pi, 'e': math.e, 'tau': math.tau}

def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and type(n.value) in (int, float):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and (abs(b) > 1000 or abs(a) > 1e6 and b > 10):
            raise ValueError('power too large')
        return _BIN[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
        return _UN[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FN and not n.keywords:
        args = [_ev(a) for a in n.args]
        if n.func.id == 'factorial' and args and args[0] > 500:
            raise ValueError('factorial too large')
        return _FN[n.func.id](*args)
    if isinstance(n, ast.Name) and n.id in _CONST:
        return _CONST[n.id]
    raise ValueError(f'not allowed: {type(n).__name__}')

def evaluate(expr):
    s = expr.strip().lower().replace('^', '**').replace('×', '*').replace('÷', '/').replace(',', '')
    s = re.sub(r'(\d+(?:\.\d+)?)\s*%\s*of\s*', r'(\1/100)*', s)
    s = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'(\1/100)', s)
    s = re.sub(r'\bx\b', '*', s)
    for w, o in ((' to the power of ', '**'), (' multiplied by ', '*'), (' divided by ', '/'), (' times ', '*'),
                 (' plus ', '+'), (' minus ', '-'), (' over ', '/')):
        s = s.replace(w, o)
    if len(s) > 200:
        raise ValueError('expression too long')
    return _ev(ast.parse(s, mode='eval'))

def fmt(v):
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return f'{v:.10g}'
    return str(v)

def run(expr):
    try:
        return f'{expr.strip()} = {fmt(evaluate(expr))}'
    except ZeroDivisionError:
        return 'Error: division by zero'
    except (ValueError, SyntaxError, TypeError, OverflowError) as e:
        return f'Error: cannot calculate {expr!r} ({str(e)[:80]})'
