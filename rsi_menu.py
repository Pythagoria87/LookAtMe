"""Menu mode for rsi_loop.py: a short numbered list of concrete, precomputed edits, regenerated from the current file."""
import hashlib, json, os, re

RET = 'return (1.0 - strength) * x + strength * smoothed'

def opts_for(src):
    """[(id, description, prop)] derived from the current spectral_filter.py (pure text/AST-free heuristics)."""
    out = []
    if RET in src:
        out.append(('trim', 'Trim the output back to the input length (fixes the odd-length n+1 bug).',
                    ('replace', RET,
                     'return ((1.0 - strength) * x + strength * smoothed)[..., :x0]')))
    m = re.search(r'def haar_lowpass_1d\([^)]*?\bstrength\s*=\s*([\d.]+)', src)
    if m:
        cur = float(m.group(1))
        for d in (0.05, -0.05, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3):
            v = round(cur + d, 2)
            if 0.0 <= v <= 1.0 and v != cur:
                vs = f'{v:g}'
                out.append((f'strength={vs}', f'Set the smoothing strength default from {cur:g} to {vs}.', ('param', 'strength', vs)))
    p = re.search(r'np\.pad\(x, pad, mode=[\'\"](\w+)[\'\"]\)', src)
    if p:
        other = 'reflect' if p.group(1) == 'edge' else 'edge'
        out.append((f'pad={other}', f'Pad odd-length input with "{other}" instead of "{p.group(1)}".',
                    ('replace', p.group(0), p.group(0).replace(p.group(1), other))))
    return out

def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()

def tried_ids(log, base_sha):
    """menu option ids already proposed on this exact file (from log entries)."""
    ids = set()
    if os.path.exists(log):
        for line in open(log):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('event') == 'menu-choice' and r.get('base_sha') == base_sha:
                ids.add(r.get('option_id'))
    return ids

def build(src, log, limit=6):
    """Untried options for this exact file, at most `limit`; the trim and padding options come first and last."""
    base = sha(src)
    tried = tried_ids(log, base)
    left = [o for o in opts_for(src) if o[0] not in tried]
    if len(left) <= limit:
        return left, base
    head = [o for o in left if o[0] == 'trim']
    tail = [o for o in left if o[0].startswith('pad=')]
    mid = [o for o in left if o not in head and o not in tail]
    return head + mid[:limit - len(head) - len(tail)] + tail, base

def render(options):
    return '\n'.join(f'{i}. {d}' for i, (_, d, _) in enumerate(options, 1))

def parse_choice(text, n):
    m = re.search(r'CHOICE:\s*\[?\(?\s*(\d+)', text) or re.search(r'\b(\d+)\b', text)
    if not m:
        return None
    k = int(m.group(1))
    return k if 1 <= k <= n else None

def apply_option(src, prop, make_candidate):
    """trim option: also save x0 right after the asarray line."""
    if prop[0] == 'replace' and prop[1] == RET:
        cand, why = make_candidate(src, prop)
        if cand is None:
            return None, why
        m = re.search(r'^(\s*)x = np\.asarray\([^\n]*\)\n', cand, re.M)
        if not m:
            return None, 'asarray line not found for trim'
        cand = cand[:m.end()] + m.group(1) + 'x0 = x.shape[-1]\n' + cand[m.end():]
        return cand, 'ok'
    if prop[0] == 'replace' and prop[1].startswith('np.pad(') and src.count(prop[1]) == 1:
        return src.replace(prop[1], prop[2]), 'ok'
    return make_candidate(src, prop)
