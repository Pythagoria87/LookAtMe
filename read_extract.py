"""read_extract: extract candidate terms and short phrases from a file (or raw text)
so they can be passed to create_notes. Keeps read_file as a separate tool.

Accepts any readable .txt/.md/.pdf path (no folder allow/deny list).
Returns a ranked list of terms/phrases (not sentences or claims).
"""
import os
import re
import shutil
import subprocess
import collections
import json
import sys
import sys

NAME = 'read_extract'
DESC = 'extract candidate terms/phrases from a file to research as new notes'
ARGS = {
    'path': 'file path (txt/md/pdf), or recall to reload last list',
    'text': 'raw text to extract from instead of a file (optional)',
    'max_terms': 'maximum terms to return (default 5)',
    'min_len': 'minimum character length (default 3)',
    'select': 'optional pre-selection (otherwise prompts interactively)',
    'recall': 'set true to reload the last candidate list',
}
CONFIRM = False
DIRECT = True
FOLLOW = 'These terms can be passed to create_notes. Which ones should I research?'
EXTS = ('.txt', '.md', '.pdf')
STOP = set('''a an the of in on to for and or is are was were be by as at it its from with that this these those
what which who whom how why when where do does did can could should would may might will than then into about
not no if but so there their them they you your we our i me my have has had'''.split())


def resolve(path):
    """-> (realpath, None) or (None, error). Accepts any readable path; no folder allow/deny list."""
    path = (path or '').strip().strip('"\'')
    if not path:
        return None, 'no path given'
    p = os.path.realpath(os.path.expanduser(path))
    if not os.path.isfile(p):
        return None, f'{path} not found'
    if not p.lower().endswith(EXTS):
        return None, 'only .txt, .md and .pdf files are supported'
    return p, None


def read_text(p):
    if p.lower().endswith('.pdf'):
        if not shutil.which('pdftotext'):
            raise RuntimeError('pdftotext missing: run  pkg install poppler  to read PDFs')
        r = subprocess.run(['pdftotext', '-layout', '-l', '40', p, '-'], capture_output=True, text=True, timeout=60)
        if r.returncode:
            raise RuntimeError(r.stderr.strip()[:120])
        txt = r.stdout
    else:
        with open(p, encoding='utf-8', errors='replace') as f:
            txt = f.read(2_000_000)
    return re.sub(r'[ \t]+', ' ', re.sub(r'\n{3,}', '\n\n', txt)).strip()


DOMAIN_STOP = {
    'high-quality', 'low-friction', 'high-functioning', 'mechanisms', 'institutions',
    'quality', 'social', 'competitive', 'transparent', 'omnipresent', 'antifragile',
    'system', 'systems', 'process', 'approach', 'method', 'model', 'framework'
}

def _is_nounish(w):
    """Single-word: prefer proper nouns and noun-like forms."""
    if not w or len(w) < 3:
        return False
    if w[0].isupper():
        return True
    low = w.lower()
    if low in STOP or low in DOMAIN_STOP:
        return False
    # drop clear adjective/verb endings
    if low.endswith(('ing', 'ed', 'ly', 'ous', 'ive', 'ful', 'less', 'able', 'ible')) and len(low) > 5:
        return False
    return True

def _good_term(t, min_len):
    """1-4 words. Single = noun/proper. 2-4 prefer Title Case or hyphenated, but allow others if strong."""
    if len(t) < min_len or len(t) > 48:
        return False
    low = t.lower()
    if low in STOP or low in DOMAIN_STOP:
        return False
    words = [w for w in t.split() if w]
    n = len(words)
    if n < 1 or n > 4:
        return False
    if n == 1:
        return _is_nounish(words[0])
    # 2-4 words
    if '-' in t:
        return True
    if all(w[0].isupper() for w in words):
        return True
    # allow non-title if it contains a capitalized word or looks compound
    if any(w[0].isupper() for w in words):
        return True
    return False

def _novelty(term):
    """True if term does not already have a strong match in the knowledge store."""
    try:
        import sys
        sys.path.insert(0, os.path.join(os.environ.get('LLM_HOME') or os.path.expanduser('~/llm'), 'rag'))
        import recall_store
        hits, _ = recall_store.smart_recall(term)
        if hits and len(hits) > 0 and hits[0][1] > 0.35:
            return False
    except Exception:
        pass
    return True

def _terms(text, min_len=3):
    """Yield 1-4 word candidates with the preferred shapes."""
    # Hyphenated and Title Case sequences (up to 4)
    for m in re.finditer(r'\b(?:[A-Z][a-z0-9]+(?:[-\s]+[A-Z][a-z0-9]+){0,3}|[A-Za-z]+(?:-[A-Za-z0-9]+){1,3})\b', text):
        t = re.sub(r'\s+', ' ', m.group(0).strip())
        if _good_term(t, min_len) and _novelty(t):
            yield t
    # Single proper/noun-like words
    for m in re.finditer(r'\b[A-Z][a-z]{2,}\b', text):
        t = m.group(0)
        if _good_term(t, min_len) and _novelty(t):
            yield t
    # Additional 2-3 word non-title compounds that still look noun-heavy
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", text)
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            gram = words[i:i+n]
            if sum(1 for w in gram if w.lower() in STOP) > 0:
                continue
            phrase = ' '.join(gram)
            if _good_term(phrase, min_len) and _novelty(phrase):
                yield phrase


def _parse_select(s, n):
    """Parse '1,3', '2-4', '1,3-5', 'none' into 0-based indices."""
    s = (s or '').strip().lower()
    if not s or s in ('none', 'n', 'skip', ''):
        return []
    idxs = set()
    for part in re.split(r'[\s,]+', s):
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            try:
                start, end = int(a), int(b)
                idxs.update(range(start - 1, end))
            except ValueError:
                continue
        else:
            try:
                idxs.add(int(part) - 1)
            except ValueError:
                continue
    return sorted(i for i in idxs if 0 <= i < n)


CACHE = os.path.expanduser('~/.llm_read_extract_last.json')

def _save_cache(src, candidates, counts):
    try:
        data = {'src': src, 'candidates': candidates, 'counts': dict(counts)}
        with open(CACHE, 'w') as f:
            json.dump(data, f)
    except Exception:
        pass

def _load_cache():
    try:
        with open(CACHE) as f:
            return json.load(f)
    except Exception:
        return None

def _truthy(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).strip().lower() in ('1', 'true', 'yes', 'y', 'on', 'recall')

def run(path='', text='', max_terms=5, min_len=3, select='', recall=False):
    # Treat path=recall / empty args / recall=true as recall mode
    want_recall = _truthy(recall) or (str(path or '').strip().lower() in ('recall', 'last', 'reload'))
    if want_recall or (not (path or '').strip() and not (text or '').strip() and not (select or '').strip()):
        cached = _load_cache()
        if not cached or not cached.get('candidates'):
            return 'No previous candidate list found. Run read_extract on a file first.'
        candidates = cached['candidates']
        counts = cached.get('counts') or {}
        src = cached.get('src') or 'last run'
        lines = [f'{i+1}. {t}' + (f'  (×{counts.get(t,1)})' if counts.get(t,1) > 1 else '') for i, t in enumerate(candidates)]
        header = f'Last candidate terms from {src}:\n' + '\n'.join(lines)
        print(header)
        print('\nSelect (e.g. 1,3  2-4  1,3-5  or none): ', end='', flush=True)
        try:
            choice = input().strip()
        except EOFError:
            choice = ''
        idxs = _parse_select(choice, len(candidates))
        if not idxs:
            return header + '\n\n(none selected)'
        chosen = [candidates[i] for i in idxs]
        results = []
        for topic in chosen:
            try:
                import create_notes
                results.append(create_notes.run(topic=topic, count=1))
            except Exception as e:
                results.append(f'{topic}: failed ({e})')
        return header + '\n\nFed to create_notes:\n' + '\n'.join(results)

    try:
        max_n = max(1, min(50, int(max_terms or 5)))
        min_l = max(2, int(min_len or 3))
    except (ValueError, TypeError):
        max_n, min_l = 5, 3

    if text and text.strip():
        src, body = 'raw text', text.strip()
    else:
        if not (path or '').strip():
            return 'Error: provide path or text (or use path=recall to reload the last list)'
        p, err = resolve(path)
        if err:
            return f'Error: {err}'
        try:
            body = read_text(p)
        except Exception as e:
            return f'Error: {e}'
        src = os.path.basename(p)
        if not body:
            return f'{src} is empty.'

    counts = collections.Counter()
    for t in _terms(body, min_l):
        key = re.sub(r'\s+', ' ', t).strip()
        if _good_term(key, min_l):
            counts[key] += 1

    def _score(term, count):
        words = term.split()
        n = len(words)
        s = count * 10
        if n >= 2:
            s += 15
        if '-' in term or all(w[0].isupper() for w in words if w):
            s += 12
        s += min(len(term), 30) / 10
        return s

    ranked = sorted(counts.items(), key=lambda kv: (-_score(kv[0], kv[1]), kv[0].lower()))
    candidates = []
    seen = set()
    for term, c in ranked:
        low = term.lower()
        if low in seen:
            continue
        seen.add(low)
        candidates.append(term)
        if len(candidates) >= max_n:
            break

    if not candidates:
        return f'No candidate terms found in {src}.'

    _save_cache(src, candidates, counts)

    lines = [f'{i+1}. {t}' + (f'  (×{counts[t]})' if counts[t] > 1 else '') for i, t in enumerate(candidates)]
    header = f'Candidate terms from {src}:\n' + '\n'.join(lines)

    if select and select.strip():
        idxs = _parse_select(select, len(candidates))
    else:
        print(header)
        print('\nSelect (e.g. 1,3  2-4  1,3-5  or none): ', end='', flush=True)
        try:
            choice = input().strip()
        except EOFError:
            choice = ''
        idxs = _parse_select(choice, len(candidates))
        if not idxs:
            return header + '\n\n(none selected)'

    chosen = [candidates[i] for i in idxs]
    results = []
    for topic in chosen:
        try:
            import create_notes
            results.append(create_notes.run(topic=topic, count=1))
        except Exception as e:
            results.append(f'{topic}: failed ({e})')
    return header + '\n\nFed to create_notes:\n' + '\n'.join(results)


# Optional simple route
ROUTES = [
    (r'^(?:please\s+)?(?:extract|find|pull|get)\s+(?:terms?|phrases?|candidates?)\s+(?:from|in)\s+["\']?(.+?)["\']?[\s?.!]*$',
     lambda m: {'path': m.group(1).strip()}),
    (r'^(?:please\s+)?(?:recall|reload|last)\s+(?:read_extract|extract|candidates?)\s*$',
     lambda m: {'recall': True}),
]
