"""web_search: DuckDuckGo HTML results (no key); Wikipedia search API as fallback. Plain data only, no LLM."""
import json, os, re, sys, urllib.parse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _net import fetch, strip_tags, clip

NAME = 'web_search'
DESC = 'search the web (DuckDuckGo, Wikipedia fallback); returns numbered results with URLs'
ARGS = {'query': 'search words'}
CONFIRM = False
FOLLOW = 'Answer the user using the tool_response. Cite sources as [n] with their URL. Reply with ANSWER:. Do not call a tool again.'
ROUTES = [(r'^(?:please\s+)?(?:search(?:\s+the\s+web|\s+online|\s+the\s+internet)?|web\s*search|look\s*up|google|find\s+online)(?:\s+for)?[\s:]+(.+?)[\s?.!]*$',
           lambda m: {'query': m.group(1)})]

def ddg_lite(q, n=5):
    body, _, _ = fetch('https://lite.duckduckgo.com/lite/', data=urllib.parse.urlencode({'q': q}).encode())
    out = []
    for m in re.finditer(r"<a[^>]+href=\"([^\"]+)\"[^>]*class='result-link'[^>]*>(.*?)</a>(.*?)(?=<a[^>]+class='result-link'|$)", body, re.S):
        u, title, rest = m.groups()
        if 'duckduckgo.com/y.js' in u or not u.startswith('http'):
            continue  # ads
        sn = re.search(r"class='result-snippet'[^>]*>(.*?)</td>", rest, re.S)
        out.append((strip_tags(title), u, strip_tags(sn.group(1)) if sn else ''))
        if len(out) >= n:
            break
    return out

def ddg(q, n=5):
    body, _, _ = fetch('https://html.duckduckgo.com/html/', data=urllib.parse.urlencode({'q': q}).encode())
    out = []
    for m in re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>(.*?)(?=<a[^>]+class="result__a"|$)', body, re.S):
        href, title, rest = m.groups()
        u = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get('uddg', [href])[0]
        if u.startswith('//'):
            u = 'https:' + u
        if 'duckduckgo.com/y.js' in u or not u.startswith('http'):
            continue  # ads
        sn = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', rest, re.S)
        out.append((strip_tags(title), u, strip_tags(sn.group(1)) if sn else ''))
        if len(out) >= n:
            break
    return out

WIKI_UA = 'dap/1.0 (Termux local assistant; https://github.com/Pythagoria87)'

def _wget(url):
    import time, urllib.error
    for i in range(2):  # one retry on 429/503
        try:
            return fetch(url, ua=WIKI_UA)[0]
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or i:
                raise
            time.sleep(2)

def wiki(q, n=4):
    api = 'https://en.wikipedia.org/w/api.php?'
    d = json.loads(_wget(api + urllib.parse.urlencode({'action': 'query', 'list': 'search', 'srsearch': q,
                                                     'format': 'json', 'srlimit': n})))
    hits = d.get('query', {}).get('search', [])
    out = [(h['title'], 'https://en.wikipedia.org/wiki/' + urllib.parse.quote(h['title'].replace(' ', '_')),
            strip_tags(h.get('snippet', ''))) for h in hits]
    if out:  # intro of the top hit gives the model real content
        e = json.loads(_wget(api + urllib.parse.urlencode({'action': 'query', 'prop': 'extracts', 'exintro': 1,
                       'explaintext': 1, 'redirects': 1, 'titles': out[0][0], 'format': 'json'})))
        ex = next(iter(e.get('query', {}).get('pages', {}).values()), {}).get('extract', '')
        if ex:
            out[0] = (out[0][0], out[0][1], clip(ex.replace('\n', ' '), 600))
    return out

def run(query):
    q = (query or '').strip()
    if not q:
        return 'Error: empty query'
    res, src, err = [], 'duckduckgo', ''
    for f in (ddg_lite, ddg):
        try:
            res = f(q)
        except Exception as e:
            err = f'{type(e).__name__}'
        if res:
            break
    if not res:
        src = 'wikipedia'
        try:
            res = wiki(q)
        except Exception as e:
            return f'Error: search failed (duckduckgo {err or "no results"}, wikipedia {type(e).__name__})'
    if not res:
        return f'No results for {q!r}.'
    lines = [f'Search results ({src}) for {q!r}:']
    for i, (t, u, s) in enumerate(res, 1):
        lines.append(f'[{i}] {t} - {u}\n    {clip(s, 300)}')
    return clip('\n'.join(lines), 1800)
