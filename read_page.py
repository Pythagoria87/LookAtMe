"""read_page: fetch one web page and extract its readable text (stdlib html.parser), truncated to LLM_PAGE_CHARS."""
import os, re, sys
from html.parser import HTMLParser
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _net import fetch, clip

NAME = 'read_page'
DESC = 'fetch a web page and return its readable text with the source URL'
ARGS = {'url': 'http(s) URL'}
CONFIRM = False
FOLLOW = 'Answer the user using the tool_response. Cite the source URL. Reply with ANSWER:. Do not call a tool again.'
ROUTES = [(r'^(?:please\s+)?(?:read|open|fetch|summari[sz]e)(?:\s+(?:the\s+)?(?:page|article|site|url|link))?\s+(https?://\S+?)[\s?.!]*$',
           lambda m: {'url': m.group(1)})]
SKIP = {'script', 'style', 'noscript', 'nav', 'header', 'footer', 'aside', 'form', 'svg', 'button', 'select', 'iframe'}
BLOCK = {'p', 'div', 'br', 'li', 'h1', 'h2', 'h3', 'h4', 'tr', 'section', 'article', 'blockquote', 'pre'}

class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True); self.out, self.skip, self.title, self._t = [], 0, '', False
    def handle_starttag(self, tag, a):
        if tag in SKIP: self.skip += 1
        elif tag in BLOCK: self.out.append('\n')
        if tag == 'title': self._t = True
    def handle_endtag(self, tag):
        if tag in SKIP and self.skip: self.skip -= 1
        elif tag in BLOCK: self.out.append('\n')
        if tag == 'title': self._t = False
    def handle_data(self, d):
        if self._t: self.title += d
        elif not self.skip: self.out.append(d)

def extract(body):
    p = _Text(); p.feed(body)
    lines = [re.sub(r'\s+', ' ', l).strip() for l in ''.join(p.out).split('\n')]
    keep = [l for l in lines if len(l) >= 40 or (l.endswith(('.', '?', '!', ':')) and len(l) > 15)]
    return p.title.strip(), '\n'.join(keep)

def run(url):
    url = (url or '').strip()
    if not re.match(r'^https?://', url):
        return 'Error: url must start with http:// or https://'
    try:
        body, ctype, final = fetch(url)
    except Exception as e:
        return f'Error: could not fetch {url} ({type(e).__name__}: {str(e)[:80]})'
    if 'pdf' in ctype:
        return f'Error: {url} is a PDF; download it to Download/ and use read_file.'
    title, text = ('', body) if ctype.startswith('text/plain') else extract(body)
    if not text.strip():
        return f'No readable text found at {final}.'
    n = int(os.environ['LLM_PAGE_CHARS'])   # config.env
    return f'Source: {final}\nTitle: {title}\n\n{clip(text, n)}'
