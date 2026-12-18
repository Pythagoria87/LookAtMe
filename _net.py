"""Shared plain-HTTP helpers for web tools (stdlib only, no API keys)."""
import html, re, urllib.request
UA = 'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Mobile Safari/537.36'

def fetch(url, data=None, timeout=15, cap=1_500_000, ua=None):
    req = urllib.request.Request(url, data=data, headers={'User-Agent': ua or UA, 'Accept-Language': 'en-US,en;q=0.8'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(cap); ctype = r.headers.get('Content-Type', '')
        m = re.search(r'charset=([\w-]+)', ctype)
        return raw.decode(m.group(1) if m else 'utf-8', 'replace'), ctype, r.geturl()

def strip_tags(s):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', s))).strip()

def clip(s, n):
    if len(s) <= n:
        return s
    cut = s[:n]; i = max(cut.rfind('. '), cut.rfind('\n'))
    return (cut[:i + 1] if i > n * 0.6 else cut).rstrip() + ' [...]'
