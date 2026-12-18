#!/usr/bin/env python3
"""lexq: normalize queries exactly like mksnip, then one batched `lexdat get` call.
   lexq.py <dat> <term>... [--prefix]     (a term ending in * is a prefix query; '~term' looks up the stemmed key)"""
import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from snip import serialize

_T = Path(__file__).resolve().parent / "target/release/lexdat"
BIN = os.environ.get("LEXDAT") or str(_T if _T.exists() else Path(__file__).resolve().parent.parent / "bin/lexdat")

def lookup(dat, terms):
    """terms: raw strings ('x*' = prefix). -> list of (taxonomy, token, path)."""
    toks = []
    for t in terms:
        star, tilde = t.endswith("*"), t.startswith("~")
        core = t[1:] if tilde else t
        s = serialize(core[:-1] if star else core)
        if s:
            toks.append(("~" if tilde else "") + s + ("*" if star else ""))
    if not toks:
        return []
    r = subprocess.run([BIN, "get", dat, *toks], capture_output=True, text=True)
    return [tuple(l.split("\t")[:4]) for l in r.stdout.splitlines() if l.count("\t") >= 2]

if __name__ == "__main__":
    a = sys.argv[1:]
    pre = "--prefix" in a
    a = [x for x in a if x != "--prefix"]
    if len(a) < 2:
        sys.exit(__doc__)
    hits = lookup(a[0], [x + "*" if pre else x for x in a[1:]])
    for h in hits:
        print("\t".join(h))
    sys.exit(0 if hits else 1)
