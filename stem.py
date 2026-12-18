"""Minimal dependency-free English stemmer (Porter-lite), shared by index build and query.
Mirror of stem_word() in src/main.rs: keep both in sync (tests/run.sh checks they agree)."""
VOWELS = "aeiou"

def _has_vowel(s):
    return any(c in VOWELS for c in s)

def stem_word(w):
    if len(w) <= 3 or not w.isascii() or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ves") and len(w) > 4:
        return w[:-3] + "f"
    if w.endswith(("ss", "us", "is")):
        return w
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            b = w[:-len(suf)]
            if not _has_vowel(b) or b.endswith("v"):
                return w
            if len(b) > 3 and b[-1] == b[-2] and b[-1] not in "aeioulsz":
                b = b[:-1]
            return b
    if w.endswith("ly") and len(w) > 4:
        return w[:-2]
    if w.endswith("er") and len(w) >= 5 and w[-3] == w[-4] and w[-3] not in VOWELS:
        return w[:-3]  # bigger -> big
    for suf in ("est", "er"):
        if w.endswith(suf) and len(w) - len(suf) >= 5 and _has_vowel(w[:-len(suf)]):
            return w[:-len(suf)]
    if w.endswith("es") and len(w) > 4:
        b = w[:-2]
        return b if b.endswith(("s", "x", "z", "ch", "sh")) else w[:-1]
    if w.endswith("s"):
        return w[:-1]
    return w

def stem_token(tok):
    """Stem each '-'-separated part of a (possibly multiword) token."""
    return "-".join(stem_word(p) for p in tok.split("-"))
