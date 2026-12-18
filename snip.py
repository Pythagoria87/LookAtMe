"""Core snippet conventions shared by mksnip, lexq and other tools (stdlib + PyYAML)."""
import datetime, re, unicodedata
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
TAXONOMY = HERE / "taxonomy.yaml"
FUNCTION_WORDS = set("""a an the and or but nor so yet for of in on at to from by with without about above below
over under into onto out up down off between among through during before after since until while as than that this
these those it its he him his she her hers they them their theirs we us our ours you your yours i me my mine is am
are was were be been being do does did have has had will would shall should can could may might must not no if then
else when where why how which who whom whose what there here also very too just only each every some any all both
either neither such per via""".split())

def load_taxonomy(path=TAXONOMY):
    rows = yaml.safe_load(Path(path).read_text())
    ids = {r["id"]: r for r in rows}
    assert len(ids) == len(rows), "duplicate taxonomy id"
    for r in rows:
        assert r["parent"] is None or r["parent"] in ids, f"bad parent for {r['id']}"
    return ids

def norm_id(s):
    s = s.strip()
    return s if s.startswith("#") else "#" + s

def serialize(term):
    """NFKC, lowercase, trim, whitespace->'-', keep letters/digits/marks and -_. (accents kept)."""
    t = unicodedata.normalize("NFKC", term).lower().strip()
    t = re.sub(r"\s+", "-", t)
    t = "".join(c for c in t if unicodedata.category(c)[0] in "LNM" or c in "-_.")
    return re.sub(r"-{2,}", "-", t).strip("-._")

def classify(term, token, default):
    """Pluggable taxonomy assignment (replace with LLM classifier later)."""
    return "#1.0" if token in FUNCTION_WORDS else default

def filename(tid, token):
    return f"{tid}_{token}.md"

def render(fm, body):
    return "---\n" + yaml.safe_dump(fm, allow_unicode=True, sort_keys=False, width=1000) + "---\n\n" + body.rstrip("\n") + "\n"

def skeleton(term, token, tid, **extra):
    fm = {"term": term.strip(), "token": token, "taxonomy": tid, "definition": "",
          "relations": [], "created": datetime.date.today().isoformat(), "status": "stub"}
    fm.update(extra)
    return fm

def read_fm(path):
    """Front matter dict of a snippet file (stops reading at the closing ---)."""
    lines = []
    with open(path, encoding="utf-8") as f:
        if f.readline().strip() != "---":
            return {}
        for ln in f:
            if ln.strip() == "---":
                break
            lines.append(ln)
    return yaml.load("".join(lines), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}

def existing(out):
    """token -> set of taxonomy ids already filed in out dir."""
    m = {}
    for p in Path(out).glob("#*_*.md"):
        tid, _, tok = p.stem.partition("_")
        m.setdefault(tok, set()).add(tid)
    return m
