#!/usr/bin/env python3
"""build_v3: the one build (Super Charge Phase 5-6). From the v3 store it compiles, per region shard:
  graph/g-<region>.lxg  (lexdat gbuild: forward + compiled reverse adjacency, mmap'd)
  trie.dat(.idx)        (lexdat tbuild: normalized alias keys + stems -> home, note path)
  vec/v-<region>.f16    (LXV1: magic, u32 dim, u32 n, u32 nums[n], f16 vectors[n][dim]; mmap'd) + vec/centroids.npy, vec/regions.json
Vectors are reused from --vectors (old notes.db, matched by id) and only missing notes are embedded (--emb-url, nomic).
Steps are incremental via ROOT/build/manifest.json (sha256 of every input); --full forces a rebuild.
usage: build_v3.py ROOT [--lexdat BIN] [--full (snapshots the store first, keeps 3)] [--check]   (--check: decode(build(notes)) == notes' relations, exactly)"""
import argparse, hashlib, json, os, re, sqlite3, subprocess, sys, unicodedata
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import notes_v3 as V

def load(root):
    reg = json.load(open(os.path.join(root, 'regions.json')))
    home2reg = {h: r for r, v in reg.items() for h in v['homes']}
    notes = {}
    for p in V.iter_notes(root):
        x = V.loads(open(p, encoding='utf-8').read()); notes[x['id']] = x
    return reg, home2reg, notes

def edges_of(notes):
    num = {i: x['num'] for i, x in notes.items()}; out = []
    for i, x in notes.items():
        for t, b, _, c, _ in x['relations']:
            out.append((x['num'], num[b], V.TYPE_NUM[t], max(0, min(15, round(c * 15)))))
    return sorted(set(out))

def norm_keys(x):
    """Normalized trie keys for a note: id, title, aliases, and the title without a parenthetical, ascii-folded, lowercased, dashed."""
    out = set()
    for s in [x['id'], x['title']] + list(x.get('aliases') or []) + [re.sub(r'\s*\(.*?\)', '', x['title'])]:
        s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
        s = re.sub(r'[^a-z0-9]+', '-', s).strip('-')
        if len(s) >= 2: out.add(s)
    return sorted(out)

def build_trie(a, root, notes, bd):
    def keys(x):   # sub-topic notes "<parent-id>-<suffix>" (e.g. gw-pharmaceuticals-epidiolex) are also found by their suffix
        ks = norm_keys(x); parts = x['id'].split('-')
        for i in range(1, len(parts)):
            suf = '-'.join(parts[i:])
            if '-'.join(parts[:i]) in notes and len(suf) >= 4 and not suf.isdigit(): ks.append(suf); break
        return ks
    rows = ''.join(f"{k}\t{x['home']}\t{os.path.relpath(V.path_for(root, x['id']), root)}\n" for x in sorted(notes.values(), key=lambda x: x['num']) for k in keys(x))
    open(os.path.join(bd, 'keys.tsv'), 'w').write(rows)
    r = subprocess.run([a.lexdat, 'tbuild', os.path.join(bd, 'keys.tsv'), root, os.path.join(root, 'trie.dat')], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stderr)
    print(r.stdout.strip())

def old_vectors(db):
    """{note id: float32[768]} decoded straight from a sqlite-vec notes_vec table (no extension needed)."""
    c = sqlite3.connect(db); ids = dict(c.execute('select rowid, alias from notes'))
    out = {}
    for cid, size, rowids in c.execute('select chunk_id, size, rowids from notes_vec_chunks'):
        vec = np.frombuffer(c.execute('select vectors from notes_vec_vector_chunks00 where rowid=?', (cid,)).fetchone()[0], dtype=np.float32).reshape(size, -1)
        for k, rid in enumerate(np.frombuffer(rowids, dtype=np.int64)):
            if rid in ids: out[ids[rid]] = vec[k]
    return out

def embed(url, texts):
    import urllib.request
    body = json.dumps({'input': texts}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url.rstrip('/') + '/v1/embeddings', body, {'Content-Type': 'application/json'}), timeout=600))
    return [np.asarray(d['embedding'], dtype=np.float32) for d in r['data']]

def build_vectors(a, root, notes, reg, home2reg):
    vd = os.path.join(root, 'vec'); os.makedirs(vd, exist_ok=True)
    have = old_vectors(a.vectors) if a.vectors and os.path.exists(a.vectors) else {}
    cache = os.path.join(root, 'build', 'vectors.npz')
    if os.path.exists(cache):
        z = np.load(cache); have.update({k: z[k] for k in z.files})
    miss = [i for i in notes if i not in have]
    if miss and a.emb_url:
        for k in range(0, len(miss), 32):
            b = miss[k:k + 32]
            for i, v in zip(b, embed(a.emb_url, ['search_document: ' + notes[i]['title'] + '. ' + (notes[i].get('definition') or '')[:1500] for i in b])): have[i] = v
    np.savez(cache, **{i: have[i] for i in notes if i in have})
    by = {}
    for i, x in notes.items():
        if i in have: by.setdefault(home2reg[x['home']], []).append((x['num'], have[i]))
    cents, order = [], []
    for r in sorted(by):
        rows = sorted(by[r], key=lambda t: t[0]); M = np.stack([v for _, v in rows]).astype(np.float32)
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        with open(os.path.join(vd, f"v-{r.lstrip('#')}.f16"), 'wb') as f:
            f.write(b'LXV1'); f.write(np.array([M.shape[1], len(rows)], dtype='<u4').tobytes())
            f.write(np.array([n for n, _ in rows], dtype='<u4').tobytes()); f.write(M.astype('<f2').tobytes())
        c = M.mean(0); cents.append(c / (np.linalg.norm(c) + 1e-9)); order.append(r)
    np.save(os.path.join(vd, 'centroids.npy'), np.stack(cents).astype(np.float32))
    json.dump(order, open(os.path.join(vd, 'regions.json'), 'w'))
    print(f'vectors: {sum(len(v) for v in by.values())} notes in {len(by)} shards, missing {len([i for i in notes if i not in have])}')

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--lexdat', default=os.path.expanduser('~/llm/bin/lexdat'))
    ap.add_argument('--full', action='store_true'); ap.add_argument('--vectors', default=None); ap.add_argument('--snapdir', default=None); ap.add_argument('--emb-url', default=None); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    if a.full:   # snapshot before every full rebuild (store sources only; build outputs are reproducible)
        import tarfile, time
        sd = a.snapdir or os.path.join(os.path.dirname(os.path.abspath(a.root)), 'v3-snapshots'); os.makedirs(sd, exist_ok=True)
        sp = os.path.join(sd, time.strftime('v3-%Y%m%d-%H%M%S.tar.gz'))
        with tarfile.open(sp, 'w:gz') as t:
            for n in ('notes', 'registry.json', 'regions.json'): t.add(os.path.join(a.root, n), n)
        snaps = sorted(f for f in os.listdir(sd) if f.startswith('v3-'))
        for f in snaps[:-3]: os.unlink(os.path.join(sd, f))   # keep the last 3
        print('snapshot:', sp)
    reg, home2reg, notes = load(a.root)
    bd = os.path.join(a.root, 'build'); gd = os.path.join(a.root, 'graph'); os.makedirs(bd, exist_ok=True)
    E = edges_of(notes)
    et = ''.join(f'{s}\t{d}\t{t}\t{c}\n' for s, d, t, c in E)
    nt = ''.join(f"{x['num']}\t{home2reg[x['home']].lstrip('#')}\n" for x in sorted(notes.values(), key=lambda x: x['num']))
    h = hashlib.sha256((et + nt).encode()).hexdigest()
    mf = os.path.join(bd, 'manifest.json'); man = json.load(open(mf)) if os.path.exists(mf) else {}
    if a.full or man.get('graph') != h or not os.path.isdir(gd):
        open(os.path.join(bd, 'edges.tsv'), 'w').write(et); open(os.path.join(bd, 'nodes.tsv'), 'w').write(nt)
        if os.path.isdir(gd):
            for f in os.listdir(gd): os.unlink(os.path.join(gd, f))
        r = subprocess.run([a.lexdat, 'gbuild', os.path.join(bd, 'edges.tsv'), os.path.join(bd, 'nodes.tsv'), gd], capture_output=True, text=True)
        if r.returncode: sys.exit(r.stderr)
        print(r.stdout.strip()); man['graph'] = h
    else:
        print('graph: up to date')
    th = hashlib.sha256(''.join(f"{x['id']}|{x['home']}|{x['title']}|{x.get('aliases')}\n" for x in notes.values()).encode()).hexdigest()
    if a.full or man.get('trie') != th or not os.path.exists(os.path.join(a.root, 'trie.dat')):
        build_trie(a, a.root, notes, bd); man['trie'] = th
    else: print('trie: up to date')
    vh = hashlib.sha256(''.join(sorted(f"{x['id']}|{x['home']}|{x['title']}|{x.get('definition')}\n" for x in notes.values())).encode()).hexdigest()
    if a.full or man.get('vec') != vh or not os.path.isdir(os.path.join(a.root, 'vec')):
        build_vectors(a, a.root, notes, reg, home2reg); man['vec'] = vh
    else: print('vectors: up to date')
    json.dump(man, open(mf, 'w'), indent=1, sort_keys=True)
    if a.check:
        r = subprocess.run([a.lexdat, 'gdecode', gd], capture_output=True, text=True)
        ok = r.stdout == et
        print('round-trip:', 'exact' if ok else 'MISMATCH', f'({len(E)} edges)'); sys.exit(0 if ok else 1)

if __name__ == '__main__': main()
