#!/usr/bin/env python3
"""Box-side scorer for spectral_filter.py candidates (needs NumPy; run on the box, never the phone).

  rsi_score.py baseline            score ./spectral_filter.py, store rsi_baseline.json
  rsi_score.py candidate <file>    import check + score + verdict vs the stored baseline (JSON on stdout)
Score = mean over 12 seeded signals of MSE(filter(noisy), clean). Lower is better.
Signals: sine, step, chirp (+ Gaussian noise 0.3) at lengths 63, 64, 255, 256.
A wrong output length is not a crash: that signal gets PENALTY (1.0) instead of its MSE.
A candidate passes only if import ok and score < baseline - EPS.
"""
import hashlib, importlib.util, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILTER = os.path.join(HERE, 'spectral_filter.py')
BASE = os.path.join(HERE, 'rsi_baseline.json')
LENGTHS, SIGMA, PENALTY, EPS = (63, 64, 255, 256), 0.3, 1.0, 1e-4

def signals():
    rng = np.random.default_rng(0)
    for n in LENGTHS:
        t = np.linspace(0, 1, n, endpoint=False)
        clean = {'sine': np.sin(2 * np.pi * 3 * t),
                 'step': (t >= 0.5).astype(np.float64),
                 'chirp': np.sin(2 * np.pi * (1 * t + 7 * t ** 2 / 2))}
        for name, c in clean.items():
            yield f'{name}{n}', c, (c + rng.normal(0, SIGMA, n)).astype(np.float32)

def load(path):
    spec = importlib.util.spec_from_file_location('cand_' + hashlib.md5(path.encode()).hexdigest()[:6], path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.haar_lowpass_1d

def score_file(path):
    f = load(path)
    per, fails, t_tot, calls = {}, 0, 0.0, 0
    for name, clean, noisy in signals():
        y = np.asarray(f(noisy))
        t0 = time.perf_counter()
        for _ in range(20):
            f(noisy)
        t_tot += (time.perf_counter() - t0); calls += 20
        if y.shape != clean.shape or not np.isfinite(y).all():
            per[name] = PENALTY; fails += 1
        else:
            per[name] = float(np.mean((y.astype(np.float64) - clean) ** 2))
    return {'score': float(np.mean(list(per.values()))), 'len_fail': fails, 'runtime_ms': round(t_tot / calls * 1000, 4),
            'mse': {k: round(v, 5) for k, v in per.items()}}

def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()

def baseline(force=False):
    if not force and os.path.exists(BASE):
        b = json.load(open(BASE))
        if b.get('file_sha') == sha(FILTER):
            return b
    b = {**score_file(FILTER), 'file_sha': sha(FILTER), 'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    json.dump(b, open(BASE, 'w'), indent=1)
    return b

def candidate(path):
    b = baseline()
    sys.path.insert(0, HERE)
    import rsi_loop
    ok, msg = rsi_loop.check(path)
    out = {'import_ok': ok, 'import_msg': msg, 'baseline': b['score'], 'baseline_len_fail': b['len_fail']}
    if ok:
        try:
            s = score_file(path)
            out.update(score=s['score'], len_fail=s['len_fail'], runtime_ms=s['runtime_ms'],
                       delta=s['score'] - b['score'], baseline_runtime_ms=b['runtime_ms'])
        except Exception as e:
            out.update(import_ok=False, import_msg=f'score error: {type(e).__name__}: {str(e)[:100]}')
    out['verdict'] = 'pass' if out['import_ok'] and out.get('delta', 1) < -EPS else 'fail'
    return out

if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == 'baseline':
        print(json.dumps(baseline(force='--force' in sys.argv)))
    elif len(sys.argv) == 3 and sys.argv[1] == 'candidate':
        print(json.dumps(candidate(sys.argv[2])))
    else:
        sys.exit(__doc__)
