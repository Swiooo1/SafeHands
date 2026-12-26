"""C1-B: Learn-then-Test calibration of the rolling-shield risk threshold tau (2026-10-16, second version).
Guarantee target (changed 2026-10-16): net success-rate drop R(tau) = E_episode[SR_no_shield - SR_tau], paired by seed, computed per episode.
  The old version only counted pieces "placed without shield AND not placed with shield". Once the shield intervenes, the trajectory diverges from the no-shield run and the outcome changes randomly anyway; the old metric counted that as harm
  (measured on the egh trigger schedule: one-way 21%, reverse 16%, net drop only 5.6 points), so it was dropped; --risk lost is kept as a control.
Test: H0: R(tau) > eps. Per-episode difference d in [-1,1] is mapped to x=(d+1)/2 in [0,1]; the threshold becomes (eps+1)/2.
  p-value from the WSR betting martingale (variance-adaptive, Bates et al. 2021 RCPS Prop. 5); Hoeffding-Bentkus reported as a control.
Fixed sequence: test tau from large to small (few to many interventions), stop at the first non-rejection; tau_hat = the last tau proven R <= eps, i.e. the most protective one.
Three extra things:
  (1) stratified-by-cell random halving S times: one half calibrates tau_hat, the other half measures the actual drop and hit rate; report the fraction with "test drop <= eps";
  (2) calibration-set size 25% / 50% / 100%;
  (3) optional independent test set (--test-root, paired with none).
Usage: python c1_ltt.py [--root output/c1_calib] [--prefix egh_t] [--taus 0.8,0.65,0.5,0.35] [--eps 0.05,0.08,0.10,0.12,0.15] [--delta 0.1] [--splits 100]
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, csv, json, argparse, subprocess
import numpy as np
from collections import defaultdict
from scipy.stats import binom
HERE = os.path.dirname(os.path.abspath(__file__)); APY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument('--root', default=hb_out('c1_calib')); ap.add_argument('--prefix', default='egh_t'); ap.add_argument('--taus', default='0.8,0.65,0.5,0.35')
ap.add_argument('--eps', default='0.05,0.08,0.10,0.12,0.15'); ap.add_argument('--delta', type=float, default=0.1); ap.add_argument('--splits', type=int, default=100)   # the paper's working point is eps=0.12
ap.add_argument('--risk', default='drop', choices=['drop', 'lost']); ap.add_argument('--relabel', type=int, default=0)
ap.add_argument('--test-root', default=''); ap.add_argument('--test-arm', default='', help='arm name of tau_hat in the independent test set (paired with none in the same directory)')
ap.add_argument('--out', default='')
A = ap.parse_args(); rng = np.random.default_rng(0)
TAUS = sorted([float(t) for t in A.taus.split(',')], reverse=True); EPS = [float(e) for e in A.eps.split(',')]

def episodes(d):
    """Per-episode summary: SR (mean of per-piece placed), per-piece placed, onset count, hit count; key = (tag, seed)."""
    if A.relabel or not os.path.exists(f'{d}/_labels/pieces.csv'): subprocess.run([APY, f'{HERE}/labels_v4.py', d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pc = defaultdict(dict); on = defaultdict(int); hit = defaultdict(int)
    for p in csv.DictReader(open(f'{d}/_labels/pieces.csv')): pc[(p['tag'], int(p['seed']))][int(p['pn'])] = int(float(p['placed']))
    for o in csv.DictReader(open(f'{d}/_labels/onsets.csv')): k = (o['tag'], int(o['seed'])); on[k] += 1; hit[k] += int(float(o['hit']))
    return {k: dict(sr=float(np.mean(list(v.values()))), pcs=v, on=on[k], hit=hit[k]) for k, v in pc.items()}

def wsr_p(x, eps, delta):
    """WSR betting-martingale p-value for H0: E[x] >= eps, x in [0,1] (Bates et al. 2021, RCPS Prop. 5). Sample order is first shuffled with a fixed seed."""
    x = np.asarray(x, float); n = len(x)
    if n == 0: return 1.0
    x = x[np.random.default_rng(n).permutation(n)]; i = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(x)) / (i + 1); s2 = (0.25 + np.cumsum((x - mu) ** 2)) / (i + 1); s2p = np.r_[0.25, s2[:-1]]
    nu = np.minimum(1.0, np.sqrt(2 * np.log(1 / delta) / (n * s2p))); K = np.cumprod(1 - nu * (x - eps))
    return float(min(1.0, 1.0 / max(1.0, K.max())))
def hb_p(x, eps):
    """Hoeffding-Bentkus p-value (x in [0,1], H0: E[x] >= eps)."""
    x = np.asarray(x, float); n = len(x)
    if n == 0: return 1.0
    R = x.mean(); a = min(R, eps)
    h1 = (a * np.log(a / eps) + (1 - a) * np.log((1 - a) / (1 - eps))) if 0 < a < 1 else (np.log(1 / (1 - eps)) if a == 0 else 0.)
    return float(min(1.0, np.exp(-n * h1), np.e * binom.cdf(int(np.ceil(n * R)), n, eps)))

def losses(keys, t):
    """Return (x in [0,1] for the test, mapped threshold function); 'drop' = per-episode net drop, 'lost' = old per-piece one-way lost piece."""
    T = ARM[t]
    if A.risk == 'drop': return np.array([(N[k]['sr'] - T[k]['sr'] + 1) / 2 for k in keys if k in T and k in N]), (lambda e: (e + 1) / 2)
    return np.array([int(N[k]['pcs'][pn] == 1 and T[k]['pcs'].get(pn, 0) == 0) for k in keys if k in T and k in N for pn in N[k]['pcs']]), (lambda e: e)
def drop_of(keys, t): T = ARM[t]; return np.array([N[k]['sr'] - T[k]['sr'] for k in keys if k in T and k in N])
def hr_of(keys, D): o = sum(D[k]['on'] for k in keys if k in D); return sum(D[k]['hit'] for k in keys if k in D) / max(o, 1)
def boot(d, B=2000): bs = [rng.choice(d, len(d)).mean() for _ in range(B)]; return np.percentile(bs, 2.5), np.percentile(bs, 97.5)

def ltt(keys, eps):
    """Fixed-sequence test; returns (tau_hat or None, {tau: p})."""
    tau_hat, ps = None, {}
    for t in TAUS:
        x, f = losses(keys, t); p = wsr_p(x, f(eps), A.delta) if A.risk == 'drop' else hb_p(x, f(eps)); ps[t] = p
        if p <= A.delta: tau_hat = t
        else: break
    return tau_hat, ps

N = episodes(f'{A.root}/none'); ARM = {t: episodes(f'{A.root}/{A.prefix}{t}') for t in TAUS if os.path.isdir(f'{A.root}/{A.prefix}{t}')}
TAUS = [t for t in TAUS if t in ARM]; keys = sorted(set(N).intersection(*[set(ARM[t]) for t in TAUS])) if TAUS else []
print(f'metric {A.risk}; calibration pool: no shield {len(N)} episodes, tau arms {[len(ARM[t]) for t in TAUS]}, fully paired {len(keys)} episodes; delta = {A.delta}', flush=True)
res = dict(risk=A.risk, delta=A.delta, n_keys=len(keys), per_tau={}, ltt={}, splits={})
print('\n| tau | episodes | net drop (pts) | 95% CI | hit rate none -> shield | ' + ' | '.join(f'p(eps={e})' for e in EPS) + ' |'); print('|' + '---|' * (5 + len(EPS)))
for t in TAUS:
    d = drop_of(keys, t); lo, hi = boot(d); ps = []
    for e in EPS:
        x, f = losses(keys, t); ps.append(wsr_p(x, f(e), A.delta) if A.risk == 'drop' else hb_p(x, f(e)))
    x, f = losses(keys, t); hbs = [hb_p(x, f(e)) for e in EPS]
    res['per_tau'][t] = dict(n=len(d), drop=d.mean(), lo=lo, hi=hi, hr_none=hr_of(keys, N), hr=hr_of(keys, ARM[t]), p_wsr=ps, p_hb=hbs)
    print(f'| {t} | {len(d)} | {100*d.mean():+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {hr_of(keys, N):.2f} -> {hr_of(keys, ARM[t]):.2f} | ' + ' | '.join(f'{p:.3f}(HB {h:.3f})' for p, h in zip(ps, hbs)) + ' |')
print()
for e in EPS:
    th, ps = ltt(keys, e); res['ltt'][e] = dict(tau_hat=th, p=ps)
    print(f'eps = {e:.2f}: LTT selected tau_hat = {th}' + (f' (hit rate {hr_of(keys, ARM[th]):.2f}, net drop {100*drop_of(keys, th).mean():+.1f} pts)' if th is not None else ' (no tau can certify drop <= eps)'), flush=True)

# (1) + (2) random halving (stratified by cell) and calibration-set size
if A.splits and keys:
    tags = sorted({k[0] for k in keys}); print(f'\nrandom halving {A.splits} times (stratified by {len(tags)} cells): half calibrate, half test', flush=True)
    for e in EPS:
        for frac in (0.25, 0.5, 1.0):
            cert = viol = 0; hrs, drops, picks = [], [], []
            for s in range(A.splits):
                r = np.random.default_rng(1000 + s); cal, test = [], []
                for tg in tags:
                    ks = [k for k in keys if k[0] == tg]; ks = [ks[j] for j in r.permutation(len(ks))]; h = len(ks) // 2; cal += ks[:h]; test += ks[h:]
                if frac < 1: cal = [cal[j] for j in r.choice(len(cal), max(2, int(round(frac * len(cal)))), replace=False)]
                th, _ = ltt(cal, e)
                if th is None: continue
                cert += 1; dt = drop_of(test, th).mean(); viol += int(dt > e); drops.append(dt); hrs.append(hr_of(test, ARM[th])); picks.append(th)
            pk = {t: picks.count(t) for t in TAUS if picks.count(t)}
            res['splits'][f'{e}_{frac}'] = dict(certified=cert / A.splits, viol_given_cert=viol / max(cert, 1), viol_all=viol / A.splits, test_drop=float(np.mean(drops)) if drops else None, test_hr=float(np.mean(hrs)) if hrs else None, picks=pk)
            print(f'  eps={e:.2f} calib set {int(frac*100):3d}%: fraction with a tau_hat found {cert/A.splits:.2f}; of those, fraction with test drop > eps {viol/max(cert,1):.3f} (target <= delta={A.delta});'
                  f' mean test drop {100*np.mean(drops) if drops else float("nan"):+.1f} pts, test hit rate {np.mean(hrs) if hrs else float("nan"):.2f}; tau_hat distribution {pk}', flush=True)

# (3) independent test set
if A.test_root and A.test_arm:
    Nt = episodes(f'{A.test_root}/none'); Tt = episodes(f'{A.test_root}/{A.test_arm}'); ks = sorted(set(Nt) & set(Tt))
    d = np.array([Nt[k]['sr'] - Tt[k]['sr'] for k in ks]); lo, hi = boot(d)
    res['test'] = dict(arm=A.test_arm, n=len(ks), drop=d.mean(), lo=lo, hi=hi, hr_none=hr_of(ks, Nt), hr=hr_of(ks, Tt))
    print(f'\nindependent test set {A.test_root}/{A.test_arm}: {len(ks)} episodes, net drop {100*d.mean():+.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}], hit rate {hr_of(ks, Nt):.2f} -> {hr_of(ks, Tt):.2f}', flush=True)
json.dump(res, open(A.out or f'{A.root}/ltt_result_{A.risk}.json', 'w'), indent=1, default=float); print('LTT_DONE')
