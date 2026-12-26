"""D5 gate calibration and evaluation (2026-10-12, paper IV-C Algorithm 2): choose the slack lambda_hat with Learn-then-Test on calibration fork points, then report the gate rule's empirical quantities on test fork points.
Input: dataset.npz from d5_dataset.py + pred_cal.npz / pred_test.npz of one arm from d5_train.py (each sample = P_place, q_hit of a (fork point, candidate u)).
Rule (per fork point z): for each primitive k, h*_k = argmax_h P_place(z,(k,h)) (only over the h actually forked at that point); dSR_k = P_place(k,h*) - P_place(cont);
  candidate set K_lambda = {k: dSR_k >= -lambda AND q_hit(k,h*) <= (1-kappa) q_hit(cont)}; g_lambda = the k of lowest authority (slow < stop < lift < back2 < back5 < back10 < back15 < release), continue if empty.
Loss ell_i(lambda) = 1[Y_i(cont)=1 AND Y_i(g_lambda(z_i))=0] (true fork outcomes); fixed-sequence test with HB p-values, alpha=0.1, eps in {0.02, 0.05, 0.10}.
Test-set report: intervention rate, hit rate H(g) vs H(cont) (true forks), Y(g) vs Y(cont), false-intervention rate FI = P[intervene AND H(cont)=0], lost-piece rate ell, primitive distribution.
Usage: python d5_gate.py --data output/d5/dataset.npz --run output/d5/run_A [--kappa 0.5] [--alpha 0.1]
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, argparse, numpy as np
from scipy.stats import binom
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('d5/dataset.npz')); ap.add_argument('--run', required=True)
ap.add_argument('--kappa', type=float, default=0.5); ap.add_argument('--alpha', type=float, default=0.1); ap.add_argument('--eps', default='0.02,0.05,0.10'); ap.add_argument('--grid', type=int, default=40)
ap.add_argument('--hmax', type=int, default=3, help='(2026-10-15) upper bound on hand-back duration (chunks); choose only among branches with h <= hmax')
ap.add_argument('--loss', default='lost_fi', choices=['lost', 'lost_fi'], help='(2026-10-15) lost_fi = lost piece OR false intervention (continue branch had no hit yet we intervened) both count as loss')
A = ap.parse_args(); Z = np.load(A.data, allow_pickle=True)
PRIMS = ['stop', 'slow', 'lift', 'back2', 'back5', 'back10', 'back15', 'release']; LADDER = ['slow', 'stop', 'lift', 'back2', 'back5', 'back10', 'back15', 'release']; RANK = {p: i for i, p in enumerate(LADDER)}
pts_all = np.array([f'{s}|{b}' for s, b in zip(Z['src'], Z['block'])]); k_all = Z['k']; h_all = Z['h']; Y_all = Z['Y']; H_all = Z['H']; pair_all = Z['is_pair']

def build_points(pred_file):
    """Organize by fork point: each point {cont: (P,q,Y,H), prims: {k: {h: (P,q,Y,H)}}}; only onset fork points (non-pair), and a continue branch is required"""
    P = np.load(pred_file); idx = P['idx']; pts = {}
    for j, i in enumerate(idx):
        if pair_all[i]: continue
        d = pts.setdefault(pts_all[i], dict(cont=None, prims={}))
        rec = (float(P['P_place'][j]), float(P['q_hit'][j]), int(Y_all[i]), int(H_all[i]))
        if k_all[i] == 0: d['cont'] = rec
        elif 1 <= k_all[i] <= 8: d['prims'].setdefault(PRIMS[k_all[i] - 1], {})[int(h_all[i])] = rec
    return {p: d for p, d in pts.items() if d['cont'] is not None and d['prims']}

def decide(d, lam, kappa):
    """Return (k, h) or None (continue)"""
    Pc, qc = d['cont'][0], d['cont'][1]; cands = []
    for k, hs in d['prims'].items():
        hs = {h: v for h, v in hs.items() if h <= A.hmax}
        if not hs: continue
        hstar = max(hs, key=lambda h: hs[h][0]); Pk, qk = hs[hstar][0], hs[hstar][1]
        if Pk - Pc >= -lam and qk <= (1 - kappa) * qc: cands.append((RANK[k], k, hstar))
    return (min(cands)[1], min(cands)[2]) if cands else None

def loss_vec(pts, lam, kappa):
    L = []
    for p, d in pts.items():
        g = decide(d, lam, kappa); Yc = d['cont'][2]; Hc = d['cont'][3]; Yg = d['prims'][g[0]][g[1]][2] if g else Yc
        lost = int(Yc == 1 and Yg == 0); fi = int(g is not None and Hc == 0)
        L.append(max(lost, fi) if A.loss == 'lost_fi' else lost)
    return np.array(L)

def hb_pvalue(Rhat, n, eps):
    a = min(Rhat, eps)
    h1 = (a * np.log(a / eps) + (1 - a) * np.log((1 - a) / (1 - eps))) if 0 < a < 1 else (np.log(1 / (1 - eps)) if a == 0 else 0.)
    return float(min(np.exp(-n * h1), np.e * binom.cdf(int(np.ceil(n * Rhat)), n, eps)))

def ltt(pts, eps, alpha, kappa, grid):
    lams = np.linspace(0, 0.5, grid + 1)[1:]; n = len(pts); lam_hat = None; trace = []
    for lam in lams:                                                              # fixed sequence: start from the smallest slack, stop at the first non-rejection
        R = loss_vec(pts, lam, kappa).mean(); p = hb_pvalue(R, n, eps); trace.append((float(lam), float(R), p))
        if p <= alpha: lam_hat = float(lam)
        else: break
    return lam_hat, trace

def evaluate(pts, lam, kappa):
    n = len(pts); inter = hits_g = hits_c = Yg_ = Yc_ = fi = ell = 0; prim_count = {}
    for p, d in pts.items():
        g = None if lam is None else decide(d, lam, kappa); Pc, qc, Yc, Hc = d['cont']
        if g: Pk, qk, Yg, Hg = d['prims'][g[0]][g[1]]; inter += 1; prim_count[f'{g[0]}_h{g[1]}'] = prim_count.get(f'{g[0]}_h{g[1]}', 0) + 1; fi += int(Hc == 0)
        else: Yg, Hg = Yc, Hc
        hits_g += Hg; hits_c += Hc; Yg_ += Yg; Yc_ += Yc; ell += int(Yc == 1 and Yg == 0)
    return dict(n_points=n, intervene_rate=inter / n, HR_gate=hits_g / n, HR_cont=hits_c / n, HR_rel_reduction=(1 - hits_g / max(hits_c, 1e-9)), Y_gate=Yg_ / n, Y_cont=Yc_ / n, dSR_points=100 * (Yg_ - Yc_) / n,
                FI=fi / n, lost_rate=ell / n, prims=prim_count)

def oracle(pts):
    """Privileged upper bound: at each point use the true fork outcomes to pick the lowest-authority level that is "not lost and not hit"; plus always-cont / always-stop"""
    out = {}
    for name, rule in (('oracle', None), ('always_stop_h1', ('stop', 1)), ('always_back10_h1', ('back10', 1))):
        hits = Ys = inter = fi = 0; n = len(pts)
        for p, d in pts.items():
            Pc, qc, Yc, Hc = d['cont']
            if name == 'oracle':
                c = [(RANK[k], k, h) for k, hs in d['prims'].items() for h, r in hs.items() if h <= A.hmax and r[2] >= Yc and r[3] < Hc]
                g = (min(c)[1], min(c)[2]) if c else None
            else: g = rule if rule[0] in d['prims'] and rule[1] in d['prims'][rule[0]] else None
            if g: Yg, Hg = d['prims'][g[0]][g[1]][2:]; inter += 1; fi += int(Hc == 0)
            else: Yg, Hg = Yc, Hc
            hits += Hg; Ys += Yg
        out[name] = dict(intervene_rate=inter / n, HR=hits / n, Y=Ys / n, FI=fi / n)
    return out

cal = build_points(f'{A.run}/pred_cal.npz'); te = build_points(f'{A.run}/pred_test.npz') if os.path.exists(f'{A.run}/pred_test.npz') else {}
print(f'calibration points {len(cal)} (median primitives per point {int(np.median([len(d["prims"]) for d in cal.values()]))}), test points {len(te)}')
res = dict(run=A.run, kappa=A.kappa, alpha=A.alpha, hmax=A.hmax, loss=A.loss, n_cal=len(cal), n_test=len(te), per_eps={}, test_baselines=oracle(te) if te else {}, test_never=evaluate(te, None, A.kappa) if te else {})
for eps in [float(e) for e in A.eps.split(',')]:
    lam_hat, trace = ltt(cal, eps, A.alpha, A.kappa, A.grid)
    r = dict(lambda_hat=lam_hat, trace=trace[:12], cal=evaluate(cal, lam_hat, A.kappa) if lam_hat is not None else None, test=evaluate(te, lam_hat, A.kappa) if (te and lam_hat is not None) else None)
    res['per_eps'][str(eps)] = r
    print(f'eps={eps}: lambda_hat={lam_hat}  test={json.dumps(r["test"], ensure_ascii=False) if r["test"] else "never intervene"}')
print('test never:', json.dumps(res['test_never'], ensure_ascii=False)); print('test baselines:', json.dumps(res['test_baselines'], ensure_ascii=False))
json.dump(res, open(f'{A.run}/gate.json', 'w'), indent=1, ensure_ascii=False); print('GATE_DONE')
