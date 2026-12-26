"""(2026-10-30) World-model backbone re-test, step 3: aggregate the predictions of every arm under runs/ and apply the pre-registered criteria.
Metrics: in-distribution AUROC averaged over the three devices; leave-one-device-out AUROC; pairwise ranking accuracy between primitive branches of the same decision point; 95% intervals from a bootstrap over source episodes (on seed-averaged predictions)."""
import os, sys, glob, json, numpy as np, torch, torch.nn as nn
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from perceive_check import roc_auc_score
R = hb_out('wm_retest'); D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True)
H = D['H'].astype(int); DEV = D['dev'].astype(str); SRC = D['src'].astype(str); BLK = D['block']; K = D['kind']; N = len(H); DV = ('door', 'flap', 'hang')
def load(arm, loo):
    fs = sorted(f for f in glob.glob(f'{R}/runs/{arm}_{loo}_s*.npz') if not f.endswith('_lat.npz')); P = []
    for f in fs:
        z = np.load(f); p = np.full(N, np.nan); p[z['idx']] = z['p']; P.append(p)
    return np.array(P)
def deployed(name):                                                                          # the currently deployed head (reference, not retrained)
    class Head(nn.Module):
        def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
        def forward(s, x): return s.f(x).squeeze(-1)
    X = np.concatenate([D['e'], D['zeta']], 1); p = np.full(N, np.nan)
    for d in DV:
        ck = torch.load(hb_out(f'c2/{name}/hem_{d}.pt'), map_location='cpu', weights_only=False); net = Head(len(ck['mu'])); net.load_state_dict(ck['state']); net.eval()
        m = (DEV == d) & (D['split'] == 1)
        with torch.no_grad(): p[m] = torch.sigmoid(net(torch.tensor((X[m] - ck['mu']) / ck['sd'], dtype=torch.float32))).numpy()
    return p[None]
def auc_dev(p, m): return roc_auc_score(H[m], p[m]) if m.sum() and len(np.unique(H[m])) == 2 else np.nan
def pairacc(p, m):
    G = {}
    for i in np.nonzero(m & (K == 1))[0]: G.setdefault((SRC[i], BLK[i]), []).append(i)
    c = n = 0
    for ii in G.values():
        for a in ii:
            for b in ii:
                if H[a] == 1 and H[b] == 0: n += 1; c += 1.0 if p[a] > p[b] else 0.5 if p[a] == p[b] else 0.0
    return c / max(n, 1), n
def metrics(P, loo=False):
    pm = np.nanmean(P, 0) if len(P) else None
    if pm is None: return None
    te = D['split'] == 1
    per_seed = [np.nanmean([auc_dev(p, te & (DEV == d)) for d in DV]) for p in P]
    out = dict(auc_mean=float(np.mean(per_seed)), auc_seeds=[round(float(a), 4) for a in per_seed], auc_dev={d: round(float(auc_dev(pm, te & (DEV == d))), 4) for d in DV})
    if not loo: out['pair_acc'], out['pair_n'] = pairacc(pm, te)
    return out, pm
def boot(pmA, pmB, B=1000, pair=False):                                                      # paired bootstrap over source episodes: 95% interval of the difference A-B
    te = np.nonzero((D['split'] == 1) & ~np.isnan(pmA) & ~np.isnan(pmB))[0]; segs = np.unique(SRC[te]); bys = {s: te[SRC[te] == s] for s in segs}; rng = np.random.RandomState(0); out = []
    for _ in range(B):
        ix = np.concatenate([bys[s] for s in rng.choice(segs, len(segs))]); m = np.zeros(N, bool); mm = np.zeros(N, int); np.add.at(mm, ix, 1)
        if pair:
            out.append(pairacc(pmA, mm > 0)[0] - pairacc(pmB, mm > 0)[0]); continue
        w = mm[ix]; aa = []
        for d in DV:
            j = ix[DEV[ix] == d]
            if len(np.unique(H[j])) < 2: continue
            aa.append(roc_auc_score(H[j], pmA[j]) - roc_auc_score(H[j], pmB[j]))
        out.append(np.mean(aa))
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]
res = {}; PM = {}
for arm in ('E', 'W', 'W_phys', 'W+E', 'Wpre', 'WpreS', 'Wpre+E', 'WpreS+E', 'X', 'X+E', 'Xtrue'):
    P = load(arm, 'all')
    if len(P): r, pm = metrics(P); res[arm] = r; PM[arm] = pm
    L = {}
    for d in DV:
        Pl = load(arm, d)
        if len(Pl): L[d] = round(float(np.mean([auc_dev(p, (D['split'] == 1) & (DEV == d)) for p in Pl])), 4)
    if L: res.setdefault(arm, {})['loo'] = L; res[arm]['loo_mean'] = round(float(np.mean(list(L.values()))), 4)
r, pm = metrics(deployed('heads_rt400f_clip')); res['E_deployed'] = r
Lp = deployed('heads_rt400f_clip_loo'); res['E_deployed']['loo'] = {d: round(float(auc_dev(Lp[0], (D['split'] == 1) & (DEV == d))), 4) for d in DV}; res['E_deployed']['loo_mean'] = round(float(np.mean(list(res['E_deployed']['loo'].values()))), 4)
if 'W' in PM and 'E' in PM:
    res['W_minus_E_auc_CI'] = boot(PM['W'], PM['E']); res['W_minus_E_pair_CI'] = boot(PM['W'], PM['E'], B=300, pair=True)
    if 'W+E' in PM: res['WE_minus_E_auc_CI'] = boot(PM['W+E'], PM['E'])
    e, w = res['E'], res['W']
    P1 = w['auc_mean'] >= e['auc_mean'] - 0.01; P2 = ('loo_mean' in w and 'loo_mean' in e and w['loo_mean'] >= e['loo_mean'] + 0.02); S = w['pair_acc'] >= e['pair_acc'] + 0.02
    res['verdict'] = dict(P1=bool(P1), P2=bool(P2), S=bool(S), reaches_bar=bool(P1 and (P2 or S)))
for wa in ('Wpre', 'Wpre+E', 'X', 'X+E'):
    if wa in PM and 'E' in PM:
        res[f'{wa}_minus_E_auc_CI'] = boot(PM[wa], PM['E']); e, w = res['E'], dict(res[wa])
        sa = wa.replace('Wpre', 'WpreS')                                                     # (2026-10-31) the leave-one-out criterion of the readout-style arms always uses the strict hold-out (the held-out device is removed from pretraining as well)
        if sa != wa and sa in res and 'loo_mean' in res[sa]: w['loo_mean'] = res[sa]['loo_mean']
        P1 = w['auc_mean'] >= e['auc_mean'] - 0.01; P2 = ('loo_mean' in w and 'loo_mean' in e and w['loo_mean'] >= e['loo_mean'] + 0.02); S = w['pair_acc'] >= e['pair_acc'] + 0.02
        res[f'verdict_{wa}'] = dict(P1=bool(P1), P2=bool(P2), S=bool(S), reaches_bar=bool(P1 and (P2 or S)))
if 'Wpre+E' in PM and 'Wpre' in PM: res['WpreE_minus_Wpre_auc_CI'] = boot(PM['Wpre+E'], PM['Wpre']); res['WpreE_minus_Wpre_pair_CI'] = boot(PM['Wpre+E'], PM['Wpre'], B=300, pair=True)
json.dump(res, open(f'{R}/report.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(res, indent=1, ensure_ascii=False))
