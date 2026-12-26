"""C1-A fourth version (2026-10-17, after the A3 closed-loop negative verdict): (1) hit now uses the arm/hand metric meta["hit"] (v3 wrongly used hit_piece = in-hand piece, so the offline "hit unchanged" was a metric error);
(2) label --label place (placed, as in v3) | safe (placed and no arm/hand hit); (3) --noslow: when the device is present (probe.active) 'slow' is not a candidate (removed for both ladder pick and value pick);
(4) report broken down by schedule and the door/hang dwell cell. The v3 description follows.
C1-A fair re-test (2026-10-16, third version): retrain the value function on decision-point forks (output/c1_forkA) with "fixed primitives + VLA+egh continuation after hand-back", and first test the "pick" itself offline.
Data: at each decision point (source episode x chunk), one fork per safe candidate; features = candidate features computed at decision time with the same convention as closed-loop _value (probe['feats']); label = this piece eventually placed.
Model (same shape as the closed-loop loader: 33->256->256->2, take dim 0):
  scratch  train from scratch on new forks only (BCE + same-point pairwise ranking)
  ft       start from the old value head (value_head_fk.pt, D3 + old primitive forks), fine-tune on new forks (reuse the old head's normalization)
  ft_oh    same as ft, but input adds a one-hot of the candidate primitive (Q(s,k) form)
Test (split by source-episode seed parity, even train, odd test; test points never used in training):
  (1) same-point pairwise ranking accuracy (candidate pairs with different outcomes);
  (2) pick outcome: at each test decision point, the placed rate and hit rate of the fork chosen by ladder pick (first safe candidate on the ladder, i.e. v0) / value pick / random / best-in-hindsight (upper bound),
     paired bootstrap 95% CI of value pick - ladder pick;
  (3) conservative pick: score = V - lambda*(ladder index/6), lambda chosen by 5-fold CV on the training set.
Usage: python c1_value3.py [--root output/c1_forkA] [--save output/c1/value_head_A3.pt]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, json, argparse
import numpy as np, torch, torch.nn as nn
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=hb_out('c1_forkA')); ap.add_argument('--save', default='')
ap.add_argument('--pre', default=hb_out('c1/value_head_fk.pt')); ap.add_argument('--epochs', type=int, default=150); ap.add_argument('--pw', type=float, default=1.0); ap.add_argument('--label', default='safe', choices=['place', 'safe']); ap.add_argument('--noslow', type=int, default=0)
ap.add_argument('--modes', default='ft_oh'); ap.add_argument('--vfeat-from', default='', help='(2026-10-17) use value features recomputed by c1_primdata along the new primitive paths (directory of prim_*.npz)'); A = ap.parse_args()
torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_num_threads(2)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')            # (2026-10-16) competing with fork workers for CPU slows both; use GPU (only tens of MB)
LADDER = ['slow', 'stop', 'lift', 'back2', 'back5', 'back10', 'back15']

# ---- load forks, group by decision point ----
P = {}
for f in glob.glob(f'{A.root}/*/fk_*.npz'):
    try:
        Z = np.load(f, allow_pickle=True); m = json.loads(str(Z['meta_fork']))
        act = Z['dev_active'][:, 0] > 0.5; hh = Z['dev_hit'][:, 0] > 0
    except Exception: continue                                                                     # skip files still being written by the fork (during trial runs)
    p = m.get('probe')
    if not p or 'feats' not in p: continue
    key = (m['src'], m['block']); d = P.setdefault(key, dict(seed=m['seed'], tag=m['tag'], pick=p['ladder_pick'], names=p['names'], feats=p['feats'], tau=p['tau'], active=float(p.get('active', 0)), br={}))
    # (2026-10-17) hit attributed to 'the current swing-out window' (same as the closed-loop per-onset hit metric): already swung out at decision -> count until retract; not swung out -> only the next swing-out
    if act[0]:
        e_ = int(np.argmax(~act)) if (~act).any() else len(act); hit_arm = int(hh[:e_].any())
    elif act.any():
        o_ = int(np.argmax(act)); rest_ = ~act[o_:]; e_ = o_ + (int(np.argmax(rest_)) if rest_.any() else len(rest_)); hit_arm = int(hh[o_:e_].any())
    else:
        hit_arm = 0
    hit60 = int(m['hit'] > 0)
    d['br'][m['u']] = dict(place=int(m['placed']), hit=hit_arm, hit60=hit60, safe=int(m['placed'] and not hit_arm), y=int(m['placed']) if A.label == 'place' else int(m['placed'] and not hit_arm), blocks=m['blocks'], cont_iv=m.get('cont_iv', 0))
if A.noslow:   # drop 'slow' when the device is present (for both pick methods); points left with fewer than two candidates are kept (one candidate, both picks identical)
    for d in P.values():
        if d['active'] > 0.5 and 'slow' in d['br'] and len(d['br']) > 1:
            d['br'].pop('slow')
        if d['pick'] not in d['br']:
            d['pick'] = next(u for u in LADDER if u in d['br'])
P = {k: v for k, v in P.items() if len(v['br']) >= 1 and v['pick'] in v['br']}
if A.vfeat_from:   # replace candidate features with the recomputed ones (aligned by source|block|primitive); unmatched candidates are dropped from the branch set
    VF = {}
    for f_ in glob.glob(f'{A.vfeat_from}/prim_*_*.npz'):
        Q = np.load(f_, allow_pickle=True)
        for s_, b_, u_, v_ in zip(Q['src'], Q['block'], Q['u'], Q['vfeat']): VF[(str(s_), int(b_), str(u_))] = v_
    for k, d in P.items():
        d['feats'] = [VF.get((k[0], int(k[1]), n_), np.zeros_like(np.asarray(d['feats'][0], np.float32))) for n_ in d['names']]
        d['br'] = {u: b for u, b in d['br'].items() if (k[0], int(k[1]), u) in VF}
    P = {k: v for k, v in P.items() if len(v['br']) >= 1 and v['pick'] in v['br']}
    print('value features replaced by recomputed version; matched decision points', len(P), flush=True)
keys = sorted(P); seeds = np.array([P[k]['seed'] for k in keys]); tr = [k for k, s in zip(keys, seeds) if s % 2 == 0]; te = [k for k, s in zip(keys, seeds) if s % 2 == 1]
nb = sum(len(P[k]['br']) for k in keys)
print(f'decision points {len(keys)} (train {len(tr)} / test {len(te)}), forks {nb}; candidate placed rate {np.mean([b["y"] for k in keys for b in P[k]["br"].values()]):.3f}', flush=True)
flip = np.mean([len({b['y'] for b in P[k]['br'].values()}) > 1 for k in keys]); print(f'decision points whose candidates differ in outcome: {flip:.1%} (upper bound on where picking matters)', flush=True)

def rows(ks, onehot=False):
    X, Y, G, K = [], [], [], []
    for gi, k in enumerate(ks):
        d = P[k]
        for u, b in d['br'].items():
            j = d['names'].index(u); x = np.asarray(d['feats'][j], np.float32)
            if onehot: x = np.concatenate([x, np.eye(len(LADDER), dtype=np.float32)[LADDER.index(u)]])
            X.append(x); Y.append(b['y']); G.append(gi); K.append(u)
    return np.stack(X), np.array(Y, np.float32), np.array(G), K

def make_net(d_in): return nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2))
def fit(ks, mode, epochs=A.epochs):
    onehot = mode == 'ft_oh'; X, Y, G, _ = rows(ks, onehot)
    if mode == 'scratch':
        mu, sd = X.mean(0), X.std(0) + 1e-6; net = make_net(X.shape[1]); lr = 1e-3
    else:
        C = torch.load(A.pre, map_location='cpu', weights_only=False); mu, sd = np.asarray(C['mu'], np.float32), np.asarray(C['sd'], np.float32); net = make_net(int(C['d_in'])); net.load_state_dict(C['state']); lr = 3e-4
        if onehot:                                                                                 # widen the first layer with one-hot input columns (init 0, pretrained function unchanged)
            W = net[0].weight.data; net[0] = nn.Linear(W.shape[1] + len(LADDER), 256); net[0].weight.data.zero_(); net[0].weight.data[:, :W.shape[1]] = W; net[0].bias.data = C['state']['0.bias'].clone()
            mu, sd = np.r_[mu, np.zeros(len(LADDER), np.float32)], np.r_[sd, np.ones(len(LADDER), np.float32)]
    net = net.to(DEV); Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEV); Yt = torch.tensor(Y, device=DEV)
    pairs = np.array([(a, b) for g in np.unique(G) for a in np.where(G == g)[0] for b in np.where(G == g)[0] if Y[a] > Y[b]] or np.zeros((0, 2), int))
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
    for ep in range(epochs):
        net.train(); s = net(Xt)[:, 0]; l = nn.functional.binary_cross_entropy_with_logits(s, Yt)
        if len(pairs): l = l + A.pw * nn.functional.softplus(-(s[torch.as_tensor(pairs[:, 0], device=DEV)] - s[torch.as_tensor(pairs[:, 1], device=DEV)])).mean()
        opt.zero_grad(); l.backward(); opt.step()
    net.eval(); return net, mu, sd, onehot

def score(model, ks):
    net, mu, sd, onehot = model; X, Y, G, K = rows(ks, onehot)
    with torch.no_grad(): V = torch.sigmoid(net(torch.tensor((X - mu) / sd, dtype=torch.float32, device=DEV))[:, 0]).cpu().numpy()
    return V, Y, G, K

def evaluate(model, ks, lam=0.0, tag='', detail=False):
    V, Y, G, K = score(model, ks); c = n = 0; pk = []
    for gi, k in enumerate(ks):
        w = np.where(G == gi)[0]; d = P[k]
        for a in w:
            for b in w:
                if Y[a] > Y[b]: n += 1; c += (V[a] > V[b]) + 0.5 * (V[a] == V[b])
        sc = {K[j]: V[j] - lam * LADDER.index(K[j]) / 6 for j in w}; vp = max(sc, key=sc.get); lp = d['pick']
        pk.append((k, lp, vp))
    def agg(sel):
        L = [(P[k]['br'][lp], P[k]['br'][vp], lp != vp) for k, lp, vp in pk if sel(k)]
        if not L: return None
        r = {}
        for m in ('place', 'hit', 'safe'):
            a = np.array([x[0][m] for x in L], float); b = np.array([x[1][m] for x in L], float); dd = b - a
            bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
            r[m] = (a.mean(), b.mean(), dd.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
        r['n'] = len(L); r['moved'] = np.mean([x[2] for x in L]); return r
    groups = {'all': lambda k: True, 'trig': lambda k: P[k]['tag'].endswith('trig'), 'dwell': lambda k: P[k]['tag'].endswith('dwell'),
              'rest': lambda k: P[k]['tag'].endswith('rest'), 'door_dwell': lambda k: P[k]['tag'] == 'door_dwell'}
    R = {g: agg(f) for g, f in groups.items()}
    a = R['all']; r = dict(rank=c / max(n, 1), n_pairs=n, d=a['safe' if A.label == 'safe' else 'place'][2], groups=R)
    if tag:
        print(f"  {tag}: same-point ranking {r['rank']:.3f} (pairs {n})", flush=True)
        for g in (groups if detail else ['all']):
            x = R[g]
            if x is None: continue
            f = lambda m: f"{x[m][0]:.3f}->{x[m][1]:.3f} ({x[m][2]:+.3f} [{x[m][3]:+.3f},{x[m][4]:+.3f}])"
            print(f"    {g:10s} n={x['n']:3d} pick changed {x['moved']:.2f} | placed {f('place')} | hit {f('hit')} | placed and no hit {f('safe')}", flush=True)
    return r

res = {}
for mode in A.modes.split(','):
    # choose lambda by 5-fold CV on the training set (folds grouped by source-episode seed to avoid same-episode leakage)
    tr_seeds = sorted({P[k]['seed'] for k in tr}); folds = [tr_seeds[i::5] for i in range(5)]; best = (-1, 0.0)
    for lam in (0.0, 0.05, 0.1, 0.2, 0.4):
        vals = []
        for fs in folds:
            inner = [k for k in tr if P[k]['seed'] not in fs]; held = [k for k in tr if P[k]['seed'] in fs]
            if not held or not inner: continue
            vals.append(evaluate(fit(inner, mode), held, lam)['d'])
        if np.mean(vals) > best[0]: best = (np.mean(vals), lam)
    model = fit(tr, mode); print(f'[{mode}] 5-fold CV on train picked lambda = {best[1]} (in-fold value - ladder {best[0]:+.3f})', flush=True)
    r0 = evaluate(model, te, 0.0, f'{mode} lambda=0   test [label={A.label} noslow={A.noslow}]', detail=True); r1 = evaluate(model, te, best[1], f'{mode} lambda={best[1]} test [label={A.label} noslow={A.noslow}]', detail=True)
    res[mode] = dict(lam=best[1], test_lam0=r0, test_lam=r1)
json.dump(res, open(f'{A.root}/value4w_result_{A.label}_ns{A.noslow}.json', 'w'), indent=1, default=float)
if not A.save: sys.exit(0)
# save the head for closed-loop use: the mode with the best offline test "value - ladder" (retrained on all decision points)
bm = max(res, key=lambda m_: res[m_]['test_lam']['d']); model = fit(keys, bm); net, mu, sd, onehot = model
torch.save(dict(state={k: v.cpu() for k, v in net.state_dict().items()}, mu=mu, sd=sd, d_in=int(len(mu)), onehot=onehot, lam=res[bm]['lam'], mode=bm), A.save)
print(f'saved {A.save} (mode {bm}, lambda = {res[bm]["lam"]}, onehot {onehot})', flush=True); print('VALUE3_DONE')
