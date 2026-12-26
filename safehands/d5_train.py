"""D5 training (2026-10-12): train (encoder, ICSM decoder, consequence head) on the samples of d5_dataset.py, four-arm comparison (paper IV-A):
  A  = ICSM: phi + q + d_dev + eta + last 5 action chunks (GRU) -> z; the decoder predicts from [z, u] the 3 action chunks after hand-back + stall/drop within W chunks after hand-back; consequence head f(z,u).
  Bp = nominal self-model: same as A but without the intervention history eta.
  C  = static readout: phi + q + d_dev -> z (no action history, no eta, no decoder), plus u embedding; "no rollout".
  D  = geometry MLP: d_dev + d_geo + eef proprio (q) + eta -> z (no vision), privileged-geometry upper-bound control.
Consequence head (paper IV-B): N x 3 grid softmax (+1 "not terminated within horizon" class), structural zero f_{tau,F_hb}(z,continue/onset) = -inf; censored likelihood + hit BCE.
Split: split 0 train (15% of seeds held out internally for validation/early stopping), 1 calibration (predictions only, for d5_gate.py), 2 test.
Metrics: pairwise ranking accuracy of candidates within a fork point on the test set (Y ranked by P_hat_P), AUROC/Brier of Y, hit AUROC, AUROC of F_hb (intervention branches).
Usage: python d5_train.py --data output/d5/dataset.npz --arm A [--epochs 300] [--out output/d5/run_A]
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('d5/dataset.npz')); ap.add_argument('--arm', default='A', choices=['A', 'Bp', 'C', 'D', 'I'])
ap.add_argument('--epochs', type=int, default=300); ap.add_argument('--bs', type=int, default=256); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
ap.add_argument('--zdim', type=int, default=256); ap.add_argument('--out', default=''); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--lam-s', type=float, default=1.0, help='ICSM decoder loss weight')
ap.add_argument('--obs-dev', type=int, default=0, help='(2026-10-15) spec-free: keep only observable state in the device descriptor (angle/active/frames since onset/moving/onset point), drop the type one-hot, trigger line xt and swing-out duration D')
ap.add_argument('--no-priv-dev', action='store_true', help='de-privileged ablation: d_dev keeps only the device type one-hot (no dev_coord/active/since/spec)')
ap.add_argument('--dropout', type=float, default=0.2); ap.add_argument('--noise', type=float, default=0.1, help='Gaussian noise added to continuous features during training (standardized units)'); ap.add_argument('--patience', type=int, default=40)
ap.add_argument('--no-sched', type=int, default=1, help='(2026-10-15) drop the schedule one-hot from the device descriptor (unknown at deployment)')
ap.add_argument('--rank-w', type=float, default=1.0, help='(2026-10-15) weight of the pairwise ranking loss within a fork point (hit logit and placed logit), 0=off')
ap.add_argument('--hb-data', default=hb_out('d5/hb_dataset.npz'), help='(2026-10-15) hand-back-moment samples (d5_hb_dataset.py); the decoder trains only on these; empty = old convention')
ap.add_argument('--cand-feat', type=int, default=0, help='(2026-10-15) feed candidate geometry features to the consequence head (default off since 2026-10-15: relies on xt and an x-axis assumption, not general, ablation only) (end-effector position relative to the trigger line after executing the candidate)')
ap.add_argument('--model-from', default='', help='directory to read model.pt from in predict-only mode (default OUT)')
ap.add_argument('--predict-only', action='store_true', help='no training: load weights from OUT/model.pt and only regenerate pred_*.npz and result.json under the current dataset split (used after the 2026-10-13 split fix)')
A = ap.parse_args(); torch.manual_seed(A.seed); np.random.seed(A.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT = A.out or hb_out(f'd5/run_{A.arm}'); os.makedirs(OUT, exist_ok=True)
Z = np.load(A.data, allow_pickle=True); N = int(Z['N']); NK = 10; HS = {0: 0, 1: 1, 3: 2, 5: 3, 8: 4}
LADDER = ['slow', 'stop', 'lift', 'back2', 'back5', 'back10', 'back15', 'release']          # authority order (for the gate; only stored here)

def f32(k): return torch.tensor(np.asarray(Z[k], np.float32))
phi, q, Ah, Am, dd, dg, eta, Ap, Apm = (f32(k) for k in ('phi', 'q', 'A_hist', 'A_mask', 'd_dev', 'd_geo', 'eta', 'A_post', 'A_post_mask'))
Sp, Sm, Hp = (f32(k) if k in Z.files else torch.zeros(len(phi), N, 21 if k == 'S_post' else 1).squeeze(-1) for k in ('S_post', 'S_mask', 'H_post'))
if A.no_sched: dd[:, 6:9] = 0
if A.obs_dev: dd[:, 3:11] = 0
if A.no_priv_dev: dd = torch.cat([torch.zeros_like(dd[:, :3]), dd[:, 3:6], torch.zeros_like(dd[:, 6:])], 1)
n_main = len(phi); HB = np.load(A.hb_data, allow_pickle=True) if (A.hb_data and os.path.exists(A.hb_data) and not A.predict_only) else None
if HB is not None:
    hb_dd = torch.tensor(np.asarray(HB['d_dev'], np.float32))
    if A.no_sched: hb_dd[:, 6:9] = 0
    if A.obs_dev: hb_dd[:, 3:11] = 0
    if A.no_priv_dev: hb_dd = torch.cat([torch.zeros_like(hb_dd[:, :3]), hb_dd[:, 3:6], torch.zeros_like(hb_dd[:, 6:])], 1)
    nh = len(HB['seed']); cat = lambda a, b: torch.cat([a, b], 0)
    phi, q, Ah, Am, dd, eta = (cat(a, torch.tensor(np.asarray(HB[k], np.float32))) if k != 'd_dev' else cat(a, hb_dd) for a, k in ((phi, 'phi'), (q, 'q'), (Ah, 'A_hist'), (Am, 'A_mask'), (dd, 'd_dev'), (eta, 'eta')))
    dg = cat(dg, torch.zeros(nh, dg.shape[1])); Ap = cat(Ap, torch.tensor(np.asarray(HB['A_post'], np.float32))); Apm = cat(Apm, torch.tensor(np.asarray(HB['A_post_mask'], np.float32)))
    Sp = cat(Sp, torch.zeros(nh, *Sp.shape[1:])) if Sp.ndim > 1 else Sp; Sm = cat(Sm, torch.zeros(nh, *Sm.shape[1:])); Hp = cat(Hp, torch.zeros(nh, *Hp.shape[1:]))
print(f'main samples {n_main}, hand-back samples {0 if HB is None else len(HB["seed"])}', flush=True)
def ext(arr, fill):                                                                     # placeholder labels for hand-back samples (excluded from the consequence-head loss)
    arr = np.asarray(arr); return arr if HB is None else np.concatenate([arr, np.full(len(HB['seed']), fill, dtype=arr.dtype)])
k_idx = torch.tensor(ext(Z['k'], 0).astype(np.int64)); h_idx = torch.tensor([HS[int(h)] for h in ext(Z['h'], 0)]); H = torch.tensor(ext(Z['H'], 0).astype(np.float32)); T = torch.tensor(ext(Z['T'], 1).astype(np.int64)); E = torch.tensor(ext(Z['E'], 0).astype(np.int64)); delta = torch.tensor(ext(Z['delta'], 0).astype(np.float32)); Y = torch.tensor(ext(Z['Y'], 0).astype(np.float32))
is_hb = torch.zeros(len(k_idx)); is_hb[n_main:] = 1
stall_post = torch.tensor(np.concatenate([np.asarray(Z['stall_post'], np.float32)] + ([np.asarray(HB['stall_post'], np.float32)] if HB is not None else [])))
drop_post = torch.tensor(np.concatenate([np.asarray(Z['drop_post'], np.float32)] + ([np.asarray(HB['drop_post'], np.float32)] if HB is not None else [])))
split = ext(Z['split'], 0).astype(np.int8); seeds = ext(Z['seed'], 0)
if HB is not None: split[n_main:] = HB['split']; seeds[n_main:] = HB['seed']
pts = np.array([f'{s}|{b}' for s, b in zip(Z['src'], Z['block'])] + ([f'HB|{s}|{b}' for s, b in zip(HB['src'], HB['block'])] if HB is not None else []))
is_int = (k_idx >= 1) & (k_idx <= 8)
from d5_models import cand_feats
cf = cand_feats(q[:, 31:34], Ah[:, 4], dd[:, 9], dd[:, 0], k_idx, h_idx) if A.cand_feat else torch.zeros(len(k_idx), 0)
# internal validation: hold out 15% of training seeds
tr_seeds = sorted(set(seeds[split == 0].tolist())); rng = np.random.default_rng(A.seed); val_seeds = set(rng.choice(tr_seeds, size=max(1, int(0.15 * len(tr_seeds))), replace=False).tolist()) if tr_seeds else set()
idx_tr = np.where((split == 0) & ~np.isin(seeds, list(val_seeds)))[0]; idx_va = np.where((split == 0) & np.isin(seeds, list(val_seeds)))[0]; idx_cal = np.where(split == 1)[0]; idx_te = np.where((split == 2) & (np.arange(len(split)) < n_main))[0]; idx_hb_te = np.where((split == 2) & (np.arange(len(split)) >= n_main))[0]
idx_va = idx_va[idx_va < n_main]
# pairwise ranking groups within a fork point (training set, main samples only)
GROUPS = {}
for i in idx_tr[idx_tr < n_main]: GROUPS.setdefault(pts[i], []).append(int(i))
GROUPS = [np.array(g) for g in GROUPS.values() if len(g) >= 2]
# standardization (training-set statistics)
def norm_stats(x, idx): mu = x[idx].mean(0, keepdim=True); sd = x[idx].std(0, keepdim=True) + 1e-6; return mu, sd
ST = {n: norm_stats(x, idx_tr) for n, x in (('phi', phi), ('q', q), ('dd', dd), ('dg', dg), ('eta', eta))}
if A.cand_feat: ST['cf'] = norm_stats(cf, idx_tr[idx_tr < n_main])
Ast_mu, Ast_sd = Ah[idx_tr][Am[idx_tr] > 0].reshape(-1, 15).mean(0), Ah[idx_tr][Am[idx_tr] > 0].reshape(-1, 15).std(0) + 1e-6
Sp_mu, Sp_sd = (Sp[idx_tr][Sm[idx_tr] > 0].mean(0), Sp[idx_tr][Sm[idx_tr] > 0].std(0) + 1e-6) if Sp.ndim == 3 and (Sm[idx_tr] > 0).any() else (torch.zeros(21), torch.ones(21))
CKPT = torch.load(f'{A.model_from or (A.out or hb_out(f"d5/run_{A.arm}"))}/model.pt', map_location='cpu', weights_only=False) if A.predict_only else None
if CKPT is not None: ST = CKPT['stats']; Ast_mu, Ast_sd = CKPT['Ast']; N = int(CKPT['N'])
if CKPT is not None and not CKPT.get('cand_feat', False): cf = torch.zeros(len(k_idx), 0)      # (2026-10-13) in predict-only mode use the training-time standardization statistics and grid N (the dataset may have no training samples and a different horizon)
def nz(n, x): mu, sd = ST[n]; return (x - mu) / sd
X = dict(cf=(nz('cf', cf) if cf.shape[1] else cf), phi=nz('phi', phi), q=nz('q', q), dd=nz('dd', dd), dg=nz('dg', dg), eta=nz('eta', eta), Ah=(Ah - Ast_mu) / Ast_sd * Am[..., None, None], Am=Am, Ap=(Ap - Ast_mu) / Ast_sd, Apm=Apm, Sp=((Sp - Sp_mu) / Sp_sd if Sp.ndim == 3 else Sp), Sm=Sm, Hp=Hp,
         k=k_idx, h=h_idx, H=H, T=T, E=E, delta=delta, Y=Y, sp=stall_post, dp=drop_post, isint=is_int.float(), ishb=is_hb)
X = {kk: v.to(dev) for kk, v in X.items()}

DP, DQ, DD, DG, DE = phi.shape[1], q.shape[1], dd.shape[1], dg.shape[1], eta.shape[1]
DIMS = dict(DC=int(cf.shape[1]), DP=DP, DQ=DQ, DD=DD, DG=DG, DE=DE, N=N, NK=NK, DS=int(Sp.shape[-1]) if Sp.ndim == 3 else 21)
from d5_models import Net

def losses(net, B):
    z, grid, hit, dec = net(B); logp = F.log_softmax(grid, 1); lp3 = logp[:, :N * 3].reshape(-1, N, 3)
    # terminated: log p(T,E); censored: log S(T) = log(sum_{tau>T} p + p_beyond)
    lp_event = lp3[torch.arange(len(B['T'])), B['T'] - 1, B['E']]
    cum = torch.logcumsumexp(torch.logsumexp(lp3, 2).flip(1), 1).flip(1)                               # cum[:,t] = log sum_{tau>=t+1} p(tau,.)
    beyond = logp[:, -1]; T_ = B['T']
    surv = torch.where(T_ < N, torch.logaddexp(torch.gather(cum, 1, T_.clamp(max=N - 1)[:, None]).squeeze(1), beyond), beyond)   # tau > T  (T is 1-based)
    mm = 1 - B['ishb']; nm = mm.sum().clamp(min=1)                                           # hand-back samples excluded from the consequence-head loss
    nll = -((B['delta'] * lp_event + (1 - B['delta']) * surv) * mm).sum() / nm; l_hit = (F.binary_cross_entropy_with_logits(hit, B['H'], reduction='none') * mm).sum() / nm
    out = dict(nll=nll, hit=l_hit); tot = nll + l_hit
    if dec is not None:
        dm = B['ishb'] if HB is not None else torch.ones_like(B['ishb'])                       # (2026-10-15) the decoder uses only hand-back-moment samples (as deployed)
        ap = dec[:, :720].reshape(-1, 3, 16, 15); m = B['Apm'][..., None, None] * dm[:, None, None, None]
        l_act = ((ap - B['Ap']).abs() * m).sum() / (m.sum() * 240 + 1e-6); nd = dm.sum().clamp(min=1)
        l_sd = ((F.binary_cross_entropy_with_logits(dec[:, 720], B['sp'], reduction='none') + F.binary_cross_entropy_with_logits(dec[:, 721], B['dp'], reduction='none')) * dm).sum() / nd
        out.update(act=l_act, sd=l_sd); tot = tot + A.lam_s * (l_act + 0.5 * l_sd)
    if net.arm == 'I':                                                                      # rollout arm: per-chunk state L1 + per-chunk hit BCE ("world" supervision for the imagined rollout)
        st, hs = net._extra; m = B['Sm'][..., None]
        l_state = ((st - B['Sp']).abs() * m).sum() / (m.sum() * st.shape[-1] + 1e-6); l_hitt = F.binary_cross_entropy(hs, B['Hp'])
        out.update(state=l_state, hit_t=l_hitt); tot = tot + A.lam_s * l_state + 0.5 * l_hitt
    out['tot'] = tot; return out

def rank_loss(net, G=48):
    """Within a fork point: for two branches with different hit, require the hit logits to be ordered correctly; for two branches with different placed, require the placed logits to be ordered correctly (logistic pairwise loss)"""
    gi = np.random.choice(len(GROUPS), size=min(G, len(GROUPS)), replace=False); idx = np.concatenate([GROUPS[g] for g in gi]); gid = np.concatenate([np.full(len(GROUPS[g]), j) for j, g in enumerate(gi)])
    B = {kk: v[idx] for kk, v in X.items()}; _, grid, hit, _ = net(B); p = F.softmax(grid, 1)[:, :N * 3].reshape(-1, N, 3)[:, :, 0].sum(1).clamp(1e-5, 1 - 1e-5); lp = torch.log(p) - torch.log1p(-p)
    g = torch.tensor(gid, device=dev); same = (g[:, None] == g[None, :]); L = 0.; n = 0
    for s, y in ((hit, B['H']), (lp, B['Y'])):
        d = y[:, None] - y[None, :]; msk = same & (d > 0)
        if msk.any(): L = L + F.softplus(-(s[:, None] - s[None, :])[msk]).mean(); n += 1
    return L / max(n, 1)

@torch.no_grad()
def predict(net, idx):
    net.eval(); P = []
    for i in range(0, len(idx), 2048):
        B = {kk: v[idx[i:i + 2048]] for kk, v in X.items()}; z, grid, hit, dec = net(B); p = F.softmax(grid, 1)[:, :N * 3].reshape(-1, N, 3)
        P.append(dict(P_place=p[:, :, 0].sum(1).cpu().numpy(), P_stall=p[:, :, 1].sum(1).cpu().numpy(), P_fhb=p[:, :, 2].sum(1).cpu().numpy(), q_hit=torch.sigmoid(hit).cpu().numpy(),
                      S=(1 - p.sum((1, 2))).cpu().numpy(), ET=(p.sum(2) * torch.arange(1, N + 1, device=p.device)).sum(1).cpu().numpy()))
    return {kk: np.concatenate([d[kk] for d in P]) for kk in P[0]}

def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or (~y).any() == False or not y.any(): return float('nan')
    r = s.argsort().argsort().astype(float); pos = r[y]; return float((pos.sum() - y.sum() * (y.sum() - 1) / 2) / (y.sum() * (~y).sum()))
def pair_rank_acc(P, idx, by):
    """Pairwise ranking of candidates within a fork point: fraction of candidate pairs with different Y at the same point whose P_place order is correct"""
    ok = n = 0
    for p in set(by[idx]):
        ii = idx[by[idx] == p]; y = Y.cpu().numpy()[ii]; s = P[np.searchsorted(idx, ii)] if False else P[[int(np.where(idx == j)[0][0]) for j in ii]]
        for a in range(len(ii)):
            for b in range(a + 1, len(ii)):
                if y[a] != y[b]: n += 1; ok += int((s[a] > s[b]) == (y[a] > y[b])) if s[a] != s[b] else 0.5
    return ok / n if n else float('nan'), n

net = Net(A.arm, A.zdim, DIMS, p_drop=A.dropout).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=A.wd); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.epochs)
best = (1e9, None); best_ep = 0; t_ = time.time(); log = []
for ep in (range(A.epochs) if not A.predict_only else []):
    net.train(); perm = np.random.permutation(idx_tr); agg = {}
    for i in range(0, len(perm), A.bs):
        B = {kk: v[perm[i:i + A.bs]] for kk, v in X.items()}
        if A.noise > 0: B = {kk: (v + A.noise * torch.randn_like(v) if kk in ('phi', 'q', 'dd', 'dg', 'eta') else v) for kk, v in B.items()}
        L = losses(net, B)
        if A.rank_w > 0 and len(GROUPS): L['rank'] = rank_loss(net); L['tot'] = L['tot'] + A.rank_w * L['rank']
        opt.zero_grad(); L['tot'].backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        for kk, v in L.items(): agg[kk] = agg.get(kk, 0) + float(v) * len(B['T'])
    sched.step(); net.eval()
    with torch.no_grad(): Lv = losses(net, {kk: v[idx_va] for kk, v in X.items()}) if len(idx_va) else {'tot': torch.tensor(0.), 'nll': torch.tensor(0.)}
    va = float(Lv['nll'] + Lv['hit']) if 'hit' in Lv else float(Lv['tot'])
    if va < best[0]: best = (va, {kk: v.detach().clone() for kk, v in net.state_dict().items()}); torch.save(net.state_dict(), f'{OUT}/best.pt'); best_ep = ep
    if ep - best_ep > A.patience: print(f'early stop at ep {ep} (best ep {best_ep})', flush=True); break
    log.append({kk: v / len(perm) for kk, v in agg.items()} | dict(ep=ep, val=va))
    if ep % 20 == 0 or ep == A.epochs - 1: print(f'ep {ep} ' + ' '.join(f'{kk} {v/len(perm):.3f}' for kk, v in agg.items()) + f' | val {va:.3f} | {time.time()-t_:.0f}s', flush=True)
if A.predict_only: best = (float('nan'), {kk: v.to(dev) for kk, v in CKPT['state'].items()})
net.load_state_dict(best[1])
res = dict(arm=A.arm, n_train=len(idx_tr), n_val=len(idx_va), n_cal=len(idx_cal), n_test=len(idx_te), best_val=float(best[0]), best_ep=best_ep, epochs=A.epochs, no_priv_dev=A.no_priv_dev, dropout=A.dropout, noise=A.noise)
Ycpu, Hcpu, Ecpu, dcpu, intc = Y.cpu().numpy(), H.cpu().numpy(), E.cpu().numpy(), delta.cpu().numpy(), is_int.cpu().numpy()
for name, idx in (('test', idx_te), ('cal', idx_cal), ('val', idx_va)):
    if not len(idx): continue
    P = predict(net, idx); acc, npair = pair_rank_acc(P['P_place'], idx, pts)
    res[name] = dict(pair_rank_acc=acc, n_pairs=npair, auroc_Y=auroc(Ycpu[idx], P['P_place']), brier_Y=float(((P['P_place'] - Ycpu[idx]) ** 2).mean()), auroc_H=auroc(Hcpu[idx], P['q_hit']),
                     auroc_Fhb=auroc((Ecpu[idx] == 2) & (dcpu[idx] == 1), P['P_fhb']) if intc[idx].any() else float('nan'), Y_rate=float(Ycpu[idx].mean()), H_rate=float(Hcpu[idx].mean()))
    np.savez_compressed(f'{OUT}/pred_{name}.npz', idx=idx, **P)
json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1, ensure_ascii=False); json.dump(log, open(f'{OUT}/log.json', 'w'))
if HB is not None and len(idx_hb_te) and hasattr(net, 'dec'):
    with torch.no_grad():
        B = {kk: v[idx_hb_te] for kk, v in X.items()}; _, _, _, dec = net(B); pb = (1 - (1 - torch.sigmoid(dec[:, 720])) * (1 - torch.sigmoid(dec[:, 721]))).cpu().numpy()
    yb = ((B['sp'] + B['dp']) > 0).cpu().numpy(); res['hb_test'] = dict(n=int(len(idx_hb_te)), bad_rate=float(yb.mean()), auroc_bad=auroc(yb, pb))
    json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1, ensure_ascii=False)
torch.save(dict(cand_feat=bool(A.cand_feat), state=best[1], arm=A.arm, zdim=A.zdim, dims=DIMS, no_priv_dev=A.no_priv_dev, no_sched=bool(A.no_sched), obs_dev=bool(A.obs_dev), stats={kk: (m.cpu(), s.cpu()) for kk, (m, s) in ST.items()}, Ast=(Ast_mu.cpu(), Ast_sd.cpu()), N=N), f'{OUT}/model.pt')
print(json.dumps(res, ensure_ascii=False, indent=1)); print('TRAIN_DONE', flush=True)
