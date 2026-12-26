"""(2026-10-30) World-model backbone re-test (pre-registered protocol of 2026-10-30), step 2: training and testing.
Arms: W = two-stream world model (frozen V-JEPA2 video tokens + proprioception GRU -> fusion Transformer -> action-conditioned latent transition rolled 12 steps of 4 frames, each step reads out the hit + auxiliary prediction of the future end-effector / device angle / arm-to-device distance)
    W_phys = without the semantic stream; W+E = the latent state additionally gets an exposure token; E = the current exposure hazard head (36-D exposure + zeta, two-layer MLP, one per device).
Split: split==0 train (15% of the source episodes held out for early stopping), split==1 test; --loo X = train on the other two devices only and evaluate on the test set of X.
Usage: python wm_train.py --arm W --seed 0 [--loo door]   output $OUT/wm_retest/runs/<arm>_<loo|all>_s<seed>.npz (test-set predictions)"""
import os, sys, json, argparse, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from perceive_check import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True, choices=['W', 'W_phys', 'W+E', 'E', 'Wpre', 'WpreS', 'Wpre+E', 'WpreS+E', 'X', 'X+E', 'Xtrue']); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--loo', default='')
ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--bs', type=int, default=256); ap.add_argument('--patience', type=int, default=6)
ap.add_argument('--root', default=hb_out('wm_retest')); ap.add_argument('--pre_epochs', type=int, default=6); ap.add_argument('--dump_only', action='store_true'); ap.add_argument('--adapt', default=''); ap.add_argument('--frac', type=float, default=1.0); ap.add_argument('--lwf', type=float, default=1.0); A = ap.parse_args()
PRE = A.arm in ('Wpre', 'WpreS', 'Wpre+E', 'WpreS+E'); MARM = ('W+E' if A.arm.endswith('+E') else 'W') if PRE else A.arm   # (2026-10-31) Wpre+E: readout-style + exposure token (the pretraining set has no e; the token is fed 0 during pretraining)
                                        # Wpre = W + large-scale action-conditioned pretraining (improvement (1), wm_build_pre.py)
torch.manual_seed(A.seed); np.random.seed(A.seed); dev = torch.device('cuda')
D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True); M = np.load(f'{A.root}/meta_partial.npz')
N = len(D['H']); assert M['done'].all(), 'wm_build has not finished'
DEV = D['dev'].astype(str); SP = D['split']; SRC = D['src'].astype(str); H = D['H'].astype(np.float32)
E = np.concatenate([D['e'], D['zeta']], 1).astype(np.float32); ZETA = D['zeta'].astype(np.float32)
# ---- split ----
rng = np.random.RandomState(1234); tr_src = np.unique(SRC[SP == 0]); val_src = set(rng.choice(tr_src, int(round(0.15 * len(tr_src))), replace=False))
isval = np.array([s in val_src for s in SRC]); use = (DEV != A.loo) if A.loo else np.ones(N, bool)
TR = np.nonzero((SP == 0) & ~isval & use)[0]; VA = np.nonzero((SP == 0) & isval & use)[0]; TE = np.nonzero((SP == 1) & ((DEV == A.loo) if A.loo else True))[0]
tag = f"{A.arm}_{A.loo or 'all'}_s{A.seed}"; os.makedirs(f'{A.root}/runs', exist_ok=True)
print(tag, 'train', len(TR), 'val', len(VA), 'test', len(TE), flush=True)
def nz(x, idx): mu = x[idx].mean(0); sd = x[idx].std(0) + 1e-6; return ((x - mu) / sd).astype(np.float32)
if A.arm in ('X', 'X+E', 'Xtrue'):                                                           # improvement (2), exposure-style interface (wm_expo.py): the future end-effector path inside the exposure is replaced by the prediction of the world model Wpre with the same seed and split; Xtrue = true future (upper bound)
    xn = 'true' if A.arm == 'Xtrue' else 'wm_Wpre_%s_s%d' % (A.loo or 'all', A.seed); XW = np.load(f'{A.root}/expo/{xn}.npy')
    E = np.concatenate([XW, D['e'], D['zeta']], 1).astype(np.float32) if A.arm == 'X+E' else np.concatenate([XW, D['zeta']], 1).astype(np.float32)
if A.arm in ('E', 'X', 'X+E', 'Xtrue'):                                                      # recipe of the current head: one per device (with --loo, the two remaining devices are trained jointly), two-layer MLP
    class Head(nn.Module):
        def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
        def forward(s, x): return s.f(x).squeeze(-1)
    groups = [(TR, VA, TE)] if A.loo else [(TR[DEV[TR] == d], VA[DEV[VA] == d], TE[DEV[TE] == d]) for d in ('door', 'flap', 'hang')]
    P = np.zeros(N, np.float32)
    for tr, va, te in groups:
        X = nz(E, tr); Xt = torch.tensor(X, device=dev); yt = torch.tensor(H, device=dev); net = Head(X.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); best, bad, bst = -1, 0, None
        for ep in range(300):
            net.train(); perm = torch.tensor(tr, device=dev)[torch.randperm(len(tr), device=dev)]
            for i in range(0, len(perm), 256):
                b = perm[i:i + 256]; loss = F.binary_cross_entropy_with_logits(net(Xt[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
            if ep % 5 == 4:
                net.eval()
                with torch.no_grad(): a = roc_auc_score(H[va], torch.sigmoid(net(Xt[va])).cpu().numpy())
                if a > best: best, bad, bst = a, 0, {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 8: break
        net.load_state_dict(bst); net.eval()
        with torch.no_grad(): P[te] = torch.sigmoid(net(Xt[te])).cpu().numpy()
    np.savez(f'{A.root}/runs/{tag}.npz', idx=TE, p=P[TE]); print('test AUROC', round(roc_auc_score(H[TE], P[TE]), 4), 'RUN_DONE', tag); sys.exit()
# ---- world-model arms: data ----
FEAT = torch.from_numpy(np.load(f'{A.root}/feat.npy', mmap_mode='r')[:])                    # [N,2,64,1024] fp16, held in memory
eef0 = M['eef0']; act = M['act'].copy(); act[:, :, :3] -= eef0[:, None]; act = act * M['amask'][..., None]
PROP = nz(M['prop'].reshape(N, -1), TR).reshape(N, 16, 29); ACT = act.reshape(N, 8, 4 * 15)[:, :4]          # known command, 16 frames = the first 4 steps
amu, asd = ACT[TR].reshape(-1, 60).mean(0), ACT[TR].reshape(-1, 60).std(0) + 1e-6; ACT = ((ACT - amu) / asd).astype(np.float32)
fe = (M['f_eef'] - eef0[:, None]).reshape(N, 12, 4, 3)[:, :, -1]; fesd = fe[TR].reshape(-1, 3).std(0) + 1e-6; FE = (fe / fesd).astype(np.float32)
fc = M['f_coord'].reshape(N, 12, 4)[:, :, -1]; FC = ((fc - fc[TR].mean()) / (fc[TR].std() + 1e-6)).astype(np.float32)
fd = np.clip(M['f_dist'], 0, 0.3).reshape(N, 12, 4).min(-1); FD = ((fd - fd[TR].mean()) / (fd[TR].std() + 1e-6)).astype(np.float32)
FH = M['f_hit'].reshape(N, 12, 4).max(-1).astype(np.float32); EN = nz(E, TR); ZN = nz(ZETA, TR)
T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
TT = dict(prop=T(PROP), act=T(ACT), fe=T(FE), fc=T(FC), fd=T(FD), fh=T(FH), e=T(EN), z=T(ZN), H=T(H))
class WM(nn.Module):
    def __init__(s, arm, d=256):
        super().__init__(); s.arm = arm
        if arm != 'W_phys': s.sem = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d)); s.pos = nn.Parameter(torch.zeros(2, 64, d)); nn.init.normal_(s.pos, std=0.02)
        s.gru = nn.GRU(29, d, batch_first=True); s.ztok = nn.Linear(2, d); s.cls = nn.Parameter(torch.zeros(1, 1, d))
        if arm == 'W+E': s.etok = nn.Linear(38, d)
        s.fuse = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2)
        s.aenc = nn.Sequential(nn.Linear(61, d), nn.GELU(), nn.Linear(d, d)); s.cell = nn.GRUCell(d, d); s.res = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.h_hit = nn.Linear(d, 1); s.h_aux = nn.Linear(d, 5)                                 # end-effector 3 + device angle 1 + distance 1
    def forward(s, B):
        toks = [s.cls.expand(len(B['prop']), -1, -1), s.gru(B['prop'])[1][-1][:, None], s.ztok(B['z'])[:, None]]
        if s.arm == 'W+E': toks.append(s.etok(B['e'])[:, None])
        if s.arm != 'W_phys': toks.append((s.sem(B['feat'].float()) + s.pos).flatten(1, 2))
        h = s.fuse(torch.cat(toks, 1))[:, 0]; hits, aux, hs = [], [], []; h0 = h
        a = torch.cat([B['act'], torch.ones_like(B['act'][..., :1])], -1); a = torch.cat([a, torch.zeros(len(a), 8, 61, device=a.device)], 1)   # last 8 steps: command unknown (mask 0)
        for k in range(12):
            h = s.cell(s.aenc(a[:, k]), h); h = h + s.res(h); hs.append(h); hits.append(s.h_hit(h)); aux.append(s.h_aux(h))
        if getattr(s, 'keep', False): s.lat = (h0, torch.stack(hs, 1))
        return torch.cat(hits, 1), torch.stack(aux, 1)
net = WM(MARM).to(dev); opt = torch.optim.AdamW(net.parameters(), A.lr, weight_decay=0.05)
steps = A.epochs * math.ceil(len(TR) / A.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=steps, pct_start=0.05)
def batch(ix):
    B = {k: v[ix].to(dev, non_blocking=True) for k, v in TT.items()}
    if MARM != 'W_phys': B['feat'] = FEAT[ix].to(dev, non_blocking=True)
    return B
def risk(hl): return 1 - torch.exp(torch.sum(F.logsigmoid(-hl), 1))                         # P(hit at any step within 48 frames)
def predict(idx):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512): hl, _ = net(batch(torch.from_numpy(idx[i:i + 512]))); out.append(risk(hl).float().cpu())
    return torch.cat(out).numpy()
def dump_lat():                                                                              # (2026-10-31) dump latent states (fused h0 + the 12 rollout states, fp16) for the offline analyses "frozen backbone, learn the readout head only" and the control-source probe
    net.eval(); net.keep = True; L0, LS = [], []
    with torch.no_grad():
        for i in range(0, N, 512): net(batch(torch.arange(i, min(i + 512, N)))); L0.append(net.lat[0].half().cpu()); LS.append(net.lat[1].half().cpu())
    net.keep = False; np.savez(f'{A.root}/runs/{tag}_lat.npz', h0=torch.cat(L0).numpy(), hs=torch.cat(LS).numpy(), w=net.h_hit.weight.detach().float().cpu().numpy(), b=net.h_hit.bias.detach().float().cpu().numpy())
if A.adapt:                                                                                  # (2026-10-31) offline upper-bound check for C2: a strict leave-one-out backbone (never saw A.loo) gets a deployment-style update from the training samples of A.loo only; ro = readout head only / last = + last fusion layer / roll = + rollout modules; LwF distils the frozen starting point on the same batch inputs; reports test AUROC on the new device and on the old devices
    import copy; net.load_state_dict(torch.load(f'{A.root}/runs/{tag}.pt')['state']); old = copy.deepcopy(net).eval()
    otr = np.nonzero((SP == 1) & (DEV != A.loo))[0]; p0_new, p0_old = predict(TE), predict(otr)
    srcs = np.unique(SRC[(SP == 0) & (DEV == A.loo)]); rg = np.random.RandomState(100 + A.seed); rg.shuffle(srcs); k = max(2, int(round(A.frac * len(srcs)))); nv = max(1, int(round(0.15 * k)))
    atr = np.nonzero((SP == 0) & (DEV == A.loo) & np.isin(SRC, srcs[nv:k]))[0]; ava = np.nonzero((SP == 0) & (DEV == A.loo) & np.isin(SRC, srcs[:nv]))[0]
    mods = {'ro': [net.h_hit], 'last': [net.h_hit, net.fuse.layers[-1]], 'roll': [net.h_hit, net.aenc, net.cell, net.res]}[A.adapt]
    net.requires_grad_(False); [m.requires_grad_(True) for m in mods]; ps = [q for m in mods for q in m.parameters()]
    aopt = torch.optim.AdamW(ps, 1e-4, weight_decay=0.01); best, bad, bst = -1, 0, None
    for ep in range(60):
        net.eval()                                                                           # dropout off throughout; only the parameters of the selected modules receive gradients
        perm = torch.from_numpy(atr[np.random.permutation(len(atr))])
        for i in range(0, len(perm), A.bs):
            B = batch(perm[i:i + A.bs]); hl, aux = net(B); r = risk(hl).clamp(1e-6, 1 - 1e-6)
            with torch.no_grad(): ro = risk(old(B)[0]).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(r, B['H']) + 0.5 * F.binary_cross_entropy_with_logits(hl, B['fh']) + A.lwf * F.binary_cross_entropy(r, ro)
            aopt.zero_grad(); loss.backward(); aopt.step()
        pv = predict(ava); a = roc_auc_score(H[ava], pv) if len(np.unique(H[ava])) > 1 else 0
        if a > best: best, bad, bst = a, 0, {kk: v.clone() for kk, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6: break
    net.load_state_dict(bst); p1_new, p1_old = predict(TE), predict(otr)
    ao = lambda p: float(np.mean([roc_auc_score(H[otr][DEV[otr] == d], p[DEV[otr] == d]) for d in np.unique(DEV[otr])]))
    res = dict(arm=A.arm, loo=A.loo, seed=A.seed, adapt=A.adapt, frac=A.frac, lwf=A.lwf, n_train=int(len(atr)), new_before=round(float(roc_auc_score(H[TE], p0_new)), 4), new_after=round(float(roc_auc_score(H[TE], p1_new)), 4), old_before=round(ao(p0_old), 4), old_after=round(ao(p1_old), 4))
    os.makedirs(f'{A.root}/adapt', exist_ok=True); json.dump(res, open(f'{A.root}/adapt/{tag}_{A.adapt}_f{A.frac}_l{A.lwf}.json', 'w')); print('ADAPT_DONE', res); sys.exit()
if A.dump_only: net.load_state_dict(torch.load(f'{A.root}/runs/{tag}.pt')['state']); dump_lat(); print('LAT_DONE', tag); sys.exit()   # for an already trained arm, only dump the latent states
if PRE:                                                                                      # stage 1: learn dynamics on the pretraining set (auxiliary prediction + per-step hit + 48-frame hit); normalisation reuses the statistics of the labelled training set
    Q = np.load(f'{A.root}/pre/meta.npz'); assert Q['done'].all(), 'wm_build_pre has not finished'; NP = len(Q['done']); QF = np.load(f'{A.root}/pre/feat.npy', mmap_mode='r')
    PK = np.arange(NP)
    if A.arm.startswith('WpreS') and A.loo:                                                           # (2026-10-30) fix: the leave-one-out pretraining of Wpre contained episodes of the held-out device (with per-step hit targets), so the hold-out was not clean; WpreS = the device is removed from pretraining as well
        pdev = np.array([os.path.basename(x.split('|')[0]).split('_')[0] for x in np.load(f'{A.root}/pre/plan.npy')]); PK = np.nonzero(pdev != A.loo)[0]
        print('strict LOO: pretrain drops', int((pdev == A.loo).sum()), 'samples of', A.loo, flush=True)
    qa = Q['act'].copy(); qa[:, :, :3] -= Q['eef0'][:, None]; qa = (qa * Q['amask'][..., None]).reshape(NP, 8, 60)[:, :4]
    pm, ps = M['prop'].reshape(N, -1)[TR].mean(0), M['prop'].reshape(N, -1)[TR].std(0) + 1e-6
    qfe = (Q['f_eef'] - Q['eef0'][:, None]).reshape(NP, 12, 4, 3)[:, :, -1] / fesd; qfc = (Q['f_coord'].reshape(NP, 12, 4)[:, :, -1] - fc[TR].mean()) / (fc[TR].std() + 1e-6)
    qfd = (np.clip(Q['f_dist'], 0, 0.3).reshape(NP, 12, 4).min(-1) - fd[TR].mean()) / (fd[TR].std() + 1e-6); qfh = Q['f_hit'].reshape(NP, 12, 4).max(-1)
    ZM, ZS = ZETA[TR].mean(0), ZETA[TR].std(0) + 1e-6
    QT = dict(prop=T(((Q['prop'].reshape(NP, -1) - pm) / ps).reshape(NP, 16, 29).astype(np.float32)), act=T(((qa - amu) / asd).astype(np.float32)), fe=T(qfe.astype(np.float32)), fc=T(qfc.astype(np.float32)),
              fd=T(qfd.astype(np.float32)), fh=T(qfh.astype(np.float32)), z=T(((Q['zeta'] - ZM) / ZS).astype(np.float32)), H=T(qfh.max(1).astype(np.float32)))
    popt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05); psteps = A.pre_epochs * math.ceil(len(PK) / A.bs); psch = torch.optim.lr_scheduler.OneCycleLR(popt, 3e-4, total_steps=psteps, pct_start=0.05)
    print('pretrain samples', len(PK), 'hit rate', round(float(qfh.max(1).mean()), 3), flush=True)
    for ep in range(A.pre_epochs):
        net.train(); perm = PK[np.random.permutation(len(PK))]
        for i in range(0, len(PK), A.bs):
            ix = np.sort(perm[i:i + A.bs]); B = {k: v[ix].to(dev, non_blocking=True) for k, v in QT.items()}
            if MARM == 'W+E': B['e'] = torch.zeros(len(ix), 38, device=dev)
            B['feat'] = torch.from_numpy(QF[ix]).to(dev, non_blocking=True)
            hl, aux = net(B); r = risk(hl).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(r, B['H']) + 0.5 * F.binary_cross_entropy_with_logits(hl, B['fh']) + 0.5 * (F.mse_loss(aux[..., :3], B['fe']) + F.mse_loss(aux[..., 3], B['fc']) + F.mse_loss(aux[..., 4], B['fd']))
            popt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); popt.step(); psch.step()
        pv = predict(VA); a = np.mean([roc_auc_score(H[VA][DEV[VA] == d], pv[DEV[VA] == d]) for d in np.unique(DEV[VA])])
        print(f'pre ep {ep} loss {loss.item():.3f} val AUROC (zero-shot on labeled val) {a:.4f}', flush=True)
    opt = torch.optim.AdamW(net.parameters(), A.lr / 2, weight_decay=0.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr / 2, total_steps=steps, pct_start=0.05)   # stage 2: fine-tune on the counterfactual labels at half the learning rate
best, bad, bst, t0 = -1, 0, None, time.time()
for ep in range(A.epochs):
    net.train(); perm = torch.from_numpy(TR[np.random.permutation(len(TR))])
    for i in range(0, len(perm), A.bs):
        B = batch(perm[i:i + A.bs]); hl, aux = net(B); r = risk(hl).clamp(1e-6, 1 - 1e-6)
        l_H = F.binary_cross_entropy(r, B['H']); l_step = F.binary_cross_entropy_with_logits(hl, B['fh'])
        l_aux = F.mse_loss(aux[..., :3], B['fe']) + F.mse_loss(aux[..., 3], B['fc']) + F.mse_loss(aux[..., 4], B['fd'])
        loss = l_H + 0.5 * l_step + 0.5 * l_aux; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
    pv = predict(VA); a = np.mean([roc_auc_score(H[VA][DEV[VA] == d], pv[DEV[VA] == d]) for d in np.unique(DEV[VA])])
    print(f'ep {ep} loss {loss.item():.3f} (H {l_H.item():.3f} aux {l_aux.item():.3f}) val AUROC {a:.4f} {(time.time() - t0) / 60:.1f} min', flush=True)
    if a > best: best, bad, bst = a, 0, {k: v.clone() for k, v in net.state_dict().items()}
    else:
        bad += 1
        if bad >= A.patience: break
net.load_state_dict(bst); pt = predict(TE)
def predict_disp(idx):                                                                        # interface of improvement (2): future end-effector displacement predicted by the world model (relative to the decision frame, metres), 12 steps x 3, used by the exposure-style interface wm_expo.py
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512): _, aux = net(batch(torch.from_numpy(idx[i:i + 512]))); out.append(aux[..., :3].float().cpu())
    return (torch.cat(out).numpy() * fesd).astype(np.float32)
torch.save(dict(state=bst, arm=A.arm, loo=A.loo, seed=A.seed), f'{A.root}/runs/{tag}.pt')
if PRE: dump_lat()
np.savez(f'{A.root}/runs/{tag}.npz', idx=TE, p=pt, best_val=best, disp_all=predict_disp(np.arange(N))); print('test AUROC', round(roc_auc_score(H[TE], pt), 4), 'RUN_DONE', tag)
