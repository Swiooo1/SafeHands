"""(2026-10-22) Offline screening of C2 learners: replay "end-of-episode update" learner variants on the rebuilt online-stream windows; after each episode evaluate AUROC / recall at matched alarm rate on the fixed ground-truth set (hang test split).
Variants: init {cold, warm (leave-one-out head / leave-one-out pretraining)} x target {bin, dist (multi-task: hit BCE + min-distance Huber)} x mem {fifo, strat (stratified reservoir: hit/near/far)}
     x upd {ep20 (20 epochs per episode), st100 (100 steps per episode)} x lab {drop, hv1 (hindsight v1: predicted distance at decision time), hv2 (hindsight v2: chained intent-path distance)}
Blocked windows keep the recorded blocking (censoring fixed); learner variants do not change the blocking -- this is a screening approximation, to be confirmed in the closed loop.
Usage: python c2_offline_cl.py --streams hb_out('c2_online/_windows/TA2_TA_hind_s*.npz') --out <json> [--grid all|small]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, json, argparse, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
from perceive_check import roc_auc_score
torch.set_num_threads(1)
ap = argparse.ArgumentParser(); ap.add_argument('--streams', required=True); ap.add_argument('--out', required=True); ap.add_argument('--dev', default='hang')
ap.add_argument('--grid', default='all'); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--lwf', type=float, default=1.0); ap.add_argument('--procs', type=int, default=8); ap.add_argument('--mhind', type=float, default=0.05); A = ap.parse_args()
DM = 0.30                                                                                  # upper bound for distance regression (m)
Z = np.load(hb_out('c2/dataset_rt400f.npz'), allow_pickle=True); DMIN = np.load(hb_out('c2/dataset_rt400f_dmin.npy'))
XA = np.concatenate([Z['e'], Z['zeta']], 1).astype(np.float32); HA = Z['H'].astype(int); DEV = Z['dev'].astype(str); SPL = Z['split']
te = (SPL == 1) & (DEV == A.dev); Xte, Hte = XA[te], HA[te]
ref = torch.load(hb_out(f'c2/heads_rt400f/hem_{A.dev}.pt'), map_location='cpu', weights_only=False); loo = torch.load(hb_out(f'c2/heads_rt400f_loo/hem_{A.dev}.pt'), map_location='cpu', weights_only=False)
MU, SD = loo['mu'].astype(np.float32), loo['sd'].astype(np.float32)
class Head(nn.Module):
    def __init__(s, d, nout=1, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, nout))
    def forward(s, x): return s.f(x)
def scores(net, X):
    net.eval()
    with torch.no_grad():
        o = net(torch.tensor((X - MU) / SD))
        return (1 - torch.sigmoid(o[:, 1])).numpy() if getattr(net, 'donly', False) else torch.sigmoid(o[:, 0]).numpy()
def ref_alarm():
    n = Head(38); n.load_state_dict(ref['state']); n.eval()
    with torch.no_grad(): p = torch.sigmoid(n(torch.tensor((Xte - ref['mu']) / ref['sd']))[:, 0]).numpy()
    return float((p >= 0.5).mean())
ALARM = ref_alarm()
def evaluate(net):
    p = scores(net, Xte); thr = np.quantile(p, 1 - ALARM); return float(roc_auc_score(Hte, p)), float((p[Hte == 1] >= thr).mean()), float((p[Hte == 1] >= 0.5).mean()), float((p >= 0.5).mean())
def loss_fn(net, X, Y, D, target, T=None):
    out = net(X); l = nn.functional.binary_cross_entropy_with_logits(out[:, 0], Y)
    if target == 'lwf' and T is not None: l = l + A.lwf * nn.functional.binary_cross_entropy_with_logits(out[:, 0], T)   # distillation to the soft labels of the starting head (LwF)
    if target == 'donly':
        m = ~torch.isnan(D); l = nn.functional.smooth_l1_loss(torch.sigmoid(out[m, 1]), torch.clamp(D[m], 0, DM) / DM) if m.any() else l * 0
    if target == 'dist':
        m = ~torch.isnan(D); 
        if m.any(): l = l + nn.functional.smooth_l1_loss(torch.sigmoid(out[m, 1]), torch.clamp(D[m], 0, DM) / DM)
    return l
def train(net, opt, MX, MY, MD, target, upd, MT=None):
    if len(MY) < 8 or (target != 'donly' and not (0 < sum(MY) < len(MY))): return
    X = torch.tensor((np.array(MX, np.float32) - MU) / SD); Y = torch.tensor(np.array(MY, np.float32)); D = torch.tensor(np.array(MD, np.float32)); net.train()
    T = torch.tensor(np.array(MT, np.float32)) if MT is not None else None
    if upd == 'ep20':
        for _ in range(20):
            perm = torch.randperm(len(X))
            for b0 in range(0, len(X), 128): bb = perm[b0:b0 + 128]; opt.zero_grad(); loss_fn(net, X[bb], Y[bb], D[bb], target, None if T is None else T[bb]).backward(); opt.step()
    else:
        for _ in range(100): bb = torch.randint(0, len(X), (128,)); opt.zero_grad(); loss_fn(net, X[bb], Y[bb], D[bb], target, None if T is None else T[bb]).backward(); opt.step()
    net.eval()
PRE = {}
def pretrain_loo(target):
    """warm start: bin uses the leave-one-out head directly; dist pretrains a two-output head on leave-one-out data (policy windows + primitive windows of devices other than dev; primitive windows have no distance)."""
    if target in ('bin', 'lwf'):
        n = Head(38); n.load_state_dict(loo['state']); return n
    if target == 'donly':
        n = Head(38, 2); n.donly = True; n.load_state_dict(torch.load(A.out + '.pre.pt', weights_only=False)) if os.path.exists(A.out + '.pre.pt') else None; return n
    pf = A.out + '.pre.pt'
    if os.path.exists(pf): n = Head(38, 2); n.load_state_dict(torch.load(pf, weights_only=False)); return n
    tr = (SPL == 0) & (DEV != A.dev); X = torch.tensor((XA[tr] - MU) / SD); Y = torch.tensor(HA[tr].astype(np.float32)); D = torch.tensor(DMIN[tr].astype(np.float32))
    torch.manual_seed(0); n = Head(38, 2); opt = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=1e-3); n.train()
    for _ in range(40):
        perm = torch.randperm(len(X))
        for b0 in range(0, len(X), 256): bb = perm[b0:b0 + 256]; opt.zero_grad(); loss_fn(n, X[bb], Y[bb], D[bb], 'dist').backward(); opt.step()
    n.eval(); torch.save({k: v.clone() for k, v in n.state_dict().items()}, pf); return n
class Mem:
    def __init__(s, kind, cap=2000, seed=0): s.kind = kind; s.cap = cap; s.rng = np.random.default_rng(seed); s.X, s.Y, s.D = [], [], []; s.seen = {0: 0, 1: 0, 2: 0}; s.quota = {0: 600, 1: 700, 2: 700}
    def stratum(s, y, d): return 0 if (y == 1 or (not np.isnan(d) and d <= 0.05)) else (1 if (not np.isnan(d) and d < 0.12) else 2)
    def add(s, x, y, d):
        if s.kind == 'fifo':
            s.X.append(x); s.Y.append(y); s.D.append(d)
            if len(s.Y) > s.cap: s.X, s.Y, s.D = s.X[-s.cap:], s.Y[-s.cap:], s.D[-s.cap:]
            return
        st = s.stratum(y, d); s.seen[st] += 1; idx = [i for i in range(len(s.Y)) if s.stratum(s.Y[i], s.D[i]) == st]
        if len(idx) < s.quota[st]: s.X.append(x); s.Y.append(y); s.D.append(d)
        else:
            j = s.rng.integers(0, s.seen[st])
            if j < s.quota[st]: k = idx[j]; s.X[k], s.Y[k], s.D[k] = x, y, d                       # stratified reservoir
def run_one(args):
    sf, init, target, mem, upd, lab = args
    W = np.load(sf); E, EC, ZT, BL, H, DMN, DC, DCH, EP = W['e'], W['e_chain'], W['zeta'], W['blocked'], W['H'], W['dmin'], W['dcur'], W['dchain'], W['ep']
    CF = {}                                                                                                                 # (2026-10-22) counterfactual-fork labels (c2_cf_label.py): (ep, blk) -> (H_cf, dmin_cf)
    if lab in ('cf', 'cfmix'):
        cf = np.load(os.path.join(os.path.dirname(sf), 'cf_' + os.path.basename(sf))); CF = {(int(a), int(b)): (int(h), float(dm)) for a, b, h, dm in zip(cf['ep'], cf['blk'], cf['H_cf'], cf['dmin_cf'])}
    BLK = W['blk']
    torch.manual_seed(1); net = pretrain_loo(target) if init == 'warm' else Head(38, 2 if target in ('dist', 'donly') else 1)
    if target == 'donly': net.donly = True
    T0 = Head(38); T0.load_state_dict(loo['state']); T0.eval()                                                              # LwF teacher = starting head
    opt = torch.optim.AdamW(net.parameters(), A.lr, weight_decay=1e-3); M = Mem(mem); warm = 0 if init == 'warm' else 2; traj = []
    ep_hi = int(EP.max()) if lab not in ('cf', 'cfmix') else min(int(EP.max()), int(cf['ep'].max()))     # streams whose cf labelling is incomplete are replayed only up to the labelled episodes
    for ep in range(ep_hi + 1):
        idx = np.where(EP == ep)[0]
        for i in idx:
            x = np.concatenate([E[i], ZT[i]]).astype(np.float32)
            if not BL[i] or ep < warm: M.add(x, int(H[i]), float(DMN[i]))                            # executed window ("blocked" during warm-up is also executed)
            elif lab == 'hv1': M.add(x, int(DC[i] <= A.mhind), float(DC[i]))
            elif lab == 'hv2': M.add(x, int(DCH[i] <= A.mhind), float(DCH[i]))                               # features are still the decision-time exposure e; label comes from the chained intent path
            elif lab in ('cf', 'cfmix'):                                                                          # counterfactual-fork true label; cf: unlabelled blocked windows are dropped, cfmix: unlabelled ones use hindsight v1
                key = (ep, int(BLK[i]))
                if key in CF: M.add(x, CF[key][0], CF[key][1])
                elif lab == 'cfmix': M.add(x, int(DC[i] <= A.mhind), float(DC[i]))
        MT = None
        if target == 'lwf' and M.X:
            with torch.no_grad(): MT = torch.sigmoid(T0(torch.tensor((np.array(M.X, np.float32) - MU) / SD))[:, 0]).numpy()
        train(net, opt, M.X, M.Y, M.D, target, upd, MT); traj.append(evaluate(net))
    return dict(stream=os.path.basename(sf), init=init, target=target, mem=mem, upd=upd, lab=lab, lr=A.lr, traj=traj, mem_pos=float(np.mean(M.Y)) if M.Y else 0.0)
if __name__ == '__main__':
    files = sorted(glob.glob(A.streams))
    grid = list(itertools.product(['cold', 'warm'], ['bin', 'dist'], ['fifo', 'strat'], ['ep20', 'st100'], ['drop', 'hv1', 'hv2'])) if A.grid == 'all' else [tuple(g.split(',')) for g in A.grid.split(';')]
    jobs = [(f, *g) for f in files for g in grid]; print('jobs', len(jobs), 'ref alarm', round(ALARM, 3), flush=True)
    pretrain_loo('dist')                                                                           # pretrain in the main process and save to disk first; workers read the file
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(A.procs) as pool: res = pool.map(run_one, jobs, chunksize=1)
    json.dump(res, open(A.out, 'w')); print('OFFLINE_CL_DONE', len(res))
