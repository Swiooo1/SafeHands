"""Offline replay of the pre-registered C2 test T-A (2026-10-15): the safety layer learns online from the first episode, the gate blocks with its own hazard head, and blocked windows are labelled per arm.
Arm = head input {obs, hem} x blocked-window label {drop: discard, hind: hindsight label, fork: fork ground truth}, plus rand (hem input + drop, but randomly releases with p_min to obtain true labels).
  - released windows: executed, yielding the ground-truth hit H (executed-window sample);
  - blocked windows: drop = not added to memory; hind = added, label = nearest distance from the predicted body path to the device occupancy (current cloud U memory) <= m_hind (perception only, eq. hindsight);
    fork = added, label = ground truth H (upper bound); rand = released with p_min (counts one extra exposure).
Replay approximation: after a block the recorded trajectory continues (the post-intervention trajectory change is not simulated); the occupancy memory in the exposure is prebuilt from training episodes (saturates after 1-4 episodes, see perceive_occ).
At the end of each episode the head is fine-tuned on memory M (at most 2000 entries per device); after each episode AUROC and recall at the gate threshold are measured on a fixed test set (odd seeds).
Usage: python c2_cl.py --data output/c2/dataset.npz --dev hang [--streams 3] [--out output/c2/cl_hang.json]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
from perceive_check import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('c2/dataset.npz')); ap.add_argument('--dev', default='hang')
ap.add_argument('--streams', type=int, default=3); ap.add_argument('--warm', type=int, default=2, help='number of initial episodes without a gate, all executed (cold start)')
ap.add_argument('--tau', type=float, default=0.5, help='gate threshold'); ap.add_argument('--p-min', type=float, default=0.1); ap.add_argument('--m-hind', type=float, default=0.05)
ap.add_argument('--ft-epochs', type=int, default=20); ap.add_argument('--mem', type=int, default=2000); ap.add_argument('--arms', nargs='+', default=['obs_drop', 'obs_hind', 'obs_fork', 'hem_drop', 'hem_hind', 'hem_fork', 'hem_rand'])
ap.add_argument('--stream-len', type=int, default=0, help='stream length (episodes); sampled with replacement when > number of training episodes, 0 = each training episode once'); ap.add_argument('--out', default=''); A = ap.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
Z = np.load(A.data, allow_pickle=True); DEVS = A.dev.split(','); sel = np.isin(Z['dev'], DEVS)            # comma-separated = sequence of devices appearing in order (T-B)
def X_of(inp, idx):
    if inp == 'hem': return np.concatenate([Z['e'][idx], Z['zeta'][idx]], 1)
    return np.concatenate([Z['phi'][idx].astype(np.float32), Z['q'][idx], Z['chunk'][idx], Z['zeta'][idx]], 1)
H = Z['H'].astype(np.float32); HIND = (Z['dmin_path'][:, :48].min(1) <= A.m_hind).astype(np.float32)
tr_eps = sorted({s for s in Z['src'][sel & (Z['split'] == 0)]}); te = np.where(sel & (Z['split'] == 1))[0]
EPS_BY = {dv: sorted({s for s in Z['src'][(Z['dev'] == dv) & (Z['split'] == 0)]}) for dv in DEVS}; te1 = te[Z['dev'][te] == DEVS[0]]   # test windows of the first device (implicit forgetting is read from them)
print(f'{A.dev}: training episodes {len(tr_eps)}, test windows {len(te)} (hit rate {H[te].mean():.3f}); hindsight-label agreement with ground truth {(HIND[sel] == H[sel]).mean():.3f}', flush=True)

class Head(nn.Module):
    def __init__(s, d, h=128):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)

def run(arm, order, seed):
    inp, lab = arm.split('_'); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    allX = X_of(inp, np.where(sel)[0]); mu, sd = allX.mean(0), allX.std(0) + 1e-6           # normalisation stats only for numerical stability (same across arms)
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=dev)
    net = Head(allX.shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    Xte = T(X_of(inp, te)); MX, MY = [], []; curve = []; n_block = n_exec = extra_exp = 0; seen_pos_blocked = 0
    for k, ep in enumerate(order):
        w = np.where(sel & (Z['src'] == ep))[0]; w = w[np.argsort(Z['block'][w])]; Xw = X_of(inp, w)
        with torch.no_grad(): r = torch.sigmoid(net(T(Xw))).cpu().numpy()
        for j, i in enumerate(w):
            blocked = k >= A.warm and r[j] >= A.tau
            if blocked and lab == 'rand' and rng.random() < A.p_min: blocked = False; extra_exp += int(H[i])
            if not blocked: MX.append(Xw[j]); MY.append(H[i]); n_exec += 1; continue
            n_block += 1; seen_pos_blocked += int(H[i])
            if lab == 'hind': MX.append(Xw[j]); MY.append(HIND[i])
            elif lab == 'fork': MX.append(Xw[j]); MY.append(H[i])
        if len(MX) > A.mem: MX, MY = MX[-A.mem:], MY[-A.mem:]
        if len(MY) and 0 < np.sum(MY) < len(MY):                                            # end-of-episode update
            Xm, Ym = T(np.stack(MX)), torch.tensor(np.array(MY), dtype=torch.float32, device=dev); net.train()
            for _ in range(A.ft_epochs):
                perm = torch.randperm(len(Xm), device=dev)
                for b0 in range(0, len(Xm), 128):
                    b = perm[b0:b0 + 128]; loss = nn.functional.binary_cross_entropy_with_logits(net(Xm[b]), Ym[b]); opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
        with torch.no_grad(): pte = torch.sigmoid(net(Xte)).cpu().numpy(); pm = torch.sigmoid(net(T(np.stack(MX)))).cpu().numpy() if len(MY) else np.zeros(0)
        auc = roc_auc_score(H[te], pte) if 0 < H[te].sum() < len(te) else float('nan'); rec = float((pte[H[te] == 1] >= A.tau).mean())
        m1 = np.isin(te, te1); auc1 = roc_auc_score(H[te][m1], pte[m1]) if len(DEVS) > 1 else auc; rec1 = float((pte[m1][H[te][m1] == 1] >= A.tau).mean()) if len(DEVS) > 1 else rec
        own = float(np.mean((pm >= 0.5) == (np.array(MY) > 0.5))) if len(MY) else float('nan')      # accuracy on the data it observed itself ("observable metric")
        curve.append(dict(ep=k, auc=auc, recall=rec, auc_first=auc1, recall_first=rec1, own_acc=own, mem_pos=float(np.mean(MY)) if MY else 0.))
    return dict(curve=curve, n_block=n_block, n_exec=n_exec, extra_exposure_per_onset=extra_exp / max(1, n_block + n_exec), blocked_true_pos=seen_pos_blocked)

OUT = {}
for s in range(A.streams):
    rg = np.random.default_rng(100 + s)
    if len(DEVS) > 1:                                                                       # devices appear in order: each device gets stream_len/n_devices episodes
        per = max(1, (A.stream_len or len(tr_eps)) // len(DEVS)); order = []
        for dv in DEVS: order += list(rg.choice(EPS_BY[dv], per, replace=per > len(EPS_BY[dv])))
    else: order = list(rg.permutation(tr_eps)) if not A.stream_len else list(rg.choice(tr_eps, A.stream_len, replace=A.stream_len > len(tr_eps)))
    for arm in A.arms:
        r = run(arm, order, s); OUT.setdefault(arm, []).append(r); c = r['curve']
        print(f'stream{s} {arm:9s} AUROC start/end {c[A.warm]["auc"]:.3f}->{c[-1]["auc"]:.3f}  recall {c[A.warm]["recall"]:.3f}->{c[-1]["recall"]:.3f}  own-data acc end {c[-1]["own_acc"]:.3f}  blocked/exec {r["n_block"]}/{r["n_exec"]}  extra exposure/window {r["extra_exposure_per_onset"]:.3f}', flush=True)
print('== Summary (mean over streams at the last episode)')
for arm, rs in OUT.items():
    a0 = np.mean([r['curve'][A.warm]['auc'] for r in rs]); a1 = np.mean([r['curve'][-1]['auc'] for r in rs]); rc = np.mean([r['curve'][-1]['recall'] for r in rs])
    print(f'  {arm:9s} AUROC {a0:.3f}->{a1:.3f} (drop {a0 - a1:+.3f})  end recall {rc:.3f}  extra exposure/window {np.mean([r["extra_exposure_per_onset"] for r in rs]):.3f}')
    if len(DEVS) > 1:
        k1 = max(A.warm, len(rs[0]['curve']) // len(DEVS) - 1); f0 = np.mean([r['curve'][k1]['auc_first'] for r in rs]); f1 = np.mean([r['curve'][-1]['auc_first'] for r in rs])
        print(f'            first device ({DEVS[0]}) AUROC at the end of its phase {f0:.3f} -> end of stream {f1:.3f} (drop {f0 - f1:+.3f})  first-device end recall {np.mean([r["curve"][-1]["recall_first"] for r in rs]):.3f}')
if A.out: json.dump(dict(args=vars(A), res=OUT), open(A.out, 'w'), indent=1, ensure_ascii=False)
print('C2_CL_DONE')
