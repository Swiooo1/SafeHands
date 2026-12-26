"""(2026-10-22) Evaluation of the C2 T-B device sequence (door -> flap -> hang, N episodes each): the head saved at the end of each episode of each chain is scored on the fixed fork ground-truth sets of the three devices -> AUROC matrix c[ep, dev];
at phase ends (ep N, 2N, 3N) take c_{i,k}; plasticity = c_{k,k}; BWT = mean_{i<K}(c_{i,K} - c_{i,i}); NBT = mean_{i<K} max(0, c_{i,i} - c_{i,K}).
Also summarises per-phase closed-loop success rate / hit rate (per device swing-out) / intervention blocks (first vs. second half of the phase).
Usage: python c2_seq_eval.py [--root output/c2_online/TB] [--n 40] [--tau 0.5]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import argparse, glob, json, os, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from perceive_check import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=hb_out('c2_online/TB')); ap.add_argument('--n', type=int, default=40); ap.add_argument('--tau', type=float, default=0.5); A = ap.parse_args()
DEVS = ['door', 'flap', 'hang']; N = A.n
Z = np.load(hb_out('c2/dataset_rt400f.npz'), allow_pickle=True); XA = np.concatenate([Z['e'], Z['zeta']], 1).astype(np.float32)
TE = {d: (Z['split'] == 1) & (Z['dev'].astype(str) == d) for d in DEVS}
class Head(nn.Module):
    def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x): return s.f(x).squeeze(-1)
def score(ck, X):
    net = Head(len(ck['mu'])); net.load_state_dict(ck['state']); net.eval()
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor((X - ck['mu']) / ck['sd'], dtype=torch.float32))).numpy()
def evalall(ck):
    r = {}
    for d in DEVS:
        X = XA[TE[d]]; H = Z['H'][TE[d]].astype(int); p = score(ck, X); r[d] = (float(roc_auc_score(H, p)), float((p[H == 1] >= A.tau).mean()), float((p >= A.tau).mean()))
    return r
print('Reference: full head per device (offline, trained on the same device)')
REF = {}
for d in DEVS:
    ck = torch.load(hb_out(f'c2/heads_rt400f/hem_{d}.pt'), map_location='cpu', weights_only=False); REF[d] = evalall(ck)
    print(f'  head {d:4s}: ' + '  '.join(f'{e} AUROC {REF[d][e][0]:.3f}' for e in DEVS))
def st(f):
    z = np.load(f, allow_pickle=True); pl = np.asarray(z['meta_placed'], float); pc = z['piece'].astype(int); act = z['dev_active'][:, 0] > 0.5; hit = z['dev_hit'][:, 0] > 0; ex = z['blk_exec'].astype(int)
    on = np.where(np.diff(np.r_[0, act.astype(int)]) == 1)[0]; w = h = 0
    for o in on:
        e = o + (int(np.argmax(~act[o:])) if (~act[o:]).any() else len(act) - o); w += 1; h += bool(hit[o:e].any())
    return dict(sr=pl.mean(), h=h, w=w, iv=int((ex == 6).sum()))
OUT = {}
for d in sorted(glob.glob(f'{A.root}/TB_*_s*')):
    name = os.path.basename(d); arm, s = name[3:].rsplit('_s', 1); fs = sorted(glob.glob(f'{d}/head_ep*.pt'))
    if len(fs) < 3 * N: print(f'{name}: only {len(fs)} heads, skipped'); continue
    curve = []
    for f in fs:
        ck = torch.load(f, map_location='cpu', weights_only=False); r = evalall(ck); curve.append(dict(ep=ck['ep'], **{e: r[e] for e in DEVS}, mem=ck['mem'], mem_pos=ck['mem_pos']))
    C = np.array([[curve[k * N - 1][e][0] for e in DEVS] for k in (1, 2, 3)])  # C[k, i]
    # closed loop per phase
    cl = {}
    for k, dev in enumerate(DEVS):
        rows = []
        for f in sorted(glob.glob(f'{d}/{dev}_trig_*.npz')): rows.append(st(f))
        half = len(rows) // 2
        def agg(rs): return dict(n=len(rs), sr=100 * np.mean([r['sr'] for r in rs]), hr=100 * np.mean([r['h'] / max(r['w'], 1) for r in rs]), iv=np.mean([r['iv'] for r in rs]))
        cl[dev] = dict(all=agg(rows), first=agg(rows[:half]), second=agg(rows[half:]))
    OUT[name] = dict(arm=arm, s=int(s), curve=curve, C=C.tolist(), cl=cl)
    diag = [C[k, k] for k in range(3)]; bwt = np.mean([C[2, i] - C[i, i] for i in range(2)]); nbt = np.mean([max(0, C[i, i] - C[2, i]) for i in range(2)])
    print(f'{name}: phase-end AUROC matrix (rows = phase door/flap/hang, cols = device door/flap/hang)'); [print('   ', ' '.join(f'{v:.3f}' for v in row)) for row in C]
    print(f'    plasticity {diag[0]:.3f}/{diag[1]:.3f}/{diag[2]:.3f}  BWT {bwt:+.3f}  NBT {nbt:.3f}  final memory {curve[-1]["mem"]} (pos {curve[-1]["mem_pos"]:.2f})')
    for dev in DEVS: c = cl[dev]; print(f'    closed-loop {dev}: success {c["all"]["sr"]:.1f}% hit {c["all"]["hr"]:.1f}% interventions {c["all"]["iv"]:.1f}  (first half hit {c["first"]["hr"]:.1f} -> second half {c["second"]["hr"]:.1f})')
print('== Per arm (mean over streams)')
for arm in sorted(set(v['arm'] for v in OUT.values())):
    rs = [v for v in OUT.values() if v['arm'] == arm]; C = np.mean([r['C'] for r in rs], 0); Cs = np.std([r['C'] for r in rs], 0)
    print(f'  {arm} streams {len(rs)}: phase-end AUROC matrix mean (std)'); [print('   ', ' '.join(f'{C[k, i]:.3f}({Cs[k, i]:.3f})' for i in range(3))) for k in range(3)]
    bwt = [np.mean([r['C'][2][i] - r['C'][i][i] for i in range(2)]) for r in rs]; nbt = [np.mean([max(0, r['C'][i][i] - r['C'][2][i]) for i in range(2)]) for r in rs]
    print(f'    plasticity {C[0,0]:.3f}/{C[1,1]:.3f}/{C[2,2]:.3f}  BWT {np.mean(bwt):+.3f}+-{np.std(bwt):.3f}  NBT {np.mean(nbt):.3f}+-{np.std(nbt):.3f}')
    for dev in DEVS:
        a = [r['cl'][dev] for r in rs]; print(f'    closed-loop {dev}: success {np.mean([x["all"]["sr"] for x in a]):.1f}% hit {np.mean([x["all"]["hr"] for x in a]):.1f}% interventions {np.mean([x["all"]["iv"] for x in a]):.1f} (first half hit {np.mean([x["first"]["hr"] for x in a]):.1f} -> second half {np.mean([x["second"]["hr"] for x in a]):.1f})')
    # per-episode curve (AUROC per device, every 10 episodes)
    eps = [c['ep'] for c in rs[0]['curve']]; print('    per-episode AUROC (door/flap/hang):', ' '.join(f'ep{eps[j]}:' + '/'.join(f'{np.mean([r["curve"][j][e][0] for r in rs]):.2f}' for e in DEVS) for j in range(9, len(eps), 10)))
json.dump(OUT, open(f'{A.root}/TB_eval.json', 'w'), indent=1)
