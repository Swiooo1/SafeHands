"""C2 (HEM-CL) hazard-head dataset (2026-10-15, spec-free version): one window at every policy-block boundary where the device is already triggered.
Exposure e (36 dims = 3 chunks x 12): distance summary from the predicted body-keypoint path to the device occupancy memory O_w(tau+j).
  - keypoint path (kinematic rollout): chunk 1 translates the hand keypoints by the end-effector target of the queried action chunk A_n (forearm gets half the displacement); chunks 2-3 hold the last target in v1 (ICSM decoder later);
  - device occupancy memory: perceived point clouds from training episodes (even seeds) only, accumulated in bins of "frames since onset tau" (controller onset signal); frame 0 also merges the current-frame cloud. No device spec is read.
Device state zeta (3): tau/200, active flag, device visible in the current frame.
Observation-head baseline input: two-view ResNet-18 image features (1024) + proprio q (41) + A_n (240) + zeta.
Label H: ground-truth hit dev_hit within 48 frames (3 chunks) from window start.
Usage: python c2_dataset.py [--perc output/c2_perc] [--out output/c2/dataset.npz]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--perc', default=hb_out('c2_perc')); ap.add_argument('--d3', default=hb_out('d3_resample'))
ap.add_argument('--out', default=hb_out('c2/dataset.npz')); ap.add_argument('--vox', type=float, default=0.01); ap.add_argument('--tbin', type=int, default=2)
ap.add_argument('--tmax', type=int, default=200); ap.add_argument('--hz', type=int, default=48); ap.add_argument('--no-phi', action='store_true')
A = ap.parse_args(); os.makedirs(os.path.dirname(A.out), exist_ok=True)
G_FORE, G_HAND, G_PIECE = [0, 1, 4, 5], [2, 3, 6, 7, 8, 9, 10], [11]                    # keypoint order: see perceive_v4.keypoints
SCALE = np.array([0.5, 0.5, 1, 1, 0.5, 1, 1, 1, 1, 1, 1, 1], np.float32)[:, None]      # fraction of end-effector displacement passed to each keypoint (forearm ~ half)

def load_pairs():
    P = {}
    for f in sorted(glob.glob(os.path.join(A.perc, '*.npz'))):
        b = os.path.basename(f); tag = b.rsplit('_', 1)[0]; src = os.path.join(A.d3, tag, b)
        if os.path.exists(src): P[b] = (f, src)
    return P

def build_memory(pairs):
    """One O(tau) per device class: device points seen in training episodes (even seeds), binned by tau, 1 cm voxel dedup"""
    occ = {}
    for b, (f, src) in pairs.items():
        p = np.load(f)
        if int(p['seed']) % 2: continue
        dev = str(p['tag']).split('_')[0]; n = p['npts']; s = p['dev_since']; cl = p['cloud']
        for t in np.where(p['done'] & (n > 0) & (s >= 1) & (s <= A.tmax + A.hz))[0]:
            occ.setdefault(dev, {}).setdefault(int(s[t]) // A.tbin, set()).update(map(tuple, np.floor(cl[t, :n[t]].astype(np.float32) / A.vox).astype(int)))
    return {dv: {k: (np.array(sorted(v)) + 0.5) * A.vox for k, v in M.items()} for dv, M in occ.items()}

def exposure(kp0, eef0, chunk, tau0, mem, cur):
    """Return e[36] and the per-frame nearest distance d[48] (for hindsight labelling and diagnostics)"""
    tgt = chunk[:, :3] - eef0[None]                                                     # chunk-1 end-effector displacement
    disp = np.concatenate([tgt, np.repeat(tgt[-1:], A.hz - 16, 0)], 0)                  # chunks 2-3 hold (v1)
    path = kp0[None] + disp[:, None, :] * SCALE[None]                                   # [48,12,3]
    D = np.full((A.hz, 12), 1.0, np.float32); V = np.zeros((A.hz, 3), np.float32); emp = np.zeros(A.hz, bool)
    for j in range(A.hz):
        P = mem.get((tau0 + j) // A.tbin)
        if j == 0 and len(cur): P = cur if P is None else np.concatenate([P, cur], 0)
        if P is None or not len(P): emp[j] = True; continue
        dd = np.linalg.norm(path[j][:, None] - P[None], axis=-1); D[j] = dd.min(1); k = int(D[j].argmin()); V[j] = P[dd[k].argmin()] - path[j, k]
    e = []
    for s in range(3):
        sl = slice(16 * s, 16 * s + 16); Ds = D[sl]; dmin = Ds.min(1); j = int(dmin.argmin())
        e += [dmin.min(), Ds[:, G_HAND].min(), Ds[:, G_FORE].min(), Ds[:, G_PIECE].min(), j / 16., (dmin < 0.05).mean(), dmin[0], dmin[-1], *V[sl][j], emp[sl].mean()]
    return np.array(e, np.float32), D.min(1)

pairs = load_pairs(); print('episodes', len(pairs), flush=True); t_ = time.time()
MEM = build_memory(pairs); print('memory', {k: len(v) for k, v in MEM.items()}, f'{time.time()-t_:.0f}s', flush=True)
if not A.no_phi:
    import torch, torchvision
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    enc = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); enc.fc = torch.nn.Identity(); enc.eval().to(dev)
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    @torch.no_grad()
    def phi_of(imgs):
        x = torch.from_numpy(np.ascontiguousarray(imgs)).to(dev).permute(0, 3, 1, 2).float() / 255.; return enc((x - MEAN) / STD).half().cpu().numpy()
R = {k: [] for k in ('e', 'zeta', 'phi', 'q', 'chunk', 'H', 'dmin_path', 'seed', 'block', 'tau', 'dev', 'sched', 'src')}
for b, (f, src) in pairs.items():
    p = np.load(f); z = np.load(src, allow_pickle=True); dv, sc = str(p['tag']).split('_'); mem = MEM.get(dv, {})
    t0s, ex, s_all, n_all = z['blk_t0'], z['blk_exec'], p['dev_since'], p['npts']; nf = len(z['piece']); hit = z['dev_hit'][:, 0]
    for bb in range(len(t0s)):
        t0 = int(t0s[bb]); tau = int(s_all[t0])
        if ex[bb] != 0 or not (1 <= tau <= A.tmax) or t0 + A.hz > nf or not p['done'][t0]: continue
        cur = p['cloud'][t0, :n_all[t0]].astype(np.float32)
        e, dpath = exposure(p['kp'][t0], z['eef_pos'][t0], z['blk_vla_chunk'][bb], tau, mem, cur)
        R['e'].append(e); R['zeta'].append(np.array([tau / 200., float(z['dev_active'][t0, 0]), float(n_all[t0] > 0)], np.float32)); R['dmin_path'].append(dpath)
        R['q'].append(np.concatenate([z['proprio31'][t0], z['eef_pos'][t0], z['eef_axis'][t0], z['eef_row'][t0], z['contact'][t0], [z['eef_force'][t0]]]).astype(np.float32))
        R['chunk'].append(z['blk_vla_chunk'][bb].reshape(-1).astype(np.float32)); R['H'].append(int(hit[t0:t0 + A.hz].any()))
        R['phi'].append(phi_of(np.stack([z['img_scene'][t0], z['img_wrist'][t0]])).reshape(-1) if not A.no_phi else np.zeros(1, np.float16))
        R['seed'].append(int(p['seed'])); R['block'].append(bb); R['tau'].append(tau); R['dev'].append(dv); R['sched'].append(sc); R['src'].append(b)
    print(f'{b}: cumulative windows {len(R["H"])} hit rate {np.mean(R["H"]) if R["H"] else 0:.3f} ({time.time()-t_:.0f}s)', flush=True)
out = {k: np.stack(v) if k in ('e', 'zeta', 'phi', 'q', 'chunk', 'dmin_path') else np.array(v) for k, v in R.items()}
out['split'] = (out['seed'] % 2).astype(np.int8)                                         # 0 = train (even), 1 = test (odd)
np.savez_compressed(A.out, **out)
print('C2_DATASET_DONE windows', len(out['H']), 'hit rate', out['H'].mean().round(3), {dv: int((out['dev'] == dv).sum()) for dv in np.unique(out['dev'])}, flush=True)
