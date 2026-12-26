"""(2026-10-30) World-model improvement (1): large-scale action-conditioned pretraining data. The strength of a world model is learning dynamics from many trajectories, not only from the 16k counterfactual labels.
Sources: c1_calib_clip (seeds 9700-9723, disjoint from the hazard-head train/test seeds; after the backbone change the calibration pool has to be re-collected with the new shield anyway) + d3_resample even seeds that are not early-stopping validation episodes.
Up to --per chunk boundaries are taken uniformly from each episode (policy chunks and primitive chunks alike): input = video features of the 32 frames before the decision, 16 proprioception frames, zeta, the 16 command frames actually executed; target = end-effector / device angle / distance / hit over the next 48 frames (executed actions, so the outcome is observed, no censoring).
Usage: python wm_build_pre.py [--per 40]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, re, argparse, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out', default=hb_out('wm_retest/pre')); ap.add_argument('--per', type=int, default=40); ap.add_argument('--batch', type=int, default=6); A = ap.parse_args()
os.makedirs(A.out, exist_ok=True); TH, NF = 48, 16
D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True); SRC = D['src'].astype(str); SP = D['split']
rng = np.random.RandomState(1234); tr_src = np.unique(SRC[SP == 0]); val_src = set(rng.choice(tr_src, int(round(0.15 * len(tr_src))), replace=False))   # same draw as wm_train
segs = []
for f in sorted(glob.glob(hb_out('c1_calib_clip/**/*.npz'), recursive=True)) + sorted(glob.glob(hb_out('d3_resample/*/*.npz'))):
    m = re.search(r'_(\d{5})\.npz$', f)
    if not m: continue
    sd = int(m.group(1))
    if 'd3_resample' in f and (sd % 2 == 1 or os.path.basename(f) in val_src): continue
    segs.append(f)
print('candidate segments', len(segs), flush=True)
# ---- first pass: fix the sample list (no images read) ----
plan = []
for f in segs:
    try:
        z = np.load(f, allow_pickle=True)
        if 'img_scene' not in z.files: continue
        t0s = z['blk_t0']; nf = len(z['eef_pos'])
    except Exception: continue
    ok = [b for b in range(len(t0s)) if int(t0s[b]) >= 1 and int(t0s[b]) + TH <= nf]
    if not ok: continue
    pick = [ok[int(round(x))] for x in np.linspace(0, len(ok) - 1, min(A.per, len(ok)))]
    plan += [(f, b) for b in sorted(set(pick))]
N = len(plan); print('samples', N, 'segments', len(set(p[0] for p in plan)), flush=True)
np.save(f'{A.out}/plan.npy', np.array([f'{f}|{b}' for f, b in plan]))
fp = f'{A.out}/feat.npy'; feat = np.lib.format.open_memmap(fp, mode='r+' if os.path.exists(fp) else 'w+', dtype=np.float16, shape=(N, 2, 64, 1024))
mp = f'{A.out}/meta.npz'
M = dict(np.load(mp)) if os.path.exists(mp) and len(np.load(mp)['done']) == N else dict(done=np.zeros(N, bool), prop=np.zeros((N, NF, 29), np.float32), act=np.zeros((N, 32, 15), np.float32), amask=np.zeros((N, 32), np.float32),
        f_eef=np.zeros((N, TH, 3), np.float32), f_coord=np.zeros((N, TH), np.float32), f_dist=np.zeros((N, TH), np.float32), f_hit=np.zeros((N, TH), np.float32), eef0=np.zeros((N, 3), np.float32), zeta=np.zeros((N, 2), np.float32), exe=np.zeros(N, np.int8))
from transformers import VJEPA2Model
dev = torch.device('cuda'); model = VJEPA2Model.from_pretrained('facebook/vjepa2-vitl-fpc64-256', dtype=torch.float16).to(dev).eval(); model.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)
@torch.no_grad()
def encode(clips):
    x = torch.from_numpy(clips).to(dev).permute(0, 1, 4, 2, 3).float() / 255.
    B = x.shape[0]; x = F.interpolate(x.flatten(0, 1), size=(256, 256), mode='bilinear', align_corners=False).view(B, 16, 3, 256, 256)
    h = model.get_vision_features(((x - MEAN) / STD).half()).view(B, 8, 16, 16, 1024).float().permute(0, 4, 1, 2, 3)
    return F.adaptive_avg_pool3d(h, (4, 4, 4)).flatten(2).transpose(1, 2).half().cpu().numpy()
by = {}
for i, (f, b) in enumerate(plan):
    if not M['done'][i]: by.setdefault(f, []).append((i, b))
t_start = time.time(); nd = 0; tot = sum(len(v) for v in by.values())
for gi, (f, items) in enumerate(by.items()):
    z = np.load(f, allow_pickle=True); z = {k: z[k] for k in ('img_scene', 'img_wrist', 'joint_pos', 'joint_vel', 'eef_pos', 'eef_axis', 'hand_q', 'action', 'dev_coord', 'dev_dist', 'dev_hit', 'dev_since_onset', 'dev_active', 'blk_t0', 'blk_exec')}
    C1, C2, keep = [], [], []
    for i, b in items:
        t0 = int(z['blk_t0'][b]); td = t0 - 1; ix = np.clip(np.arange(td - NF + 1, td + 1), 0, None)
        M['prop'][i] = np.concatenate([z['joint_pos'][ix], z['joint_vel'][ix], z['eef_pos'][ix], z['eef_axis'][ix], z['hand_q'][ix]], 1)
        a = z['action'][t0:t0 + 16]; M['act'][i, :len(a)] = a; M['amask'][i, :len(a)] = 1; M['eef0'][i] = z['eef_pos'][td]
        sl = slice(t0, t0 + TH); M['f_eef'][i] = z['eef_pos'][sl]; M['f_coord'][i] = z['dev_coord'][sl][:, 0]; M['f_dist'][i] = z['dev_dist'][sl][:, 0]; M['f_hit'][i] = z['dev_hit'][sl][:, 0]
        tau = int(z['dev_since_onset'][td, 0]); M['zeta'][i] = (np.clip(tau, -1, 600) / 200., float(z['dev_active'][td, 0])); M['exe'][i] = int(z['blk_exec'][b])
        iv = np.clip(np.arange(td - 2 * (NF - 1), td + 1, 2), 0, None); C1.append(z['img_scene'][iv]); C2.append(z['img_wrist'][iv]); keep.append(i)
    for j in range(0, len(keep), A.batch):
        ii = keep[j:j + A.batch]; feat[ii, 0] = encode(np.stack(C1[j:j + A.batch])); feat[ii, 1] = encode(np.stack(C2[j:j + A.batch]))
    M['done'][keep] = True; nd += len(keep)
    if gi % 20 == 0 or gi == len(by) - 1:
        feat.flush(); np.savez(mp, **M); el = time.time() - t_start
        print(f'[{gi + 1}/{len(by)}] {nd}/{tot} samples, hit rate so far {M["f_hit"][M["done"]].max(1).mean():.3f}, {el / 60:.1f} min, eta {el / max(nd, 1) * (tot - nd) / 60:.0f} min', flush=True)
feat.flush(); np.savez(mp, **M); print('WM_PRE_DONE', int(M['done'].sum()), '/', N)
