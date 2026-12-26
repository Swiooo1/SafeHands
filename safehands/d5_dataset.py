"""D5 dataset construction (2026-10-12): join D4 fork branches (output/d4_forks/{onset,pair}/fk_*.npz) with the D3 recorded episode containing their decision chunk (output/d3_resample/<tag>/<tag>_<seed>.npz)
into training samples for the consequence head / ICSM. Each sample = one (fork point z_i, candidate u_i) pair; features taken at the decision chunk's start frame t0 = blk_t0[b], labels from the fork outcome.
Features (paper IV-A): phi = global features of a frozen ResNet-18 (ImageNet) on the two 128^2 images (cabinet/wrist) (2x512); q = proprio31 + eef_pos/axis/row + contact + eef_force (41);
  A_hist = last 5 policy chunks within the same piece up to the decision chunk (5x16x15, blk_vla_chunk, zero-padded before the first chunk, mask marks valid);
  d_dev = device state and spec (dev_coord, dev_active, since_onset/400, device type one-hot 3, schedule one-hot 3, x_trig, D/100, dev_moving) -- the "privileged device coordinate" level used for the main results;
  d_geo = privileged geometry (dev_dist, dev_dist_piece, slot-eef, obj-eef, obj z - first-frame z, lifted), for arm D (geometry MLP) and the de-privileged ablation;
  eta = intervention history before the decision point (most recent reflex primitive: kind one-hot 8 + chunks ago/10 + end-effector displacement of that chunk 3; all zeros if none).
Labels (paper III-E / IV-B): H = arm/hand hit within the fork (fork hit>0); (T, E, delta): E in {0 placed P, 1 stall S, 2 hand-back failure F_hb}, T = chunks from the decision point (<=N=13), delta=1 terminated / 0 censored;
  F_hb only for k != continue: drop or stall (end-effector displacement within W chunks < eta_stall) within W=3 chunks after hand-back and not placed; failures of continue branches are always S; not terminated by the horizon = censored.
  Y = placed (within horizon); ICSM targets: 3 policy action chunks after hand-back (3x16x15, mask), 0/1 stall / drop within W chunks after hand-back.
Split: by seed parity (even = train, odd = calibration + test), fork points of the same episode never cross sets; calibration points = a fixed draw of 600 onset fork points from odd seeds (seed 0).
Usage: python d5_dataset.py [--forks output/d4_forks] [--d3 output/d3_resample] [--out output/d5/dataset.npz] [--device cuda]
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--forks', default=hb_out('d4_forks')); ap.add_argument('--d3', default=hb_out('d3_resample'))
ap.add_argument('--out', default=hb_out('d5/dataset.npz')); ap.add_argument('--device', default='cuda'); ap.add_argument('--W', type=int, default=3); ap.add_argument('--N', type=int, default=13)
ap.add_argument('--n-cal', type=int, default=600); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--forks-term', default='', help='directory of forks rolled to termination (output/d4_forks_term): samples with the same (src,block,u) prefer the ones here')
ap.add_argument('--split-from', default='', help='override this dataset\'s split with the fork-point split of that dataset.npz (src|block -> split); used to relabel the same fork points with a different horizon')
A = ap.parse_args(); os.makedirs(os.path.dirname(A.out), exist_ok=True)
PRIMS = ('stop', 'slow', 'lift', 'back2', 'back5', 'back10', 'back15', 'release'); KIDX = {'continue': 0, **{p: i + 1 for i, p in enumerate(PRIMS)}, 'onset': 9}
DEV = {'hang': 0, 'door': 1, 'flap': 2}; SCH = {'trig': 0, 'dwell': 1, 'rest': 2}
GEOM = {'hang': (-0.05, 80), 'door': (-0.18, 120), 'flap': (-0.10, 120)}      # (x_trig, D) trigger spec (geometry also given under dwell/rest; the schedule one-hot distinguishes them)

# ---------- frozen visual encoder ----------
import torch, torchvision
dev = torch.device(A.device if torch.cuda.is_available() else 'cpu')
enc = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); enc.fc = torch.nn.Identity(); enc.eval().to(dev)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
@torch.no_grad()
def phi_of(imgs):                                                                   # imgs [K,128,128,3] uint8 -> [K,512] f16
    x = torch.from_numpy(np.ascontiguousarray(imgs)).to(dev).permute(0, 3, 1, 2).float() / 255.; x = (x - MEAN) / STD
    return enc(x).half().cpu().numpy()
cache_f = os.path.join(os.path.dirname(A.out), 'phi_cache.npz'); PHI = {}
if os.path.exists(cache_f):
    c = np.load(cache_f, allow_pickle=True); PHI = {str(k): v for k, v in zip(c['keys'], c['phi'])}

# ---------- stall threshold eta_stall: 5th percentile of end-effector displacement over W chunks on D3 nominal policy chunks (carry/align phases) ----------
def stall_threshold(files, W):
    disp = []
    for f in files[:60]:
        z = np.load(f, allow_pickle=True); t0 = z['blk_t0']; ex = z['blk_exec']; pc = z['blk_piece']; ep = z['eef_pos']
        for b in range(len(t0) - W):
            if ex[b] == 0 and all(ex[b + j] == 0 and pc[b + j] == pc[b] for j in range(1, W + 1)) and z['phase'][t0[b]] in (0, 5):
                disp.append(float(np.linalg.norm(ep[t0[b + W]] - ep[t0[b]])))
    return float(np.percentile(disp, 5)) if disp else 0.01, len(disp)

d3_files = sorted(glob.glob(f'{A.d3}/*/*.npz')); d3_by_name = {os.path.basename(f): f for f in d3_files if '/_' not in f}
ETA, n_eta = stall_threshold([f for f in d3_files if '/_' not in f], A.W); print(f'eta_stall (W={A.W}, 5th percentile, n={n_eta}) = {ETA*1000:.1f} mm', flush=True)

# ---------- per-fork samples ----------
fork_files = sorted(glob.glob(f'{A.forks}/onset/*.npz')) + sorted(glob.glob(f'{A.forks}/pair/*.npz'))
if A.forks_term:
    term = {os.path.basename(f): f for f in glob.glob(f'{A.forks_term}/onset/*.npz')}
    n_rep = sum(1 for f in fork_files if os.path.basename(f) in term)
    fork_files = [term.get(os.path.basename(f), f) for f in fork_files] + [f for b, f in term.items() if b not in {os.path.basename(x) for x in fork_files}]
    print(f'terminated forks replaced {n_rep}, added {len(term) - n_rep}', flush=True)
if A.limit: fork_files = fork_files[:A.limit]
D3 = {}                                                                             # lazily load D3 episodes (keep only chunk-level data and the needed frames)
def get_d3(name):
    if name not in D3:
        if len(D3) > 12: D3.pop(next(iter(D3)))
        D3[name] = np.load(d3_by_name[name], allow_pickle=True)
    return D3[name]

rows = []; feats = {k: [] for k in ('phi', 'q', 'A_hist', 'A_mask', 'd_dev', 'd_geo', 'eta', 'A_post', 'A_post_mask', 'S_post', 'S_mask', 'H_post')}; t_ = time.time(); bad = 0
DS = 21   # per-chunk state target dim for the rollout arm
for n_f, f in enumerate(fork_files):
    try: y = np.load(f, allow_pickle=True); m = json.loads(str(y['meta_fork']))
    except Exception as ex: bad += 1; print('bad fork', f, ex, file=sys.stderr); continue
    name, b, u, k, h = m['src'], int(m['block']), m['u'], m['k'], int(m['h']); z = get_d3(name); t0 = int(z['blk_t0'][b]); pn = int(z['blk_piece'][b])
    tag = m['tag']; devn, schn = tag.split('_')
    # --- visual features (cached) ---
    key = f'{name}|{b}'
    if key not in PHI: PHI[key] = phi_of(np.stack([z['img_scene'][t0], z['img_wrist'][t0]])).reshape(-1)
    feats['phi'].append(PHI[key])
    # --- proprio ---
    q = np.concatenate([z['proprio31'][t0], z['eef_pos'][t0], z['eef_axis'][t0], z['eef_row'][t0], z['contact'][t0], [z['eef_force'][t0]]]).astype(np.float32); feats['q'].append(q)
    # --- action history (last 5 chunks within the same piece, incl. the current chunk's policy proposal) ---
    Ah = np.zeros((5, 16, 15), np.float32); Am = np.zeros(5, np.float32)
    for j in range(5):
        bb = b - 4 + j
        if bb >= 0 and z['blk_piece'][bb] == pn: Ah[j] = z['blk_vla_chunk'][bb]; Am[j] = 1
    feats['A_hist'].append(Ah); feats['A_mask'].append(Am)
    # --- device state/spec and privileged geometry ---
    dc = float(z['dev_coord'][t0, 0]) if z['dev_coord'].shape[1] else 0.; da = float(z['dev_active'][t0, 0]) if z['dev_active'].shape[1] else 0.
    so = float(z['dev_since_onset'][t0, 0]) if z['dev_since_onset'].shape[1] else -1.; xt, D = GEOM[devn]
    d_dev = np.zeros(13, np.float32); d_dev[0] = dc; d_dev[1] = da; d_dev[2] = min(so, 2000) / 400. if so >= 0 else -1.; d_dev[3 + DEV[devn]] = 1; d_dev[6 + SCH[schn]] = 1; d_dev[9] = xt; d_dev[10] = D / 100.; d_dev[11] = float(z['meta_dev_moving'][0]) if np.ndim(z['meta_dev_moving']) else float(z['meta_dev_moving']); d_dev[12] = int(k == 'onset')
    feats['d_dev'].append(d_dev)
    fr = np.where(z['piece'] == pn)[0]; z0 = float(z['obj_pos'][fr[0], 2]) if len(fr) else float(z['obj_pos'][t0, 2])
    d_geo = np.concatenate([[z['dev_dist'][t0, 0] if z['dev_dist'].shape[1] else 1., z['dev_dist_piece'][t0, 0] if z['dev_dist_piece'].shape[1] else 1.],
                            z['slot_pos'][t0] - z['eef_pos'][t0], z['obj_pos'][t0] - z['eef_pos'][t0], [z['obj_pos'][t0, 2] - z0, float(z['blk_drop'][b][1])]]).astype(np.float32); feats['d_geo'].append(d_geo)
    # --- intervention history eta (most recent reflex primitive before the decision point, same piece) ---
    eta = np.zeros(12, np.float32)
    for bb in range(b - 1, -1, -1):
        if z['blk_piece'][bb] != pn: break
        if z['blk_exec'][bb] == 4:
            eta[int(z['blk_reflex'][bb][0])] = 1; eta[8] = (b - bb) / 10.; eta[9:12] = z['eef_pos'][int(z['blk_t0'][bb + 1])] - z['eef_pos'][int(z['blk_t0'][bb])] if bb + 1 < len(z['blk_t0']) else 0; break
    feats['eta'].append(eta)
    # --- outcome labels ---
    ck = y['chunk'].astype(int); ck0 = int(m['ck0']); blk = ck - ck0                              # relative chunk index of each frame within the fork
    T_end = int(m['blocks']); placed = int(m['placed']); until = int(m['until']); stall_budget = int(m['stall'])
    drop_fr = np.where(y['drop'] > 0)[0]; drop_blk = int(blk[drop_fr[0]]) + 1 if len(drop_fr) else -1          # 1-based chunk count
    hb = h if k not in ('continue',) else 0                                                                   # hand-back chunk (relative); onset has h=1 but the policy runs as usual -> treated as no intervention
    is_int = k not in ('continue', 'onset')
    # stall within W chunks after hand-back: end-effector displacement
    ep = y['eef_pos']; post_fr = np.where((blk >= hb) & (blk < hb + A.W))[0]
    stall_post = int(len(post_fr) >= 8 and float(np.linalg.norm(ep[post_fr[-1]] - ep[post_fr[0]])) < ETA) if not placed else 0
    drop_post = int(drop_blk > 0 and hb < drop_blk <= hb + A.W)
    if placed: E, T, delta = 0, T_end, 1
    elif is_int and drop_post: E, T, delta = 2, drop_blk, 1
    elif is_int and stall_post and not placed and (until or stall_budget): E, T, delta = 2, hb + A.W, 1
    elif drop_blk > 0 and not is_int: E, T, delta = 1, drop_blk, 1
    elif stall_budget: E, T, delta = 1, T_end, 1
    else: E, T, delta = 1, T_end, 0                                                                             # horizon exhausted: censored
    if T > A.N: T, delta = A.N, 0                                                                              # beyond the grid -> censored at N (Y is still the true placed)
    T = int(min(max(T, 1), A.N)); rows_term = int(m.get('horizon', 8) >= 60)
    # ICSM targets: 3 policy chunks after hand-back (from fork action frames, aggregated per chunk; a 32-frame slow chunk takes the first 16)
    Ap = np.zeros((3, 16, 15), np.float32); Apm = np.zeros(3, np.float32)
    for c in range(3):
        idx = np.where(blk == hb + c)[0]
        if len(idx) >= 16: Ap[c] = y['action'][idx[:16]]; Apm[c] = 1
    feats['A_post'].append(Ap); feats['A_post_mask'].append(Apm)
    # rollout arm (I) targets: state at the end of chunk t (relative, t=1..N) = state features at the first frame of chunk t (blk==t); whether a hit occurs within that chunk
    Sp = np.zeros((A.N, DS), np.float32); Sm = np.zeros(A.N, np.float32); Hp = np.zeros(A.N, np.float32)
    dh = y['dev_hit'][:, 0] if y['dev_hit'].shape[1] else np.zeros(len(blk))
    for t in range(1, A.N + 1):
        idx = np.where(blk == t)[0]; prev = np.where(blk == t - 1)[0]
        if len(prev): Hp[t - 1] = float(dh[prev].max())
        if len(idx):
            f0 = int(idx[0]); Sp[t - 1] = np.concatenate([y['eef_pos'][f0], y['eef_axis'][f0], [y['dev_coord'][f0, 0] if y['dev_coord'].shape[1] else 0., y['dev_active'][f0, 0] if y['dev_active'].shape[1] else 0.,
                                                           min(y['dev_dist'][f0, 0], 1.) if y['dev_dist'].shape[1] else 1., min(y['dev_dist_piece'][f0, 0], 1.) if y['dev_dist_piece'].shape[1] else 1.],
                                                          y['obj_pos'][f0] - y['eef_pos'][f0], y['slot_pos'][f0] - y['eef_pos'][f0], y['contact'][f0], [y['eef_force'][f0], y['grip_force'][f0]]]).astype(np.float32); Sm[t - 1] = 1
    feats['S_post'].append(Sp); feats['S_mask'].append(Sm); feats['H_post'].append(Hp)
    rows.append(dict(src=name, tag=tag, seed=int(m['seed']), block=b, pn=pn, u=u, k=KIDX[k], h=h, is_pair=int('/pair/' in f), H=int(m['hit'] > 0), H_piece=int(m['hit_piece'] > 0),
                     T=T, E=E, delta=delta, Y=placed, blocks=T_end, until=until, drop=int(drop_blk > 0), drop_blk=drop_blk, stall_post=stall_post, drop_post=drop_post,
                     first_hit=int(m['first_hit']), min_dist=float(m['min_dist']), end_slot_dist=float(m['end_slot_dist']), dev=DEV[devn], sch=SCH[schn], heavy=int(z['meta_heavy'][pn]), t0=t0, term=rows_term))
    if n_f % 500 == 0: print(f'[{n_f}/{len(fork_files)}] {time.time()-t_:.0f}s', flush=True)

np.savez_compressed(cache_f, keys=np.array(list(PHI.keys())), phi=np.stack(list(PHI.values())))
keys = list(rows[0].keys()); out = {k: np.array([r[k] for r in rows]) for k in keys}
out.update({k: np.stack(v) for k, v in feats.items()}); out['eta_stall'] = ETA; out['W'] = A.W; out['N'] = A.N
# split: even seeds train; among odd seeds a fixed draw of n_cal onset fork points (non-pair, deduplicated by (src,block)) for calibration, the remaining odd seeds for test
seeds = out['seed']; pts = np.array([f'{s}|{b}' for s, b in zip(out['src'], out['block'])]); split = np.where(seeds % 2 == 0, 0, 2).astype(np.int8)   # 0 train, 1 cal, 2 test
odd_pts = sorted({p for p, s, ip in zip(pts, seeds, out['is_pair']) if s % 2 == 1 and ip == 0}); rng = np.random.default_rng(0)
cal_pts = set(rng.choice(odd_pts, size=min(A.n_cal, len(odd_pts)), replace=False).tolist()); split[np.array([p in cal_pts for p in pts])] = 1; out['split'] = split
if A.split_from:
    S0 = np.load(A.split_from, allow_pickle=True); m0 = dict(zip([f'{s}|{b}' for s, b in zip(S0['src'], S0['block'])], S0['split'].tolist()))
    split = np.array([m0.get(p, int(v)) for p, v in zip(pts, split)], np.int8); out['split'] = split; out['split_from'] = np.array(A.split_from)
np.savez_compressed(A.out, **out)
n = len(rows); print(f'samples {n} (bad {bad}), fork points {len(set(pts))}, train/cal/test = {(split==0).sum()}/{(split==1).sum()}/{(split==2).sum()}; E distribution P/S/F_hb = {(out["E"]==0).sum()}/{((out["E"]==1)&(out["delta"]==1)).sum()}/{(out["E"]==2).sum()}, censored {(out["delta"]==0).sum()}; H rate {out["H"].mean():.2f}; {time.time()-t_:.0f}s -> {A.out}')
