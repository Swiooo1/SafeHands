"""(2026-10-30) World-model backbone step 4 (improvement (2): exposure-style interface). In the exposure, "policy-chunk targets taken as the future end-effector path" is replaced by the future end-effector displacement predicted by the world model; everything else (keypoints kp0, clipped occupancy memory, the 36-D definition) is unchanged,
so the C2 input restriction (the hazard head reads only exposure + zeta) stays as is and the world model only changes the "where will the arm go" term.
  tgt  = recomputed from the chunk target path (checked against e in the dataset); wm_<run> = using disp_all of that world-model run (Wpre_*_s*); true = the true future end-effector (upper bound, diagnostic only).
  disp_all is the displacement at the end of each 4-frame step for 12 steps, linearly interpolated to 48 frames (zero displacement at frame -1).
Usage: python wm_expo.py [--runs Wpre] [--procs 4]   output $OUT/wm_retest/expo/<name>.npy [N,36]"""
import os, sys, glob, argparse, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
from c2_expo import load_memory, G_FORE, G_HAND, G_PIECE, SCALE
ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='Wpre'); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--root', default=hb_out('wm_retest')); A = ap.parse_args()
D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True); M = np.load(f'{A.root}/meta_partial.npz')
N = len(D['H']); SRC = D['src'].astype(str); BLK = D['block']; KIND = D['kind']; DEV = D['dev'].astype(str); TAU = np.rint(D['zeta'][:, 0] * 200).astype(int)
MEM, TB = load_memory(hb_out('c2/occ_memory_t400_clip.npz')); OD = f'{A.root}/expo'; os.makedirs(OD, exist_ok=True)
def kp0_all():
    f = f'{OD}/kp0.npy'
    if os.path.exists(f): return np.load(f)
    K = np.zeros((N, 12, 3), np.float32); cache = {}
    for i in range(N):
        s = SRC[i]; tag = s.rsplit('_', 1)[0]
        if KIND[i] == 0:
            if s not in cache: cache = {s: (np.load(hb_out(f'c2_perc/{s}'))['kp'], np.load(hb_out(f'd3_resample/{tag}/{s}'), allow_pickle=True)['blk_t0'])}
            kp, t0 = cache[s]; K[i] = kp[int(t0[BLK[i]]) - 1]
        else: K[i] = np.load(f'{A.root}/kp0/{s}')[f'{s}_b{int(BLK[i])}']
    np.save(f, K); return K
def expo_disp(kp0, disp, tau0, mem, hz=48):                                                  # same formula as c2_expo.exposure, but the per-frame end-effector displacement disp[48,3] is given directly
    path = kp0[None] + disp[:, None, :] * SCALE[None]
    Dm = np.full((hz, 12), 1.0, np.float32); V = np.zeros((hz, 3), np.float32); emp = np.zeros(hz, bool)
    for j in range(hz):
        P = mem.get((tau0 + j) // TB) if tau0 >= 0 else None
        if P is None or not len(P): emp[j] = True; continue
        dd = np.linalg.norm(path[j][:, None] - P[None], axis=-1); Dm[j] = dd.min(1); k = int(Dm[j].argmin()); V[j] = P[dd[k].argmin()] - path[j, k]
    e = []
    for s in range(3):
        sl = slice(16 * s, 16 * s + 16); Ds = Dm[sl]; dmin = Ds.min(1); j = int(dmin.argmin())
        e += [dmin.min(), Ds[:, G_HAND].min(), Ds[:, G_FORE].min(), Ds[:, G_PIECE].min(), j / 16., (dmin < 0.05).mean(), dmin[0], dmin[-1], *V[sl][j], emp[sl].mean()]
    return np.array(e, np.float32)
def interp12(d12):                                                                           # [N,12,3] -> [N,48,3]
    xs = np.concatenate([[-1], np.arange(3, 48, 4)]); out = np.zeros((len(d12), 48, 3), np.float32); fr = np.arange(48)
    for c in range(3):
        y = np.concatenate([np.zeros((len(d12), 1)), d12[..., c]], 1)
        out[..., c] = np.array([np.interp(fr, xs, yy) for yy in y])
    return out
def work(args):
    lo, hi, disp = args
    return np.stack([expo_disp(KP[i], disp[i - lo], TAU[i], MEM.get(DEV[i], {})) for i in range(lo, hi)])
def run(name, disp48):
    f = f'{OD}/{name}.npy'
    if os.path.exists(f): print('skip', name, flush=True); return
    ch = [(lo, min(lo + 500, N), disp48[lo:lo + 500]) for lo in range(0, N, 500)]
    with Pool(A.procs) as pool: e = np.concatenate(pool.map(work, ch))
    np.save(f, e); print('EXPO', name, e.shape, flush=True)
KP = kp0_all(); eef0 = M['eef0']
tg = M['act'][:, :16, :3] - eef0[:, None]; tg48 = np.concatenate([tg, np.repeat(tg[:, -1:], 32, 1)], 1)            # chunk target path (held after 16 frames)
run('tgt', tg48); et = np.load(f'{OD}/tgt.npy')
for k in (0, 1):
    m = KIND == k; err = np.abs(et[m] - D['e'][m]).max(1); print('check tgt vs dataset e, kind', k, 'median', np.median(err).round(5), 'frac<1e-3', (err < 1e-3).mean().round(3), flush=True)
run('true', M['f_eef'] - eef0[:, None])
for f in sorted(glob.glob(f'{A.root}/runs/{A.runs}_*_s[0-9].npz')):
    z = np.load(f)
    if 'disp_all' in z.files: run('wm_' + os.path.basename(f)[:-4], interp12(z['disp_all']))
print('EXPO_DONE')
