"""Export the device spatio-temporal occupancy memory (2026-10-16): perceived point clouds from training episodes (even seeds), binned by "frames since onset tau" (2 frames), 1 cm voxel dedup, saved as {device|bin: points[N,3]}, used by the safety primitive "retreat away from the device occupancy region".
Usage: python c2_occ_export.py [--perc output/c2_perc] [--out output/c2/occ_memory.npz]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, glob, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--perc', default=hb_out('c2_perc')); ap.add_argument('--out', default=hb_out('c2/occ_memory.npz'))
ap.add_argument('--vox', type=float, default=0.01); ap.add_argument('--tbin', type=int, default=2); ap.add_argument('--tmax', type=int, default=300)
ap.add_argument('--ws', default='-0.45,0.45,-0.40,0.40,0.80,1.30', help='workspace AABB xmin,xmax,ymin,ymax,zmin,zmax (m); points outside are dropped (10-29: far-plane depth leaked ~274 m ghost points)')
A = ap.parse_args(); WS = np.array([float(v) for v in A.ws.split(',')], np.float32).reshape(3, 2); n_in = n_all = 0
occ = {}
for f in sorted(glob.glob(os.path.join(A.perc, '*.npz'))):
    p = np.load(f)
    if int(p['seed']) % 2: continue
    dv = str(p['tag']).split('_')[0]; n = p['npts']; s = p['dev_since']; cl = p['cloud']
    for t in np.where(p['done'] & (n > 0) & (s >= 1) & (s <= A.tmax))[0]:
        P = cl[t, :n[t]].astype(np.float32); keep = np.all((P >= WS[:, 0]) & (P <= WS[:, 1]), axis=1); n_all += len(P); n_in += int(keep.sum()); P = P[keep]
        if len(P): occ.setdefault(f'{dv}|{int(s[t]) // A.tbin}', set()).update(map(tuple, np.floor(P / A.vox).astype(int)))
np.savez_compressed(A.out, **{k: ((np.array(sorted(v)) + 0.5) * A.vox).astype(np.float32) for k, v in occ.items()}, tbin=A.tbin)
print('WS_CLIP kept', n_in, '/', n_all, 'points'); print('OCC_EXPORT_DONE', len(occ), 'bins', {dv: sum(1 for k in occ if k.startswith(dv + '|')) for dv in ('hang', 'door', 'flap')})
