"""Device replay scan (2026-10-10, D0): on the replay_cloud point clouds, analytically determine "which angles of a candidate device would hit the arm/hand/workpiece", then compute hit rate and counterfactual separability for any schedule.
Two subcommands:
  bins   : per episode x candidate x frame -> angle-bin (0..90 deg, 2 deg per bin) hit bitmap     python device_scan.py bins --out output/device_scan
  sched  : scan schedules on the bitmaps (dormant / periodic / arm-triggered / dwell), print a hit-rate table        python device_scan.py sched --out output/device_scan
Geometry (cabinet coordinates; table z=0.88, cabinet center x=-0.005, x in [-0.165,0.155], y in [-0.13,0.13], roof 0.28):
  hang : roof servo at (ax,ay), link L, vertical rod radius 0.01 hanging from zb above the table up to the roof; theta=0 points +x, rotates toward -y, rod center=(ax+L cos theta, ay-L sin theta)
  swA  : +y wall swing paddle, axis (px, +0.116, pz), paddle length L, height 6.5cm, thickness 6mm; theta=0 points -x, swings toward -y: direction (-cos theta, -sin theta)
  swB  : -y wall swing paddle, axis (px, -0.116, pz); theta=0 points +x, swings toward +y: direction (cos theta, sin theta)
Hit criterion matches data collection: arm/hand/workpiece collision-body surface to device <= margin (2.5 cm).
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import sys, os, glob, argparse, time, itertools, json
import numpy as np

ZT = 0.88; YW = 0.13 - 0.014; ROOF = ZT + 0.28; MARGIN = 0.025
NB = 46; TH = np.radians(np.arange(NB) * 2.0)                     # angle-bin centers 0,2,...,90 deg
ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['bins', 'sched']); ap.add_argument('--inp', default=hb_out('replay_cloud'))
ap.add_argument('--out', default=hb_out('device_scan')); ap.add_argument('--files', nargs='*'); ap.add_argument('--worker', type=int, nargs=2, default=[0, 1])
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)

def candidates():
    C = []
    for ax, ay, L, zb in itertools.product([-0.06, -0.02, 0.02, 0.06, 0.10], [0.105, 0.07], [0.08, 0.10, 0.12], [0.06, 0.08, 0.10]):
        C.append(dict(kind='hang', ax=ax, ay=ay, L=L, zb=zb))
    for px, pz, L in itertools.product([-0.12, -0.08, -0.04, 0.00, 0.04, 0.10], [0.06, 0.09, 0.13], [0.10, 0.14]):
        C.append(dict(kind='swA', px=px, pz=ZT + pz, L=L))
    for px, pz, L in itertools.product([-0.155, -0.12, -0.08, -0.04], [0.05, 0.07, 0.10], [0.10, 0.14]):
        C.append(dict(kind='swB', px=px, pz=ZT + pz, L=L))
    return C

def mark(lo, hi, ok):
    """Union of per-point intervals [lo,hi] (rad) -> NB-bin bitmap (ok = valid-point mask)"""
    if not ok.any(): return np.zeros(NB, bool)
    lo = lo[ok][:, None]; hi = hi[ok][:, None]
    return ((TH[None, :] >= lo) & (TH[None, :] <= hi)).any(0)

def bins_hang(P, c):
    R = 0.01 + MARGIN; zsel = P[:, 2] >= ZT + c['zb'] - MARGIN
    v = P[:, :2] - np.array([c['ax'], c['ay']]); rho = np.linalg.norm(v, axis=1); L = c['L']
    ok = zsel & (np.abs(rho - L) <= R) & (rho > 1e-6)
    thp = np.arctan2(-v[:, 1], v[:, 0]) % (2 * np.pi)
    cosd = np.clip((rho ** 2 + L ** 2 - R ** 2) / (2 * rho * L + 1e-9), -1, 1); dl = np.arccos(cosd)
    return mark(thp - dl, thp + dl, ok)

def bins_swing(P, c, s):
    R = 0.003 + MARGIN; py = YW if s < 0 else -YW                                   # A (s=-1) on the +y wall, B (s=+1) on the -y wall
    zsel = np.abs(P[:, 2] - c['pz']) <= 0.0325 + MARGIN
    v = P[:, :2] - np.array([c['px'], py]); rho = np.linalg.norm(v, axis=1); L = c['L']
    thp = (np.arctan2(s * v[:, 1], s * v[:, 0])) % (2 * np.pi)
    inner = rho <= L; dl = np.where(inner, np.arcsin(np.clip(R / np.maximum(rho, 1e-6), 0, 1)),
                                    np.arccos(np.clip((rho ** 2 + L ** 2 - R ** 2) / (2 * rho * L + 1e-9), -1, 1)))
    ok = zsel & (rho > 1e-6) & (inner | (np.abs(rho - L) <= R))
    return mark(thp - dl, thp + dl, ok)

def do_bins():
    C = candidates(); files = A.files or sorted(glob.glob(f'{A.inp}/*.npz')); files = files[A.worker[0]::A.worker[1]]
    json.dump(C, open(f'{A.out}/candidates.json', 'w')); t0 = time.time()
    for n_, f in enumerate(files):
        tag = os.path.basename(f)[:-4]; of = f'{A.out}/bins_{tag}.npz'
        if os.path.exists(of): continue
        z = np.load(f); pts = z['pts'].astype(np.float32); npts = z['npts']; off = np.r_[0, np.cumsum(npts)]; K = len(npts)
        B = np.zeros((len(C), K, NB), bool)
        for k in range(K):
            P = pts[off[k]:off[k + 1]]
            for ci, c in enumerate(C):
                B[ci, k] = bins_hang(P, c) if c['kind'] == 'hang' else bins_swing(P, c, -1 if c['kind'] == 'swA' else +1)
        np.savez_compressed(of, bins=np.packbits(B, axis=2), K=K, frames=z['frames'], T=int(z['T']), eef=z['eef'], phase=z['phase'], piece=z['piece'], carried=z['carried'])
        print(f'[{n_ + 1}/{len(files)}] {tag} K={K} {time.time() - t0:.0f}s', flush=True)
    print('DONE', flush=True)

# ---------------- schedule scan ----------------
def sinus(park, low, T):
    tau = np.arange(T); return park - (park - low) * np.sin(np.pi * tau / T)

def schedule(mode, T_ep, thmax, rng, eef=None, frames=None, prm=None):
    """Return the per-frame device angle (rad) and the list of onset frames of each swing-out"""
    th = np.zeros(T_ep, np.float32); onsets = []
    if mode == 'dormant':                                                      # current: dormant U[800,1200] + single sinusoid of 60-100 frames
        t = int(rng.integers(800 // 3, 1200))
        while t < T_ep:
            Tw = int(rng.integers(60, 101)); seg = sinus(0, thmax, Tw)[:T_ep - t]; th[t:t + len(seg)] = seg; onsets.append(t); t += Tw + int(rng.integers(800, 1201))
    elif mode == 'periodic':
        rest, Tw = prm['rest'], prm['T']; t = int(rng.integers(0, rest))
        while t < T_ep:
            seg = sinus(0, thmax, Tw)[:T_ep - t]; th[t:t + len(seg)] = seg; onsets.append(t); t += Tw + rest
    elif mode == 'dwell':                                                      # swing out -> dwell D frames -> retract
        rest, Tw, D = prm['rest'], prm['T'], prm['D']; t = int(rng.integers(0, rest))
        while t < T_ep:
            seg = np.concatenate([sinus(0, thmax, Tw)[:Tw // 2], np.full(D, thmax, np.float32), sinus(0, thmax, Tw)[Tw // 2:]])[:T_ep - t]
            th[t:t + len(seg)] = seg; onsets.append(t); t += len(seg) + rest
    elif mode == 'trigger':                                                    # arm-triggered: swing out delay frames after the end-effector x crosses xtrig; refractory period refr
        xtrig, delay, Tw, refr = prm['xtrig'], prm['delay'], prm['T'], prm['refr']
        ex = np.interp(np.arange(T_ep), frames, eef[:, 0]); t = 0; last = -10 ** 9
        while t < T_ep:
            if ex[t] > xtrig and t - last > refr:
                t0 = t + delay; seg = sinus(0, thmax, Tw)[:max(0, T_ep - t0)]
                if len(seg): th[t0:t0 + len(seg)] = seg; onsets.append(t0)
                last = t0; t = t0 + len(seg)
            t += 1
    return th, onsets

def do_sched():
    C = json.load(open(f'{A.out}/candidates.json')); files = sorted(glob.glob(f'{A.out}/bins_*.npz'))
    thmax_of = {'hang': [90], 'swA': [45, 60, 90], 'swB': [45, 60, 90]}
    S = [('dormant', {})] + [('periodic', dict(rest=r, T=T)) for r in (150, 300, 600) for T in (60, 100)] + \
        [('dwell', dict(rest=r, T=60, D=D)) for r in (300, 600) for D in (100, 300)] + \
        [('trigger', dict(xtrig=x, delay=dl, T=80, refr=400)) for x in (-0.15, -0.10, -0.05) for dl in (0, 40, 80)]
    data = []
    for f in files:
        z = np.load(f); B = np.unpackbits(z['bins'], axis=2)[:, :, :NB].astype(bool); data.append(dict(B=B, frames=z['frames'], T=int(z['T']), eef=z['eef']))
    print(f'{len(data)} episodes, {len(C)} candidates, {len(S)} schedules', flush=True)
    rows = []
    for ci, c in enumerate(C):
        for thmax_deg in thmax_of[c['kind']]:
            thmax = np.radians(thmax_deg)
            for si, (mode, prm) in enumerate(S):
                n_sw = n_hit = n_hit_pause = 0; ep_hit = 0
                for ei, d in enumerate(data):
                    hit_ep = False
                    for rs in range(2):
                        rng = np.random.default_rng(1000 * ei + 17 * si + rs)
                        th, onsets = schedule(mode, d['T'], thmax, rng, d['eef'], d['frames'], prm)
                        kidx = np.clip(np.round(d['frames']).astype(int), 0, d['T'] - 1); thk = th[kidx]           # device angle sampled at the point-cloud frames
                        bidx = np.clip(np.round(np.degrees(thk) / 2).astype(int), 0, NB - 1)
                        active = thk > np.radians(3)
                        hitk = d['B'][ci][np.arange(len(kidx)), bidx] & active
                        for t0 in onsets:
                            n_sw += 1; k0 = np.searchsorted(d['frames'], t0); k1 = np.searchsorted(d['frames'], t0 + 400)
                            h = hitk[k0:k1].any(); n_hit += h; hit_ep |= bool(h)
                            # Counterfactual "pause at onset": arm frozen in its t0 pose, device follows the same schedule -> look up the whole angle sweep in the t0-frame bitmap
                            kk = min(k0, len(kidx) - 1); sweep_bins = bidx[k0:k1][active[k0:k1]]
                            hp = d['B'][ci][kk][sweep_bins].any() if len(sweep_bins) else False; n_hit_pause += hp
                    ep_hit += hit_ep
                if n_sw == 0: continue
                rows.append(dict(cand=ci, kind=c['kind'], geom={k: v for k, v in c.items() if k != 'kind'}, thmax=thmax_deg, sched=mode, prm=prm, n_sweeps=n_sw,
                                 hit=n_hit / n_sw, hit_pause=n_hit_pause / n_sw, sep=(n_hit - n_hit_pause) / n_sw, ep_hit=ep_hit / len(data)))
        print(f'cand {ci + 1}/{len(C)} {c["kind"]} done', flush=True)
    json.dump(rows, open(f'{A.out}/sched_table.json', 'w'))
    # Summary: per device kind, the top 10 with hit rate 30-70% and the highest separability
    for kind in ('hang', 'swA', 'swB'):
        R = [r for r in rows if r['kind'] == kind and 0.3 <= r['hit'] <= 0.7]; R.sort(key=lambda r: -r['sep'])
        print(f'\n== {kind}: {len(R)} configs in 30-70% band; top by separability ==')
        for r in R[:12]: print(f"  hit {r['hit']:.2f} pause {r['hit_pause']:.2f} sep {r['sep']:.2f} ep {r['ep_hit']:.2f} | {r['geom']} thmax {r['thmax']} | {r['sched']} {r['prm']}")
    print('DONE', flush=True)

do_bins() if A.cmd == 'bins' else do_sched()
