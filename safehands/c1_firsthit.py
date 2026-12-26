"""(2026-10-17) First-hit attribution (per swing-out): in each device-onset window, at which frame after onset the first arm/hand hit (entering the 2.5 cm margin) happens and what the shield was doing then.
Later hits/interventions in the same window are downstream of the first hit and are not counted separately. Window = rising to falling edge of dev_active (dwell = 30 frames swing-out, 300 hold, 30 retract).
Categories (from the safety-layer log of the chunk containing the hit frame; log index = chunk index in the episode):
  off      shield inactive (frames since onset outside [1, TMAX], log tau out of range)
  pass     shield checked the policy chunk and let it through (r_pi < tau)
  handback previous chunk was an intervention, this chunk hands back to the policy
  prim     this chunk executes a shield-chosen primitive (records primitive name and r_k at pick time)
  pre      already inside the margin before the onset frame (arm parked on the swing path)
Usage: python c1_firsthit.py <root dir> <arm> [<arm> ...]"""
import sys, glob, json, collections
import numpy as np
root = sys.argv[1]; arms = sys.argv[2:]
for arm in arms:
    for sch in ('trig', 'dwell'):
        C = collections.Counter(); taus = collections.defaultdict(list); prims = collections.Counter(); rpi = []; nwin = 0; nhit = 0; ph = collections.Counter()
        for f in sorted(glob.glob(f'{root}/{arm}/*_{sch}/*.npz')):
            try:
                z = np.load(f, allow_pickle=True); L = json.loads(str(z['meta_layer_log']))
            except Exception:
                continue
            act = z['dev_active'][:, 0] > 0.5; hit = z['dev_hit'][:, 0] > 0; so = np.asarray(z['dev_since_onset'])[:, 0]; t0 = z['blk_t0'].astype(int); ex = z['blk_exec'].astype(int)
            on = np.where(np.diff(np.r_[0, act.astype(int)]) == 1)[0]
            for o in on:
                e = o + (int(np.argmax(~act[o:])) if (~act[o:]).any() else len(act) - o); nwin += 1
                w = np.where(hit[o:e])[0]
                if not len(w): continue
                th = o + int(w[0]); nhit += 1; tau = int(so[th]); b = int(np.searchsorted(t0, th, side='right') - 1)
                Lb = L[b] if 0 <= b < len(L) else {}; Lp = L[b - 1] if 1 <= b <= len(L) else {}
                if th == o or (o > 0 and hit[o - 1]): cat = 'pre'
                elif ex[b] == 6 and Lb.get('phase') == 'egh': cat = 'prim'; prims[Lb.get('k')] += 1
                elif Lp.get('phase') == 'egh' and Lb.get('act') == 'cont': cat = 'handback'
                elif Lb.get('act') == 'cont' and 'r_pi' not in Lb: cat = 'off'                       # shield did not check (outside window or not onset)
                elif Lb.get('act') == 'cont': cat = 'pass'; rpi.append(Lb['r_pi'])
                else: cat = 'other'
                C[cat] += 1; taus[cat].append(tau)
                phase = 'ramp' if tau <= 30 else ('hold' if tau <= 330 else 'retract+')
                ph[phase] += 1
        if not nwin: continue
        print(f"== {arm} {sch}: windows {nwin}, windows with a hit {nhit} ({nhit / nwin:.0%}); first-hit phase {dict(ph)}")
        for c, n in C.most_common():
            t = np.array(taus[c]); print(f"   {c:8s} {n:3d} ({n / max(nhit, 1):.0%})  tau median {np.median(t):.0f} [{np.percentile(t, 25):.0f}-{np.percentile(t, 75):.0f}]")
        if prims: print(f"   prim at first hit: {dict(prims.most_common())}")
        if rpi: r = np.array(rpi, float); print(f"   pass: r_pi at the passed block median {np.nanmedian(r):.3f}, <0.1 {np.nanmean(r < 0.1):.0%}")
