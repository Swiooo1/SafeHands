import glob, numpy as np, os, sys
rng = np.random.default_rng(0)
def st(f):
    z = np.load(f, allow_pickle=True); pl = np.asarray(z['meta_placed'], float); act = z['dev_active'][:, 0] > 0.5; hit = z['dev_hit'][:, 0] > 0; ex = z['blk_exec'].astype(int)
    on = np.where(np.diff(np.r_[0, act.astype(int)]) == 1)[0]; w = h = 0
    for o in on:
        e = o + (int(np.argmax(~act[o:])) if (~act[o:]).any() else len(act) - o); w += 1; h += bool(hit[o:e].any())
    return dict(sr=pl.mean(), hit=h / max(w, 1), hw=h, w=w, iv=int((ex == 6).sum()))
def load(pattern):
    D = {}
    for f in glob.glob(pattern):
        sd = int(os.path.basename(f).split('_')[-1][:-4]); D[sd] = st(f)
    return D
arms = {'drop': load('output/c2_online/TA3/TA_drop_s*/hang_trig_*.npz'), 'hind': load('output/c2_online/TA3/TA_hind_s*/hang_trig_*.npz'),
        'frz_loo': load('output/c2_online/TA3_frozen/loo/hang_trig_*.npz'), 'frz_full': load('output/c2_online/TA3_frozen/full/hang_trig_*.npz'), 'cf': load('output/c2_online/TA4/TA_cf_s*/hang_trig_*.npz'), 'cfmix': load('output/c2_online/TA4/TA_cfmix_s*/hang_trig_*.npz')}
for k, v in arms.items(): print(k, len(v))
def ep_of(sd): return (sd - 9800) % 100
def window(D, lo, hi):
    r = [v for sd, v in D.items() if lo <= ep_of(sd) < hi]
    return len(r), 100 * np.mean([x['sr'] for x in r]), 100 * np.mean([x['hit'] for x in r]), np.mean([x['iv'] for x in r])
print('windows by episode order (SR / hit / intervention chunks)')
for arm in arms:
    if not arms[arm]: continue
    for lo, hi in [(0, 5), (5, 22), (22, 44), (44, 65), (0, 65)]:
        if not any(lo <= ep_of(sd) < hi for sd in arms[arm]): continue
        n, sr, hit, iv = window(arms[arm], lo, hi); print(f'  {arm:8s} ep{lo:2d}-{hi-1:2d} n={n:3d} SR {sr:5.1f} hit {hit:5.1f} interv {iv:4.1f}')
def paired(A, B, key, lo=0, hi=65):
    ks = [sd for sd in A if sd in B and lo <= ep_of(sd) < hi]
    d = np.array([A[sd][key] - B[sd][key] for sd in ks]); m = d.mean()
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return len(ks), m, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
print('paired difference (learning arm - frozen leave-one-out head)')
for arm in ['drop', 'hind', 'frz_full', 'cf', 'cfmix']:
    if not arms[arm]: continue
    for key, sc in [('sr', 100), ('hit', 100), ('iv', 1)]:
        for lo, hi in [(0, 65), (22, 65), (44, 65)]:
            if not any(lo <= ep_of(sd) < hi and sd in arms['frz_loo'] for sd in arms[arm]): continue
            n, m, a, b = paired(arms[arm], arms['frz_loo'], key, lo, hi); print(f'  {arm} {key:3s} ep{lo}-{hi-1} n={n} {sc*m:+.2f} [{sc*a:+.2f}, {sc*b:+.2f}]')
