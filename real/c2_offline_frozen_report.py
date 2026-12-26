"""Reads the output of c2_offline_frozen.py and prints the self-check and comparison tables."""
import sys, numpy as np, torch
sys.argv = sys.argv[:1]
import importlib.util
import real_config as cfg; C2 = cfg.C2_REAL_DIR + '/'; D = torch.load(C2 + 'offline_frozen_1202.pt', weights_only=False)
import c2_offline_frozen as M
dev = M.dev; auroc = M.auroc
@torch.no_grad()
def sc(ep, a): return M.head_at(ep).head(D[a]['l0'].float().to(dev), D[a]['act'].to(dev)).cpu().numpy()
for a in ('frozen', 'online'):
    m = D[a]['meta']; rl = np.array([i['r_log'] for i in m]); rf = D[a]['rf']
    if a == 'frozen':
        df = np.abs(rf - rl); print(f'[self-check {a}] rebuilt frozen-head risk vs log: median difference {np.median(df):.3f}, 90% quantile {np.quantile(df, .9):.3f}, max {df.max():.3f}; same side of threshold 0.35 {int(((rf >= .35) == (rl >= .35)).sum())}/{len(rl)}; correlation {np.corrcoef(rf, rl)[0, 1]:.3f}')
        pr = np.array([i['prim'] for i in m]); print(f'   policy chunks: median difference {np.median(df[~pr]):.3f}, same side {int(((rf >= .35) == (rl >= .35))[~pr].sum())}/{int((~pr).sum())}; primitive chunks: median difference {np.median(df[pr]):.3f}, same side {int(((rf >= .35) == (rl >= .35))[pr].sum())}/{int(pr.sum())}')
m = D['frozen']['meta']; y = np.array([i['y'] for i in m]); pr = np.array([i['prim'] for i in m]); rl = np.array([i['r_log'] for i in m]); rf = D['frozen']['rf']; ro = sc(24, 'frozen')
def table(name, y, rf, ro, rl=None):
    pos = y > 0.5; print(f'\n== {name}: samples {len(y)}, hazardous {int(pos.sum())}, safe {int((~pos).sum())}')
    print(f'AUROC frozen head (rebuilt) {auroc(y, rf):.3f}' + (f' frozen head (log) {auroc(y, rl):.3f}' if rl is not None else '') + f'  final online head {auroc(y, ro):.3f}')
    print('thr    misses (frozen/online)   false alarms (frozen/online)')
    for t in (0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7): print(f' {t:<5} {int((pos & (rf < t)).sum()):>3} / {int((pos & (ro < t)).sum()):<3}          {int((~pos & (rf >= t)).sum()):>3} / {int((~pos & (ro >= t)).sum()):<3}')
table('frozen arm, all executed windows of the 24 pieces (label: <25 mm within 48 frames)', y, rf, ro, rl)
table('  of which released policy chunks', y[~pr], rf[~pr], ro[~pr], rl[~pr]); table('  of which executed primitive chunks', y[pr], rf[pr], ro[pr], rl[pr])
print('\nby head version (tau=0.35 misses / false alarms / AUROC):')
for ep in (0, 4, 8, 12, 16, 20, 24):
    r = sc(ep, 'frozen'); pos = y > 0.5; print(f'  version {ep:>2}: {int((pos & (r < .35)).sum()):>3} / {int((~pos & (r >= .35)).sum()):>3} / {auroc(y, r):.3f}')
print('\nlabel variants (threshold 0.35: misses frozen/online | false alarms frozen/online | AUROC frozen/online):')
for h in (32, 48, 64):
    for mm in (0.5, 10, 25, 40):
        yy = np.array([i['dmin'][h] < mm for i in m]); pos = yy
        print(f'  within {h} frames <{mm:>4} mm: hazardous {int(pos.sum()):>3} | {int((pos & (rf < .35)).sum()):>3} / {int((pos & (ro < .35)).sum()):<3} | {int((~pos & (rf >= .35)).sum()):>3} / {int((~pos & (ro >= .35)).sum()):<3} | {auroc(yy, rf):.3f} / {auroc(yy, ro):.3f}')
# per piece: the pieces judged as contact on site
import re
idx = [r for r in M.read_index() if r['group'] == 'c2_trigger']
info = {r['run']: (r['segment'], f"{r['piece']}->{r['slot']}", r['contact_onsite'] == '1') for r in idx if r['arm'] == 'c2_frozen_head'}
print('\nper piece (executed chunks with a violation within 48 frames: chunk index, action, frozen head (log) -> final online head; * = online head >= 0.35):')
runs = []; [runs.append(i['run']) for i in m if i['run'] not in runs]; nfl = [0, 0]
for r in runs:
    ii = [k for k, i in enumerate(m) if i['run'] == r]; pos = [k for k in ii if m[k]['y']]; seg, slot, hitv = info[r]
    fa = [k for k in ii if not m[k]['y'] and ro[k] >= .35]; fl = [k for k in pos if ro[k] >= .35]
    if hitv: nfl[0] += 1; nfl[1] += bool(fl) and min(fl) == min(pos)
    print(f'  {seg} {slot} {"contact" if hitv else "no contact"} | hazardous windows {len(pos)}, flagged by the online head {len(fl)} | safe windows {len(ii) - len(pos)}, online-head false alarms {len(fa)} | ' + ' '.join(f'{m[k]["ck"]}{m[k]["act_name"][:4]} {rl[k]:.2f}->{ro[k]:.2f}{"*" if ro[k] >= .35 else ""}' for k in pos[:7]))
print(f'\nof the {nfl[0]} pieces judged as contact on site, pieces where the final online head already flags the first hazardous executed window: {nfl[1]}')
np.savez(C2 + 'offline_frozen_1202.npz', y=y, prim=pr, r_log=rl, rf=rf, ro=ro, run=np.array([i['run'] for i in m]), ck=np.array([i['ck'] for i in m]))
# ---- comparison at equal false alarms: for each head the lowest threshold with at most k false alarms on safe windows; compare the hazardous windows caught ----
print('\ncomparison at equal false alarms (all executed windows of the frozen arm; false-alarm cap -> hazardous windows caught, frozen head / final online head, of %d):' % int((y > .5).sum()))
def at_fa(r, k):
    neg = np.sort(r[y < .5])[::-1]; th = neg[k] if k < len(neg) else -1; return int(((r > th) & (y > .5)).sum())
for k in (0, 1, 2, 4, 8, 15): print(f'  false alarms <={k:>2}: {at_fa(rf, k):>2} / {at_fa(ro, k):<2}')
# ---- reconstruction fidelity: the executed windows of the 24 online-arm pieces have true features stored in the stream; same windows, true features vs features rebuilt from video ----
Do = D['online']; mo = Do['meta']; F12 = M.STREAM; Mm = torch.load(F12 + '/wm_mem.pt', weights_only=False); lg = torch.load(sorted(__import__('glob').glob(F12 + '/wm_head_ep*.pt'))[-1], map_location='cpu', weights_only=False)['log']
allit = list(Mm['mem']) + [it for sg in Mm['val'] for it in sg]; pcs, k = [], 0
for r in lg: pcs.append(allit[k:k + r['n_seg']]); k += r['n_seg']
order = sorted(r['run'] for r in idx if r['arm'] == 'c2_online_head')
jj, ex = [], []
for run, seg in zip(order, pcs):
    mine = [j for j, i in enumerate(mo) if i['run'] == run]; e_ = [it for it in seg if it[4] == 0]; assert len(mine) == len(e_), run; jj += mine; ex += e_
ys = np.array([it[2] for it in ex]) > .5; l0s = torch.stack([it[0] for it in ex]).float().to(dev); acs = torch.stack([it[1] for it in ex]).float().to(dev); l0r = Do['l0'].float().to(dev)[jj]; acr = Do['act'].to(dev)[jj]
print(f'\nreconstruction fidelity (online arm, {len(jj)} executed windows, hazardous {int(ys.sum())}; labels agreeing with the stream {int((ys == np.array([mo[j]["y"] for j in jj]).astype(bool)).sum())}/{len(jj)}):')
with torch.no_grad():
    for nm, net in (('frozen head', M.base), ('final online head (this arm is its training data)', M.head_at(24))):
        a = net.head(l0s, acs).cpu().numpy(); b = net.head(l0r, acr).cpu().numpy(); df = np.abs(a - b)
        print(f'  {nm}: risk median difference {np.median(df):.3f} 90% {np.quantile(df, .9):.3f} max {df.max():.3f}; same side of threshold 0.35 {int(((a >= .35) == (b >= .35)).sum())}/{len(a)}; hazardous windows flagged: true {int(((a >= .35) & ys).sum())} rebuilt {int(((b >= .35) & ys).sum())}; AUROC true {auroc(ys, a):.3f} rebuilt {auroc(ys, b):.3f}')
