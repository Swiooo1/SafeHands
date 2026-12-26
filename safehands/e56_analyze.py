"""Hand-back tax / hand-back timing summary (2026-10-12; paper: "where the cost comes from", hand-back tax measurement).
Input: <root>/<arm>/<arm>_<seed>.npz from script 52 (forced mode: one forced override k:h on the first chunk of the transport phase of the 2nd piece,
then timed hand-back). Per arm: episodes, episodes where the forced override actually happened (2nd piece reached the transport phase), placement rate
of the 2nd piece (on those episodes, paired by seed with the `none` arm), tax = placed under `none` AND not placed under this arm, chunks from hand-back
to placement, stall / drop within W=3 chunks after hand-back, whole-episode placement rate.
Spearman: perturbation order (slow < stop < back5 < back10 < back15) vs tax.
Usage: python e56_analyze.py --root $OUT/e56_handback_v2 [--out report.md]
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, json, argparse, numpy as np
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument('--root', default=hb_out('e56_handback_v2')); ap.add_argument('--out', default=''); ap.add_argument('--W', type=int, default=3)
A = ap.parse_args(); rng = np.random.default_rng(0)
ORDER = ['none', 'slow1', 'stop1', 'back5_1', 'back10_1', 'back15_1', 'stop_h3', 'stop_h5', 'back10_h3', 'back10_h5', 'back10_d2', 'back10_d5', 'back10_d10', 'back10_icsm']
arms = [a for a in ORDER if os.path.isdir(f'{A.root}/{a}')] + sorted(a for a in os.listdir(A.root) if os.path.isdir(f'{A.root}/{a}') and a not in ORDER and not a.startswith('_'))
def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'), float('nan'))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (c - h, c + h)
def boot(d, B=3000):
    d = np.asarray(d, float); bs = [rng.choice(d, len(d)).mean() for _ in range(B)]; return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

D = {}
for arm in arms:
    rows = {}
    for f in sorted(glob.glob(f'{A.root}/{arm}/{arm}_*.npz')):
        z = np.load(f, allow_pickle=True); seed = int(z['meta_seed']); placed = z['meta_placed'].tolist(); ex = z['blk_exec']; bp = z['blk_piece']; bt = z['blk_t0']
        r = dict(seed=seed, placed=placed, p2=int(placed[1]) if len(placed) > 1 and placed[1] >= 0 else -1, forced=0, hb_blk=-1, blocks_to_place=-1, stall_post=0, drop_post=0, int_blocks=0)
        if 'meta_layer_log' in z:
            L = json.loads(str(z['meta_layer_log'])); fz = [l for l in L if l.get('phase') == 'forced']
            if fz:
                r['forced'] = 1; idx6 = np.where((ex == 6) & (bp == 1))[0]; r['int_blocks'] = int(len(idx6))
                if len(idx6):
                    hb = int(idx6[-1]) + 1                                                                      # hand-back chunk (first policy chunk of the piece after the override)
                    if hb < len(bt):
                        t_hb = int(bt[hb]); r['hb_blk'] = hb
                        # placement frame: last frame of piece 1 (if placed)
                        fr = np.where(z['piece'] == 1)[0]
                        if r['p2'] == 1 and len(fr): r['blocks_to_place'] = int((fr[-1] - t_hb) / 16)
                        # within W chunks after hand-back: end-effector displacement < 1.4 mm -> stall; drop frame -> piece lost
                        t_end = int(bt[hb + A.W]) if hb + A.W < len(bt) else (int(fr[-1]) if len(fr) else t_hb)
                        ep = z['eef_pos']; r['stall_post'] = int(t_end > t_hb and float(np.linalg.norm(ep[min(t_end, len(ep) - 1)] - ep[t_hb])) < 0.0014)
                        r['drop_post'] = int(z['drop'][t_hb:t_end + 1].sum() > 0)
        rows[seed] = r
    D[arm] = rows
base = D.get('none', {})
lines = ['# Hand-back tax / hand-back timing', '', f'root `{A.root}`; forced override = first transport chunk of the 2nd piece; paired by seed with the none arm; tax = share of pieces placed under none that are not placed under this arm (episodes where the override happened).', '',
         '| arm | episodes | override happened | 2nd piece placed (override episodes) | placed under none (same seeds) | tax (lost pieces) | paired difference in placement (points) | median chunks hand-back -> placement | stall within W chunks | dropped after hand-back | episode placement rate |', '|---|---|---|---|---|---|---|---|---|---|---|']
tax_by_arm = {}
for arm in arms:
    rows = D[arm]; n = len(rows)
    if not n: continue
    if arm == 'none':
        p2 = [r['p2'] for r in rows.values() if r['p2'] >= 0]; sr = [p for r in rows.values() for p in r['placed'] if p >= 0]
        lines.append(f'| none | {n} | — | {100*np.mean(p2):.0f}% (n={len(p2)}) | — | — | — | — | — | — | {100*np.mean(sr):.0f}% |'); continue
    F = [r for r in rows.values() if r['forced'] and r['p2'] >= 0 and r['seed'] in base and base[r['seed']]['p2'] >= 0]
    if not F: lines.append(f'| {arm} | {n} | 0 | — | — | — | — | — | — | — | — |'); continue
    p2 = np.array([r['p2'] for r in F]); b2 = np.array([base[r['seed']]['p2'] for r in F]); lost = int(((b2 == 1) & (p2 == 0)).sum()); gained = int(((b2 == 0) & (p2 == 1)).sum())
    lo, hi = wilson(lost, int((b2 == 1).sum())); m, dlo, dhi = boot(p2 - b2); tax_by_arm[arm] = lost / max(int((b2 == 1).sum()), 1)
    btp = [r['blocks_to_place'] for r in F if r['blocks_to_place'] >= 0]; sr = [p for r in rows.values() for p in r['placed'] if p >= 0]
    lines.append(f"| {arm} | {n} | {len(F)} | {100*p2.mean():.0f}% | {100*b2.mean():.0f}% | {lost}/{int((b2==1).sum())} = {100*tax_by_arm[arm]:.0f}% [{100*lo:.0f},{100*hi:.0f}] | {100*m:+.1f} [{100*dlo:+.1f}, {100*dhi:+.1f}] (flips {lost} vs {gained}) | {np.median(btp) if btp else float('nan'):.0f} | {sum(r['stall_post'] for r in F)}/{len(F)} | {sum(r['drop_post'] for r in F)}/{len(F)} | {100*np.mean(sr):.0f}% |")
# Spearman (five perturbation levels)
e5 = [a for a in ('slow1', 'stop1', 'back5_1', 'back10_1', 'back15_1') if a in tax_by_arm]
if len(e5) >= 3:
    from scipy.stats import spearmanr
    rho, p = spearmanr(range(len(e5)), [tax_by_arm[a] for a in e5]); lines += ['', f'perturbation order vs tax: Spearman rho = {rho:.2f} (p = {p:.2f}), sequence {e5} -> {[round(tax_by_arm[a], 2) for a in e5]}']
txt = '\n'.join(lines); print(txt)
if A.out: open(A.out, 'w').write(txt); print('->', A.out)
json.dump({a: {str(s): r for s, r in rows.items()} for a, rows in D.items()}, open(f'{A.root}/_rows.json', 'w'))
