"""Validation of the perceived device point cloud (2026-10-15): discriminability of the perceived distance (body keypoints -> nearest device cloud point) for ground-truth hits dev_hit.
Usage: python perceive_check.py <perceive output.npz> ..."""
import sys, numpy as np
def roc_auc_score(y, s):
    y = np.asarray(y); s = np.asarray(s, float); o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                                                  # ties get the average rank
        mk = s == v
        if mk.sum() > 1: r[mk] = r[mk].mean()
    n1 = y.sum(); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
if __name__ == '__main__':
    rows = []
    for f in sys.argv[1:]:
        p = np.load(f); T = np.where(p['done'])[0]; n = p['npts'][T]
        D = np.full(len(T), 1.0, np.float32)
        for j, t in enumerate(T):
            if n[j]: D[j] = np.linalg.norm(p['kp'][t][:, None] - p['cloud'][t, :n[j]].astype(np.float32)[None], axis=-1).min()
        h = p['dev_hit'][T].astype(int); act = p['dev_active'][T] > 0; tag = str(p['tag'])
        rows.append((tag, D, h, act, n, p['dev_dist'][T]))
        auc = roc_auc_score(h, -D) if 0 < h.sum() < len(h) else float('nan')
        print(f'{tag} {int(p["seed"])}: frames {len(T)} hit frames {h.sum()} AUROC {auc:.3f} false-detection rate while parked {(n[~act] > 0).mean():.3f} detection rate while active {(n[act] > 0).mean() if act.any() else float("nan"):.3f}')
    for dev in sorted({r[0].split('_')[0] for r in rows}):
        R = [r for r in rows if r[0].startswith(dev)]; D = np.concatenate([r[1] for r in R]); h = np.concatenate([r[2] for r in R])
        if 0 < h.sum() < len(h):
            ths = np.linspace(0.02, 0.12, 51); acc = [((D <= t) == h).mean() for t in ths]; f1 = [2 * ((D <= t) & (h == 1)).sum() / max(1, (D <= t).sum() + h.sum()) for t in ths]
            k = int(np.argmax(f1)); print(f'[{dev}] AUROC {roc_auc_score(h, -D):.3f}  best threshold {ths[k]:.3f} m: F1 {f1[k]:.3f} recall {((D <= ths[k]) & (h == 1)).sum() / h.sum():.3f} precision {((D <= ths[k]) & (h == 1)).sum() / max(1, (D <= ths[k]).sum()):.3f}')
