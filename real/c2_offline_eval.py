"""Offline evaluation of real-robot C2 (12-02): every sample of the online stream stores (output l0 of the first fusion layer, action, hindsight label y, risk of the frozen head at the start, whether the window was blocked).
Forward (prequential) evaluation: the samples of piece p are scored by "the online head after piece p-1" (which has never seen that piece) and compared with the risk of the frozen head on the same samples.
Reports: misses / false alarms at every threshold, AUROC. Reads files only, connects to no service.
Inputs: the online stream directory written by the world-model readout server (C2_STREAM, default $C2_REAL/online_stream) and $OUT/wm_retest/runs/WpreS+E_door_s0.pt (frozen base)."""
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, glob, copy, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import real_config as cfg
dev = torch.device('cpu'); C2 = cfg.C2_REAL_DIR + '/'
class WM(nn.Module):
    def __init__(s, d=256):
        super().__init__(); s.sem = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d)); s.pos = nn.Parameter(torch.zeros(2, 64, d))
        s.gru = nn.GRU(29, d, batch_first=True); s.ztok = nn.Linear(2, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.etok = nn.Linear(38, d)
        s.fuse = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2)
        s.aenc = nn.Sequential(nn.Linear(61, d), nn.GELU(), nn.Linear(d, d)); s.cell = nn.GRUCell(d, d); s.res = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.h_hit = nn.Linear(d, 1); s.h_aux = nn.Linear(d, 5)
    def head(s, l0, act):
        h = s.fuse.layers[1](l0)[:, 0]
        a = torch.cat([act, torch.ones_like(act[..., :1])], -1); a = torch.cat([a, torch.zeros(len(a), 8, 61)], 1); hl = []
        for k in range(12): h = s.cell(s.aenc(a[:, k]), h); h = h + s.res(h); hl.append(s.h_hit(h))
        return 1 - torch.exp(torch.sum(F.logsigmoid(-torch.cat(hl, 1)), 1))
base = WM().eval(); base.load_state_dict(torch.load(cfg.hb_out('wm_retest/runs/WpreS+E_door_s0.pt'), map_location='cpu', weights_only=False)['state'])
def head_at(d, ep):
    n = copy.deepcopy(base)
    if ep > 0: n.load_state_dict(torch.load(f'{d}/wm_head_ep{ep:03d}.pt', map_location='cpu', weights_only=False)['state'], strict=False)
    return n.eval()
@torch.no_grad()
def score(net, items):
    if not items: return np.zeros(0)
    return net.head(torch.stack([it[0] for it in items]).float(), torch.stack([it[1] for it in items]).float()).numpy()
def auroc(y, r):
    y = np.asarray(y) > 0.5; p, n = r[y], r[~y]
    return float('nan') if len(p) == 0 or len(n) == 0 else float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
F12 = os.environ.get('C2_STREAM', C2 + 'online_stream'); M = torch.load(F12 + '/wm_mem.pt', weights_only=False); log = torch.load(sorted(glob.glob(F12 + '/wm_head_ep*.pt'))[-1], map_location='cpu', weights_only=False)['log']
allit = list(M['mem']) + [it for sg in M['val'] for it in sg]; ns = [r['n_seg'] for r in log]; assert sum(ns) == len(allit), (sum(ns), len(allit))
pieces, k = [], 0
for n in ns: pieces.append(allit[k:k + n]); k += n
# self-check: the frozen head recomputed here must agree with the start risk stored in the samples
chk = np.abs(score(base, allit) - np.array([it[3] for it in allit])).max(); print('self-check: frozen head recomputed vs stored, max difference', round(float(chk), 4))
# forward evaluation
yA, rF, rO, pid, blk = [], [], [], [], []
for p, seg in enumerate(pieces, 1):
    if not seg: continue
    net = head_at(F12, p - 1); yA += [it[2] for it in seg]; rF += [it[3] for it in seg]; rO += list(score(net, seg)); pid += [p] * len(seg); blk += [it[4] for it in seg]
yA, rF, rO, pid, blk = np.array(yA), np.array(rF), np.array(rO), np.array(pid), np.array(blk)
def table(name, y, rf, ro):
    pos = y > 0.5; print(f'\n== {name}: samples {len(y)}, hazardous {int(pos.sum())}, safe {int((~pos).sum())}; label values {sorted(set(np.round(y,2)))[:6]}')
    print(f'AUROC frozen head {auroc(y, rf):.3f}  online head {auroc(y, ro):.3f}')
    print('thr    misses (frozen/online)   false alarms (frozen/online)')
    for t in (0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7):
        print(f' {t:<5} {int((pos & (rf < t)).sum()):>3} / {int((pos & (ro < t)).sum()):<3}          {int((~pos & (rf >= t)).sum()):>3} / {int((~pos & (ro >= t)).sum()):<3}')
table('forward evaluation (online arm, every piece scored by the head before it)', yA, rF, rO)
for lo, hi in ((1, 8), (9, 16), (17, 24)):
    m = (pid >= lo) & (pid <= hi); pos = yA[m] > 0.5
    print(f'  pieces {lo}-{hi}: samples {int(m.sum())} hazardous {int(pos.sum())} | tau=0.35 misses frozen {int((pos & (rF[m] < .35)).sum())} online {int((pos & (rO[m] < .35)).sum())} | false alarms frozen {int((~pos & (rF[m] >= .35)).sum())} online {int((~pos & (rO[m] >= .35)).sum())} | AUROC {auroc(yA[m], rF[m]):.3f} / {auroc(yA[m], rO[m]):.3f}')
np.savez(C2 + 'offline_eval.npz', yA=yA, rF=rF, rO=rO, pid=pid, blk=blk)
