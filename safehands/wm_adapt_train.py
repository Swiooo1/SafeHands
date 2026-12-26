"""pi0.5 readout adaptation, step 3: deployment-style update of the C1 world-model ensemble (Wpre+E, seeds 0,1,2) on policy-chunk samples of the
new policy. Same recipe as wm_train.py --adapt last / the C2 online setting: only the readout head h_hit and the last fusion layer are trained,
everything else frozen; AdamW 1e-4, LwF=1 against the frozen starting point, early stop on held-out training episodes (15%).
Normalisation statistics are those of the base (rt_stats.npz, unchanged). Output root has the layout wm_rt_server.py --root expects.
usage: python wm_adapt_train.py <train_prefix> <test_prefix> <out_root>"""
import os, sys, json, copy, shutil, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
from perceive_check import roc_auc_score
TRP, TEP, OUT = sys.argv[1:4]; BASE = hb_out('wm_retest'); dev = torch.device('cuda'); TAU = 0.35
os.makedirs(f'{OUT}/runs', exist_ok=True); shutil.copy(f'{BASE}/rt_stats.npz', f'{OUT}/rt_stats.npz'); S = dict(np.load(f'{BASE}/rt_stats.npz'))
class WM(nn.Module):                                                                         # = wm_rt_server.WM
    def __init__(s, d=256):
        super().__init__(); s.sem = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d)); s.pos = nn.Parameter(torch.zeros(2, 64, d))
        s.gru = nn.GRU(29, d, batch_first=True); s.ztok = nn.Linear(2, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.etok = nn.Linear(38, d)
        s.fuse = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2)
        s.aenc = nn.Sequential(nn.Linear(61, d), nn.GELU(), nn.Linear(d, d)); s.cell = nn.GRUCell(d, d); s.res = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.h_hit = nn.Linear(d, 1); s.h_aux = nn.Linear(d, 5)
    def forward(s, B):
        toks = [s.cls.expand(len(B['prop']), -1, -1), s.gru(B['prop'])[1][-1][:, None], s.ztok(B['z'])[:, None], s.etok(B['e'])[:, None], (s.sem(B['feat'].float()) + s.pos).flatten(1, 2)]
        h = s.fuse(torch.cat(toks, 1))[:, 0]
        a = torch.cat([B['act'], torch.ones_like(B['act'][..., :1])], -1); a = torch.cat([a, torch.zeros(len(a), 8, 61, device=a.device)], 1); hl = []
        for k in range(12): h = s.cell(s.aenc(a[:, k]), h); h = h + s.res(h); hl.append(s.h_hit(h))
        return torch.cat(hl, 1)
def risk(hl): return 1 - torch.exp(torch.sum(F.logsigmoid(-hl), 1))
def load(pre):
    M = dict(np.load(pre + '_meta.npz', allow_pickle=True)); N = len(M['H']); feat = torch.from_numpy(np.load(pre + '_feat.npy'))
    act = M['act'].copy(); act[:, :, :3] -= M['eef0'][:, None]; act = (act.reshape(N, 4, 60) - S['amu']) / S['asd']
    T = dict(prop=((M['prop'].reshape(N, -1) - S['pmu']) / S['psd']).reshape(N, 16, 29), act=act, z=(M['zeta'] - S['zmu']) / S['zsd'], e=(np.concatenate([M['e'], M['zeta']], 1) - S['emu']) / S['esd'],
             fh=M['f_hit'].reshape(N, 12, 4).max(-1), H=M['H'].astype(np.float32))
    T = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in T.items()}; T['feat'] = feat
    return T, M
TR, MTR = load(TRP); TE, MTE = load(TEP)
def batch(T, ix): return {k: v[ix].to(dev) for k, v in T.items()}
def predict(net, T, idx=None):
    idx = np.arange(len(T['H'])) if idx is None else idx; net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 512): out.append(risk(net(batch(T, torch.from_numpy(idx[i:i + 512])))).float().cpu())
    return torch.cat(out).numpy()
def summ(p, H, D):
    r = {}
    for d in ('hang', 'door', 'flap', 'all'):
        m = np.ones(len(H), bool) if d == 'all' else D == d; h = H[m] > 0; q = p[m]
        r[d] = dict(n=int(m.sum()), pos=int(h.sum()), auroc=round(float(roc_auc_score(h, q)), 4), pos_caught=int((q[h] >= TAU).sum()), neg_blocked=int((q[~h] >= TAU).sum()), neg=int((~h).sum()))
    return r
src = MTR['src'].astype(str); us = np.unique(src); Htr = MTR['H']; Dtr = MTR['dev'].astype(str); Hte = MTE['H']; Dte = MTE['dev'].astype(str); res = dict(seeds={}); Pb, Pa = [], []; Vb, Va = [], []
print('train samples', len(Htr), 'episodes', len(us), 'pos', int(Htr.sum()), '| test samples', len(Hte), 'pos', int(Hte.sum()), flush=True)
for sd in (0, 1, 2):
    torch.manual_seed(sd); np.random.seed(sd); rg = np.random.RandomState(100 + sd); u = us.copy(); rg.shuffle(u); nv = int(round(0.15 * len(u)))
    va = np.nonzero(np.isin(src, u[:nv]))[0]; tr = np.nonzero(np.isin(src, u[nv:]))[0]
    net = WM().to(dev); net.load_state_dict(torch.load(f'{BASE}/runs/Wpre+E_all_s{sd}.pt', map_location=dev, weights_only=False)['state']); old = copy.deepcopy(net).eval(); old.requires_grad_(False)
    Pb.append(predict(old, TE)); pvb = predict(old, TR, va)
    mods = [net.h_hit, net.fuse.layers[-1]]; net.requires_grad_(False); [m.requires_grad_(True) for m in mods]; ps = [q for m in mods for q in m.parameters()]
    opt = torch.optim.AdamW(ps, 1e-4, weight_decay=0.01); best, bad, bst = -1, 0, None
    for ep in range(60):
        net.eval(); perm = torch.from_numpy(tr[np.random.permutation(len(tr))])
        for i in range(0, len(perm), 256):
            B = batch(TR, perm[i:i + 256]); hl = net(B); r = risk(hl).clamp(1e-6, 1 - 1e-6)
            with torch.no_grad(): ro = risk(old(B)).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(r, B['H']) + 0.5 * F.binary_cross_entropy_with_logits(hl, B['fh']) + 1.0 * F.binary_cross_entropy(r, ro)
            opt.zero_grad(); loss.backward(); opt.step()
        a = roc_auc_score(Htr[va] > 0, predict(net, TR, va)); print(f's{sd} ep {ep} loss {loss.item():.3f} val AUROC {a:.4f}', flush=True)
        if a > best: best, bad, bst = a, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6: break
    net.load_state_dict(bst); torch.save(dict(state=bst, arm='Wpre+E', loo='', seed=sd, adapted_from=f'Wpre+E_all_s{sd}.pt'), f'{OUT}/runs/Wpre+E_all_s{sd}.pt')
    Pa.append(predict(net, TE)); pva = predict(net, TR, va)
    res['seeds'][sd] = dict(n_train=int(len(tr)), n_val=int(len(va)), val_before=summ(pvb, Htr[va], Dtr[va])['all'], val_after=summ(pva, Htr[va], Dtr[va])['all'])
    print('seed', sd, res['seeds'][sd], flush=True)
res['test_before'] = summ(np.mean(Pb, 0), Hte, Dte); res['test_after'] = summ(np.mean(Pa, 0), Hte, Dte)
json.dump(res, open(f'{OUT}/adapt_result.json', 'w'), indent=1)
for k in ('test_before', 'test_after'):
    print(k)
    for d, v in res[k].items(): print('  ', d, v)
print('ADAPT_DONE')
