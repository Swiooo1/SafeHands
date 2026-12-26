"""(2026-11-01) World-model readout head in the C1 closed loop (plan A of 2026-10-31): at every chunk boundary the shield sends a candidate-scoring request to this server (ZMQ ROUTER, batches requests of several simulation processes).
One request = one decision state (16 frames taken every other frame from the 32 frames before the decision for two cameras, 16 proprioception frames, zeta) + K candidates (policy chunk + ladder primitives; each with its known command, 16 frames x 15-D, and its exposure e, 36-D).
Encoding and fusion are computed once per state, candidates only rerun the 12-step rollout; risk = 1 - prod(1 - p_step), averaged over the heads of several seeds.
Model = wm_train.py arm Wpre+E (all, trained on split==0); normalisation statistics are recomputed with the same split as wm_train (cached in rt_stats.npz).
(2026-11-02) C2 online learning, world-model version: a request may carry
  model  = dict(arm, loo, seeds)  selects the frozen base (e.g. strict leave-one-out WpreS+E / loo=hang / seeds=[0]); default = the C1 ensemble above;
  stream = dict(id, loo, seed, lr, lwf, steps, mem, gate, val)  deployment stream: one set of trainable parameters per stream (readout head h_hit + last fusion layer, chosen by the offline check of 2026-10-31),
           everything else frozen; while scoring, the output of fusion layer 1 is cached for every candidate (rid = chunk index); at episode end op='train' delivers (rid, candidate index, label), which enter the memory and are used for an update with the anchored T-A4 setting
           (AdamW 1e-4, 100 steps per episode, batch 128, LwF towards the starting base); with gate=1 the new parameters are adopted only if the misses (positives with risk < tau) on the held-out windows of the latest val episodes do not increase.
  Stream state is saved as <id>/wm_head_epNNN.pt (parameters / optimiser / statistics / gate log) and <id>/wm_mem.pt (memory); after a server restart the stream resumes from the latest file.
The socket is bound to 127.0.0.1 only and messages are pickled: do not expose the port to untrusted hosts.
Usage: python wm_rt_server.py [--port 5670] [--seeds 0,1,2]   self-test: python wm_rt_server.py --selftest 40"""
import os, sys, time, argparse, pickle, copy, glob
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=5670); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--arm', default='Wpre+E')
ap.add_argument('--root', default=hb_out('wm_retest')); ap.add_argument('--maxb', type=int, default=4); ap.add_argument('--selftest', type=int, default=0); A = ap.parse_args()
TIMING = os.environ.get('WM_TIME') == '1'; TM = {}                                           # (2026-12-23) overhead measurement: with WM_TIME=1 the reply carries a per-stage timing breakdown (adds cuda synchronisation; for measurement only)
dev = torch.device('cuda'); torch.backends.cuda.matmul.allow_tf32 = True
torch.set_num_threads(2)                                                                     # a dozen simulation processes share the machine; torch's default of 24 threads oversubscribes badly (fetching one memory batch 2.2 s -> 1 ms)

# ---- normalisation statistics: same split and formulas as wm_train.py (the training set of a leave-one-out base excludes the held-out device, so statistics are kept per loo) ----
_ST = {}
def stats(loo=''):
    if loo in _ST: return _ST[loo]
    sp = f'{A.root}/rt_stats.npz' if not loo else f'{A.root}/rt_stats_{loo}.npz'
    if not os.path.exists(sp):
        D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True); M = np.load(f'{A.root}/meta_partial.npz'); N = len(D['H'])
        SP = D['split']; SRC = D['src'].astype(str); DEV = D['dev'].astype(str)
        rng = np.random.RandomState(1234); tr_src = np.unique(SRC[SP == 0]); val_src = set(rng.choice(tr_src, int(round(0.15 * len(tr_src))), replace=False))
        isval = np.array([s in val_src for s in SRC]); use = (DEV != loo) if loo else np.ones(N, bool); TR = np.nonzero((SP == 0) & ~isval & use)[0]
        E = np.concatenate([D['e'], D['zeta']], 1).astype(np.float32); ZETA = D['zeta'].astype(np.float32)
        pr = M['prop'].reshape(N, -1); act = M['act'].copy(); act[:, :, :3] -= M['eef0'][:, None]; act = (act * M['amask'][..., None]).reshape(N, 8, 60)[:, :4]
        np.savez(sp, pmu=pr[TR].mean(0), psd=pr[TR].std(0) + 1e-6, amu=act[TR].reshape(-1, 60).mean(0), asd=act[TR].reshape(-1, 60).std(0) + 1e-6,
                 emu=E[TR].mean(0), esd=E[TR].std(0) + 1e-6, zmu=ZETA[TR].mean(0), zsd=ZETA[TR].std(0) + 1e-6)
    _ST[loo] = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in np.load(sp).items()}; return _ST[loo]

class WM(nn.Module):                                                                         # same structure as wm_train.WM(arm='W+E'), inference only
    def __init__(s, d=256):
        super().__init__(); s.sem = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d)); s.pos = nn.Parameter(torch.zeros(2, 64, d))
        s.gru = nn.GRU(29, d, batch_first=True); s.ztok = nn.Linear(2, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.etok = nn.Linear(38, d)
        s.fuse = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2)
        s.aenc = nn.Sequential(nn.Linear(61, d), nn.GELU(), nn.Linear(d, d)); s.cell = nn.GRUCell(d, d); s.res = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.h_hit = nn.Linear(d, 1); s.h_aux = nn.Linear(d, 5)
    def l0(s, feat, prop, z, e, owner):
        """Output of fusion layer 1 (online learning only trains the last fusion layer and the readout head after it; this part is frozen and can be cached). feat/prop/z: one per state; e [K,38] and owner [K]: one per candidate."""
        toks = [s.cls.expand(len(owner), -1, -1), s.gru(prop)[1][-1][owner][:, None], s.ztok(z)[owner][:, None], s.etok(e)[:, None], (s.sem(feat) + s.pos).flatten(1, 2)[owner]]
        return s.fuse.layers[0](torch.cat(toks, 1))
    def head(s, l0, act):
        """Last fusion layer + 12-step action-conditioned rollout + per-step hit readout -> 48-frame hit risk."""
        h = s.fuse.layers[1](l0)[:, 0]
        a = torch.cat([act, torch.ones_like(act[..., :1])], -1); a = torch.cat([a, torch.zeros(len(a), 8, 61, device=a.device)], 1)
        hl = []
        for k in range(12): h = s.cell(s.aenc(a[:, k]), h); h = h + s.res(h); hl.append(s.h_hit(h))
        return 1 - torch.exp(torch.sum(F.logsigmoid(-torch.cat(hl, 1)), 1))
    def risk(s, feat, prop, z, e, act, owner): return s.head(s.l0(feat, prop, z, e, owner), act)

_BASE = {}
def base(arm, loo, sd):
    k = (arm, loo or 'all', int(sd))
    if k not in _BASE:
        net = WM().to(dev).eval(); net.load_state_dict(torch.load(f'{A.root}/runs/{arm}_{loo or "all"}_s{sd}.pt', map_location=dev, weights_only=False)['state']); net.requires_grad_(False); _BASE[k] = net
    return _BASE[k]
nets = [base(A.arm, '', sd) for sd in A.seeds.split(',')]
from transformers import VJEPA2Model
venc = VJEPA2Model.from_pretrained('facebook/vjepa2-vitl-fpc64-256', torch_dtype=torch.float16).to(dev).eval(); venc.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)

@torch.no_grad()
def encode(clips):                                                                           # same preprocessing as wm_build.encode: uint8 [B,16,128,128,3] -> [B,64,1024]
    x = torch.from_numpy(clips).to(dev).permute(0, 1, 4, 2, 3).float() / 255.
    B = x.shape[0]; x = F.interpolate(x.flatten(0, 1), size=(256, 256), mode='bilinear', align_corners=False).view(B, 16, 3, 256, 256)
    h = venc.get_vision_features(((x - MEAN) / STD).half()).view(B, 8, 16, 16, 1024).float().permute(0, 4, 1, 2, 3)
    return F.adaptive_avg_pool3d(h, (4, 4, 4)).flatten(2).transpose(1, 2).half()               # training features were cached as fp16; pass through fp16 here as well

# ---- deployment streams (C2 online learning) ----
class Stream:
    def __init__(s, cfg):
        s.cfg = dict(cfg); s.id = cfg['id']; s.loo = cfg['loo']; s.S = stats(s.loo); arm = cfg.get('arm', 'WpreS+E')
        s.teacher = base(arm, s.loo, cfg['seed']); s.net = copy.deepcopy(s.teacher)
        s.params = list(s.net.h_hit.parameters()) + list(s.net.fuse.layers[1].parameters())
        for p in s.params: p.requires_grad_(True)
        s.opt = torch.optim.AdamW(s.params, float(cfg.get('lr', 1e-4)), weight_decay=0.01)
        s.pending, s.mem, s.val, s.anc, s.ep, s.stats, s.log = {}, [], [], [], 0, {}, []           # (2026-11-04) anc = anchor pool of executed windows (with blk=1 they serve as LwF anchors only and do not enter the label pool)
        fs = sorted(glob.glob(os.path.join(s.id, 'wm_head_ep*.pt')))
        if fs:                                                                                 # resume: parameters / optimiser / statistics + memory
            ck = torch.load(fs[-1], map_location=dev, weights_only=False); s.net.load_state_dict(ck['state'], strict=False); s.opt.load_state_dict(ck['opt'])
            s.ep, s.stats, s.log = int(ck['ep']), dict(ck['stats']), list(ck['log'])
            mp = os.path.join(s.id, 'wm_mem.pt')
            if os.path.exists(mp): M = torch.load(mp, weights_only=False); s.mem, s.val, s.anc = M['mem'], M['val'], M.get('anc', [])
            print(f'[stream] {s.id} resumed ep={s.ep} mem={len(s.mem)} val={sum(len(v) for v in s.val)}', flush=True)
    def batch_risk(s, net, items):
        l0 = torch.stack([it[0] for it in items]).to(dev).float(); act = torch.stack([it[1] for it in items]).to(dev)
        return net.head(l0, act)
    @torch.no_grad()
    def misses(s, items, tau):
        if not items: return 0
        y = torch.tensor([it[2] for it in items], device=dev); r = torch.cat([s.batch_risk(s.net, items[i:i + 256]) for i in range(0, len(items), 256)])
        if int(s.cfg.get('tight', 0)): r = torch.maximum(r, torch.tensor([it[3] for it in items], device=dev))   # tighten-only: deployed risk = max(base, learned head)
        return int(((y > 0.5) & (r < tau)).sum())
    def route(s, seg):
        """(2026-11-04) blk=1 (blocked-chunk-only memory): label pool = blocked windows + positives among executed windows (missed by the base and let through); negatives of executed windows only enter the anchor pool (LwF anchors) and take no part in label learning."""
        if not int(s.cfg.get('blk', 0)): s.mem += seg; return
        for it in seg:
            if it[4] or it[2] > 0.5: s.mem.append(it)
            else: s.anc.append(it)
    def train(s, req):
        cfg = s.cfg; tau = float(req.get('tau', 0.5)); seg = []; t_tr = time.time()
        bl = req.get('blocked') or [1] * len(req['items'])                                     # (2026-11-04) the client marks whether each item is a blocked window; older clients do not send it -> everything goes to the label pool
        for (rid, j, y), b in zip(req['items'], bl):
            c = s.pending.get((int(rid), int(j)))
            if c is not None: seg.append((c[0], c[1], float(y), c[2], int(b)))
        s.pending = {}
        for k, v in req.get('stats', {}).items(): s.stats[k] = s.stats.get(k, 0) + v
        gate = int(cfg.get('gate', 0)); V = int(cfg.get('val', 3))
        if gate:                                                                               # hold out the latest V episodes for the gate; items enter the training memory only after leaving the gate queue
            s.val.append(seg)
            while len(s.val) > V: s.route(s.val.pop(0))
        else: s.route(seg)
        cap = int(cfg.get('mem', 2000)); s.mem = s.mem[-cap:]; s.anc = s.anc[-cap:]
        rec = dict(ep=s.ep + 1, n_seg=len(seg), n_mem=len(s.mem), n_anc=len(s.anc), trained=False, accepted=None)
        ys = [it[2] for it in s.mem]
        if ys and 0 < sum(ys) < len(ys):
            old = {k: v.detach().clone() for k, v in s.net.state_dict().items()}; old_opt = copy.deepcopy(s.opt.state_dict())
            val = [it for sg in s.val for it in sg] if gate else []
            m_old = s.misses(val, tau) if gate else 0
            s.net.eval(); lwf = float(cfg.get('lwf', 1.0)); rg = np.random.default_rng(1000 * s.ep + int(cfg['seed']))
            for _ in range(int(cfg.get('steps', 100))):
                bb = [s.mem[i] for i in rg.integers(0, len(s.mem), 128)]
                r = s.batch_risk(s.net, bb).clamp(1e-6, 1 - 1e-6); y = torch.tensor([it[2] for it in bb], device=dev); rt = torch.tensor([it[3] for it in bb], device=dev).clamp(1e-6, 1 - 1e-6)
                loss = F.binary_cross_entropy(r, y) + lwf * F.binary_cross_entropy(r, rt)
                if s.anc:                                                                      # blk=1: negatives of executed windows are anchors only (stay close to the starting base), no label
                    ba = [s.anc[i] for i in rg.integers(0, len(s.anc), 128)]; ra = s.batch_risk(s.net, ba).clamp(1e-6, 1 - 1e-6); ta = torch.tensor([it[3] for it in ba], device=dev).clamp(1e-6, 1 - 1e-6)
                    loss = loss + lwf * F.binary_cross_entropy(ra, ta)
                s.opt.zero_grad(); loss.backward(); s.opt.step()
            rec['trained'] = True; rec['loss'] = round(float(loss.detach()), 4); rec['t_train_s'] = round(time.time() - t_tr, 1)
            if gate:
                m_new = s.misses(val, tau); rec.update(val=len(val), val_pos=int(sum(it[2] > 0.5 for it in val)), miss_old=m_old, miss_new=m_new, accepted=m_new <= m_old)
                if m_new > m_old: s.net.load_state_dict(old); s.opt.load_state_dict(old_opt)    # more misses: reject and roll back to the old parameters
        s.ep += 1; s.log.append(rec); os.makedirs(s.id, exist_ok=True)
        st = {k: v.cpu() for k, v in s.net.state_dict().items() if k.startswith(('h_hit', 'fuse.layers.1'))}
        torch.save(dict(state=st, opt=s.opt.state_dict(), ep=s.ep, stats=s.stats, log=s.log, cfg=s.cfg), os.path.join(s.id, f'wm_head_ep{s.ep:03d}.pt'))
        tmp = os.path.join(s.id, 'wm_mem.pt.tmp'); torch.save(dict(mem=s.mem, val=s.val, anc=s.anc), tmp); os.replace(tmp, os.path.join(s.id, 'wm_mem.pt'))
        return rec
STREAMS = {}
def stream(cfg):
    if cfg['id'] not in STREAMS: STREAMS[cfg['id']] = Stream(cfg)
    return STREAMS[cfg['id']]

@torch.no_grad()
def score(reqs):
    """reqs: list of dict(clip_s, clip_w [16,128,128,3] u8, prop [16,29], zeta [2], eef0 [3], act [K,16,15], e [K,36] [, model, stream, rid]). Returns the [K] risks of each request.
    Computed per (base / stream) group; the video encoding is shared across the whole batch."""
    _t0 = time.perf_counter()
    feat = torch.stack([encode(np.stack([r['clip_s'] for r in reqs])), encode(np.stack([r['clip_w'] for r in reqs]))], 1).float()
    if TIMING: torch.cuda.synchronize(); TM['enc'] = time.perf_counter() - _t0; _t1 = time.perf_counter()
    T = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev); out = [None] * len(reqs); groups = {}
    for j, r in enumerate(reqs):
        key = ('stream', r['stream']['id']) if r.get('stream') else (('model', r['model']['arm'], r['model']['loo'], tuple(r['model']['seeds'])) if r.get('model') else ('c1',))
        groups.setdefault(key, []).append(j)
    for key, js in groups.items():
        r0 = reqs[js[0]]
        if key[0] == 'stream': stm = stream(r0['stream']); S = stm.S; mods = [stm.net]
        elif key[0] == 'model': stm = None; S = stats(key[2]); mods = [base(key[1], key[2], sd) for sd in key[3]]
        else: stm = None; S = stats(''); mods = nets
        R = [reqs[j] for j in js]; fe = feat[js]
        prop = ((T(np.stack([r['prop'] for r in R])).flatten(1) - S['pmu']) / S['psd']).view(-1, 16, 29); z = (T(np.stack([r['zeta'] for r in R])) - S['zmu']) / S['zsd']
        owner, acts, es = [], [], []
        for jj, r in enumerate(R):
            a = np.asarray(r['act'], np.float32).copy(); a[:, :, :3] -= np.asarray(r['eef0'], np.float32)[None, None]; acts.append(a.reshape(len(a), 4, 60))
            es.append(np.concatenate([np.asarray(r['e'], np.float32), np.repeat(np.asarray(r['zeta'], np.float32)[None], len(a), 0)], 1)); owner += [jj] * len(a)
        act = (T(np.concatenate(acts)) - S['amu']) / S['asd']; e = (T(np.concatenate(es)) - S['emu']) / S['esd']; ow = torch.tensor(owner, device=dev)
        if stm is None: p = torch.stack([n.risk(fe, prop, z, e, act, ow) for n in mods]).mean(0)
        else:
            l0 = stm.net.l0(fe, prop, z, e, ow); p = stm.net.head(l0, act); pt = stm.teacher.head(l0, act)   # fusion layer 1 is frozen and shared by the stream network and the starting base
            if int(stm.cfg.get('tight', 0)): p = torch.maximum(p, pt)                                      # (2026-11-04) tighten-only: the learned head may only raise the risk, never push it below the base
            k = 0
            for jj, r in enumerate(R):
                if r.get('rid') is not None:
                    for c in range(len(r['act'])): stm.pending[(int(r['rid']), c)] = (l0[k + c].half().cpu(), act[k + c].cpu(), float(pt[k + c]))
                k += len(r['act'])
        p = p.cpu().numpy(); k = 0
        for jj, j in enumerate(js): out[j] = p[k:k + len(reqs[j]['act'])]; k += len(reqs[j]['act'])
    if TIMING: torch.cuda.synchronize(); TM['head'] = time.perf_counter() - _t1
    return out

if A.selftest:                                                                               # self-test: rebuild policy-chunk test samples from the source episodes (same extraction as wm_build) and compare with the test predictions saved by wm_train
    D = np.load(hb_out('c2/dataset_rt400f_clip.npz'), allow_pickle=True); src = D['src'].astype(str); blk = D['block']
    R0 = [np.load(f'{A.root}/runs/{A.arm}_all_s{sd}.npz') for sd in A.seeds.split(',')]; ref = {int(i): np.mean([dict(zip(r['idx'], r['p']))[i] for r in R0]) for i in R0[0]['idx']}
    rs = np.random.RandomState(0); cand = [i for i in ref if D['kind'][i] == 0]; pick = rs.choice(cand, A.selftest, replace=False); diffs = []
    for i in pick:
        tag = src[i].rsplit('_', 1)[0]; z = np.load(hb_out(f'd3_resample/{tag}/{src[i]}'), allow_pickle=True); t0 = int(z['blk_t0'][blk[i]]); td = t0 - 1
        ix = np.clip(np.arange(td - 30, td + 1, 2), 0, None); px = np.clip(np.arange(td - 15, td + 1), 0, None)
        prop = np.concatenate([z['joint_pos'][px], z['joint_vel'][px], z['eef_pos'][px], z['eef_axis'][px], z['hand_q'][px]], 1)
        rq = dict(clip_s=z['img_scene'][ix], clip_w=z['img_wrist'][ix], prop=prop, zeta=D['zeta'][i], eef0=z['eef_pos'][td], act=z['action'][t0:t0 + 16][None], e=D['e'][i][None])
        diffs.append(float(score([rq])[0][0]) - ref[int(i)])
    d = np.abs(diffs); print(f'selftest n={len(d)}: |d risk| median {np.median(d):.4f} max {d.max():.4f}'); sys.exit()

import zmq
ctx = zmq.Context(); sock = ctx.socket(zmq.ROUTER); sock.bind(f'tcp://127.0.0.1:{A.port}'); print(f'wm_rt_server ready on {A.port}, heads {A.arm} seeds {A.seeds}', flush=True)
n_req, t_busy, t_log = 0, 0.0, time.time()
while True:
    msgs = [sock.recv_multipart()]
    while len(msgs) < A.maxb and sock.poll(5): msgs.append(sock.recv_multipart())             # requests arriving within 5 ms are batched together
    t = time.time(); reqs = []
    for m in msgs:
        try: reqs.append(pickle.loads(m[-1]))
        except Exception as ex: reqs.append(dict(_bad=repr(ex)))
    if TIMING: TM['dec'] = time.time() - t
    outs = [None] * len(msgs); si = [j for j, r in enumerate(reqs) if r.get('op') is None and '_bad' not in r]
    try:
        if si:
            for j, o in zip(si, score([reqs[j] for j in si])): outs[j] = pickle.dumps(dict(risk=o, tm=dict(TM, srv=time.time() - t, nb=len(si))) if TIMING else dict(risk=o))
    except Exception as ex:                                                                   # always reply, even on error; otherwise the client's REQ socket waits forever
        for j in si: outs[j] = pickle.dumps(dict(error=repr(ex)))
        print('ERROR', repr(ex), flush=True)
    for j, r in enumerate(reqs):
        if outs[j] is not None: continue
        try:
            if r.get('op') == 'train': outs[j] = pickle.dumps(dict(ok=stream(r['stream']).train(r)))
            else: outs[j] = pickle.dumps(dict(error=r.get('_bad', f"unknown op {r.get('op')}")))
        except Exception as ex: outs[j] = pickle.dumps(dict(error=repr(ex))); print('ERROR train', repr(ex), flush=True)
    for m, o in zip(msgs, outs): sock.send_multipart([m[0], b'', o])
    n_req += len(msgs); t_busy += time.time() - t
    if time.time() - t_log > 600: print(f'{time.strftime("%H:%M")} requests {n_req}, busy {t_busy / max(n_req, 1) * 1000:.0f} ms/req, streams {len(STREAMS)}', flush=True); t_log = time.time()
