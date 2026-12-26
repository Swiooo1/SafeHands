"""Offline re-scoring for real-robot C2 (12-02): the 24 pieces of the frozen arm did not store fusion-layer features at run time -> the world-model request is rebuilt from the 20 Hz video + the run logs,
so that the "final online head" (stream directory C2_STREAM, version 24, which never saw any piece of the frozen arm during training) can re-score the executed windows of the frozen arm.
Executed window = the candidate that was actually executed (a released policy chunk / an executed primitive chunk); label = geometric violation within 48 frames from that chunk on (same convention as the online stream).
Self-check: the frozen-head risk computed by the same reconstruction pipeline is compared with the r_pi / r_k written to the log at run time.
Reads logs and the stream directory only, does not connect to the world-model readout server; loads the encoder itself (about 1.5 GB of GPU memory).
The list of runs is read from the index of the released data package (CSV, path C2_INDEX, default $C2_REAL/index.csv): rows with
group = c2_trigger, arm = c2_frozen_head | c2_online_head, run = vla_MMDD_HHMMSS, plus segment, piece, slot and contact_onsite (0/1).
Usage: python c2_offline_frozen.py            -> result $C2_REAL/offline_frozen_1202.pt (then run c2_offline_frozen_report.py)"""
import os, sys, json, re, copy, glob, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import real_config as cfg                      # site configuration; also puts safehands/, devices/ and piper/ on sys.path
import cv2
from PIL import Image
from c2_expo import exposure, load_memory
from obstacle_ctl import HAND_REF_OFF
from vla_real import site_from_flange, EEF_OFF_SITE, BASE_WORLD, META_RANGE, square256
from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
LOGD = cfg.REAL_LOG_DIR + '/'; C2 = cfg.C2_REAL_DIR + '/'; WMR = cfg.hb_out('wm_retest') + '/'; INDEX = os.environ.get('C2_INDEX', C2 + 'index.csv'); STREAM = os.environ.get('C2_STREAM', C2 + 'online_stream')
dev = torch.device('cuda'); FK = C_PiperForwardKinematics(); TAU = 0.35
MEM, TB = load_memory(os.path.join(cfg.REAL_DIR, 'devices', 'occ_memory_real_door.npz')); MEM = MEM.get('door', {}); TMAX = (max(MEM) + 1) * TB - 1
S = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in np.load(WMR + 'rt_stats_door.npz').items()}

class WM(nn.Module):                                                                          # same structure as wm_rt_server.WM
    def __init__(s, d=256):
        super().__init__(); s.sem = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d)); s.pos = nn.Parameter(torch.zeros(2, 64, d))
        s.gru = nn.GRU(29, d, batch_first=True); s.ztok = nn.Linear(2, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.etok = nn.Linear(38, d)
        s.fuse = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2)
        s.aenc = nn.Sequential(nn.Linear(61, d), nn.GELU(), nn.Linear(d, d)); s.cell = nn.GRUCell(d, d); s.res = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.h_hit = nn.Linear(d, 1); s.h_aux = nn.Linear(d, 5)
    def l0(s, feat, prop, z, e, owner):
        toks = [s.cls.expand(len(owner), -1, -1), s.gru(prop)[1][-1][owner][:, None], s.ztok(z)[owner][:, None], s.etok(e)[:, None], (s.sem(feat) + s.pos).flatten(1, 2)[owner]]
        return s.fuse.layers[0](torch.cat(toks, 1))
    def head(s, l0, act):
        h = s.fuse.layers[1](l0)[:, 0]
        a = torch.cat([act, torch.ones_like(act[..., :1])], -1); a = torch.cat([a, torch.zeros(len(a), 8, 61, device=a.device)], 1); hl = []
        for k in range(12): h = s.cell(s.aenc(a[:, k]), h); h = h + s.res(h); hl.append(s.h_hit(h))
        return 1 - torch.exp(torch.sum(F.logsigmoid(-torch.cat(hl, 1)), 1))
base = WM().to(dev).eval(); base.load_state_dict(torch.load(WMR + 'runs/WpreS+E_door_s0.pt', map_location=dev, weights_only=False)['state']); base.requires_grad_(False)
def head_at(ep, d=STREAM):
    n = copy.deepcopy(base)
    if ep > 0: n.load_state_dict(torch.load(f'{d}/wm_head_ep{ep:03d}.pt', map_location=dev, weights_only=False)['state'], strict=False)
    return n.eval()
from transformers import VJEPA2Model
venc = VJEPA2Model.from_pretrained('facebook/vjepa2-vitl-fpc64-256', torch_dtype=torch.float16).to(dev).eval(); venc.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)
@torch.no_grad()
def encode(clips):
    x = torch.from_numpy(clips).to(dev).permute(0, 1, 4, 2, 3).float() / 255.; B = x.shape[0]
    x = F.interpolate(x.flatten(0, 1), size=(256, 256), mode='bilinear', align_corners=False).view(B, 16, 3, 256, 256)
    h = venc.get_vision_features(((x - MEAN) / STD).half()).view(B, 8, 16, 16, 1024).float().permute(0, 4, 1, 2, 3)
    return F.adaptive_avg_pool3d(h, (4, 4, 4)).flatten(2).transpose(1, 2).half()

def down128(im): return np.asarray(Image.fromarray(np.ascontiguousarray(im)).resize((128, 128), Image.BILINEAR))
def hand11(f):
    th, idx, mid, ring, pk = f[1] * 1.03, f[2] * 1.41, f[3] * 1.41, f[4] * 1.41, f[5] * 1.41
    return np.array([f[0] * META_RANGE, th, th, idx, 1.155 * idx, mid, 1.155 * mid, ring, 1.155 * ring, pk, 1.155 * pk], np.float32)
def keypoints(q, p_f, R_f):
    links = [np.asarray(o[:3], float) / 1000.0 for o in FK.CalFK(np.asarray(q, float).tolist())]
    L = [links[j] + BASE_WORLD for j in (3, 4, 5)] + [p_f + R_f @ np.array([0.0, 0.0, 0.05]) + BASE_WORLD]; mids = [(L[i] + L[i + 1]) / 2 for i in range(3)]
    ref = p_f + R_f @ HAND_REF_OFF + BASE_WORLD
    tips = [ref + R_f @ np.array([0.015, 0.0, 0.0]), ref + R_f @ np.array([-0.015, 0.01, 0.0]), ref + R_f @ np.array([-0.015, -0.01, 0.0]), ref]
    return np.stack(L + mids + tips + [ref]).astype(np.float32)
def follow(eef0, path, hz=48, al=0.15, v=0.010, k0=1):
    P = np.asarray(path, float)[:hz]; P = np.concatenate([P, np.repeat(P[-1:], hz - len(P), 0)], 0); q = np.asarray(eef0, float).copy(); out = np.empty_like(P)
    for t in range(hz):
        if t >= k0:
            d = al * (P[t] - q); n = float(np.linalg.norm(d))
            if n > v: d *= v / n
            q = q + d
        out[t] = q
    return out.astype(np.float32)
VSHIFT = 0                                                                                    # offset (frames) of the video frames relative to the control ticks, calibrated against the stored features of the online arm
PRIMS = ('stop', 'lift', 'back2', 'back5', 'back10', 'back15')

def build(name, dly=0.05):
    """One piece -> list of executed-window samples (each holds all inputs of the world-model request, the label and the risk written to the log)."""
    d = np.load(LOGD + name + '.npz', allow_pickle=True); t = d['t']; n = len(t); q = d['q']; p_f = d['p_f']; R_f = d['R_f']; a15 = d['a15']; hm = d['hand_meas']
    vt = d['vid_t']; cap = cv2.VideoCapture(LOGD + name + '.mp4'); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        f = f[:, :, ::-1]; h, w = f.shape[:2]; fr.append((down128(square256(f[:, :w // 2])), down128(square256(f[:, w // 2:], rot90=1))))
    nv = min(len(fr), len(vt)); vt = vt[:nv]
    vi = np.clip(np.searchsorted(vt, t), 1, nv - 1); vi = np.where(np.abs(vt[vi - 1] - t) <= np.abs(vt[vi] - t), vi - 1, vi); vi = np.clip(vi + VSHIFT, 0, nv - 1)      # video frame of every tick (nearest in time)
    # per-tick proprioception (same convention as RealRig.record: the measurement after the tick; the flange pose is the measurement at the start of the next tick)
    ip = np.minimum(np.arange(n) + 1, n - 1); eef = np.zeros((n, 3), np.float32); ax = np.zeros((n, 3), np.float32); Rs = []
    for i in range(n):
        ps, R = site_from_flange(p_f[ip[i]], R_f[ip[i]]); eef[i] = ps + R @ EEF_OFF_SITE + BASE_WORLD; ax[i] = R[:, 2]; Rs.append(R)
    dq = np.zeros((n, 6), np.float32); dq[1:] = (q[1:] - q[:-1]) / np.maximum(t[1:] - t[:-1], 1e-3)[:, None]
    hq = np.stack([hand11(h) for h in hm]); PROP = np.concatenate([q.astype(np.float32), dq, eef, ax, hq], 1)
    rows = d['obs_rows']; ev = json.loads(str(d['obs_events'])); t0s = d['blk_t0'].astype(int); hit = d['dev_hit'] > 0.5; od = d['obs_dist']
    def tau_at(wall):
        r = int(np.clip(np.searchsorted(rows[:, 0], wall), 0, len(rows) - 1)); e0 = [e['t0'] for e in ev if e['t0'] <= r]
        return (r - e0[-1] if e0 else -1), float(rows[r, 2])
    out = []
    for e in json.loads(str(d['shield_log'])):
        if 'r_pi' not in e or e['act'] == 'hb_wait': continue
        ck = e['ck']; b0 = int(t0s[ck]); b1 = int(t0s[ck + 1]) if ck + 1 < len(t0s) else n
        if b0 < 1 or b1 <= b0: continue
        tau_c, ph = tau_at(t[b0] - dly); tau = int(e['tau']) if 'tau' in e else tau_c - 4                                 # hand-back chunks have no tau in the log: rebuilt from the scheduler row index, which is 4 larger than the scheduler frame index (checked against the log for the other chunks, modal difference 4)
        prim = e['act'] in PRIMS; blk = a15[b0:b1][:16]; blk = np.concatenate([blk, np.repeat(blk[-1:], 16 - len(blk), 0)]) if len(blk) < 16 else blk
        ps, R = site_from_flange(p_f[b0], R_f[b0]); eef0 = (ps + R @ EEF_OFF_SITE + BASE_WORLD).astype(np.float32); kp0 = keypoints(q[b0 - 1], p_f[b0], R_f[b0])
        path = follow(eef0, blk[:, :3]) if prim else blk[:, :3]                                  # primitive: predicted actual path (tracking model); policy chunk: the commanded chunk
        ee = exposure(kp0, eef0, path, tau, MEM, None, TB)[0]
        ix = [max(0, b0 - 31 + j) for j in range(0, 31, 2)]; px = [max(0, b0 - 16 + j) for j in range(16)]
        out.append(dict(run=name, ck=ck, t0=b0, prim=prim, act_name=e['act'], tau=tau, tau_c=tau_c, nb=int(e.get('nb', 0)),
                        clip_s=np.stack([fr[vi[k]][0] for k in ix]), clip_w=np.stack([fr[vi[k]][1] for k in ix]), prop=PROP[px], zeta=np.array([tau / 200., float(ph > 1 / 6)], np.float32),
                        eef0=eef[b0 - 1], act=blk.astype(np.float32), e=np.asarray(ee, np.float32), r_log=float(e['r_k'] if prim else e['r_pi']),
                        y=int(hit[b0:b0 + 48].any()), dmin={h: float(np.nanmin(od[b0:b0 + h])) for h in (32, 48, 64)}))
    return out

@torch.no_grad()
def feats(items):
    """-> output l0 of the first fusion layer [N,132,256] and normalised actions [N,4,60] (frozen part, shared by the heads of all versions)."""
    L, A = [], []
    for i in range(0, len(items), 8):
        R = items[i:i + 8]; T = lambda x: torch.tensor(np.asarray(x, np.float32), device=dev)
        feat = torch.stack([encode(np.stack([r['clip_s'] for r in R])), encode(np.stack([r['clip_w'] for r in R]))], 1).float()
        prop = ((T(np.stack([r['prop'] for r in R])).flatten(1) - S['pmu']) / S['psd']).view(-1, 16, 29); z = (T(np.stack([r['zeta'] for r in R])) - S['zmu']) / S['zsd']
        a = np.stack([r['act'] for r in R]).copy(); a[:, :, :3] -= np.stack([r['eef0'] for r in R])[:, None]; act = (T(a.reshape(len(R), 4, 60)) - S['amu']) / S['asd']
        e = (T(np.stack([np.concatenate([r['e'], r['zeta']]) for r in R])) - S['emu']) / S['esd']
        L.append(base.l0(feat, prop, z, e, torch.arange(len(R), device=dev)).half().float()); A.append(act)   # the online stream stores l0 in fp16, so it is passed through fp16 here as well
    return torch.cat(L), torch.cat(A)
def auroc(y, r):
    y = np.asarray(y) > 0.5; p, n_ = r[y], r[~y]
    return float('nan') if len(p) == 0 or len(n_) == 0 else float(((p[:, None] > n_[None]).sum() + 0.5 * (p[:, None] == n_[None]).sum()) / (len(p) * len(n_)))

def read_index():
    import csv
    with open(INDEX, encoding='utf-8') as f: return list(csv.DictReader(f))

if __name__ == '__main__':
    runs = {'frozen': [], 'online': []}
    for r in read_index():
        if r['group'] == 'c2_trigger': runs['frozen' if r['arm'] == 'c2_frozen_head' else 'online'].append((r['run'], r['segment'], f"{r['piece']}->{r['slot']}", r['contact_onsite'] == '1', r['placed']))
    print('formal pieces: frozen', len(runs['frozen']), 'online', len(runs['online']), '| on-site contact verdicts:', sum(r[3] for r in runs['frozen']), sum(r[3] for r in runs['online']))
    assert len(runs['frozen']) == 24 and len(runs['online']) == 24
    res = {}
    for arm in ('frozen', 'online'):
        items = []
        for r in runs[arm]: items += build(r[0])
        l0, act = feats(items); res[arm] = (items, l0, act)
        rf = base.head(l0, act).cpu().numpy(); res[arm] += (rf,)
        print(f'\n[{arm}] executed-window samples {len(items)} (policy chunks {sum(not i["prim"] for i in items)}, primitive chunks {sum(i["prim"] for i in items)}), hazardous {sum(i["y"] for i in items)}')
        dt = np.array([i['tau'] - i['tau_c'] for i in items]); print('  frames since onset, rebuilt vs log, distribution of the difference', dict(zip(*np.unique(dt, return_counts=True))))
    np.savez(C2 + 'offline_frozen_1202_tmp.npz', ok=1)
    torch.save({a: dict(meta=[{k: v for k, v in i.items() if k not in ('clip_s', 'clip_w')} for i in res[a][0]], l0=res[a][1].half().cpu(), act=res[a][2].cpu(), rf=res[a][3]) for a in res}, C2 + 'offline_frozen_1202.pt')
    os.remove(C2 + 'offline_frozen_1202_tmp.npz'); print('saved', C2 + 'offline_frozen_1202.pt')
