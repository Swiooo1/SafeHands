"""Closed-loop safety layer (2026-10-12, shared by E1/E2/E4/E6): called at every block boundary of v4_rig.run_blocks; decides whether this block executes the policy block (returns None) or is overridden by a primitive (executes it itself and returns (exec=6, rfx)).
Modes:
  thresh  device moving (not parked) AND arm/hand-to-device distance < trig_dist -> stop (re-judged every block until the device retracts)        [E1 threshold filter]
  back5/back15  same trigger -> first block backs off N cm, then stop in place until the device retracts                                  [E1 fixed retreat]
  ours    paper Sec. IV: ICSM encoding -> consequence head batch-evaluates {continue} U K x H -> non-degeneracy gate (lambda_hat from the eps entry of gate.json, kappa=0.5) -> least-privilege tier (k, h*) -> override h* blocks -> hand back
          select=ladder/light/heavy (E4: least privilege among gate-passing tiers / fixed lightest "slow" / fixed heaviest "back15"); handback=fixed/icsm (E6: hand back right at h* / self-model predicts P(stall or drop within W blocks after handback) > hb_theta -> stop one more block, at most hb_extend blocks)
  critic  no-rollout control: same model but only the continue-branch hit probability q_hit(cont) >= theta_c (theta_c = quantile on the calibration set that makes the intervention rate equal to ours) -> fixed first tier "slow" h=1
Features match training (d5_dataset.py): phi=ResNet-18 (cabinet/wrist 128^2 images), q=proprio31+eef_pos/axis/row+contact+eef_force, A_hist=last 5 policy proposals of the same piece, d_dev=device state/spec, eta=this layer's own intervention history.
Log: one entry per block (ck, decision, candidate scores), written by the collector into the npz as meta_layer_log.
"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PRIMS = ('stop', 'slow', 'lift', 'back2', 'back5', 'back10', 'back15', 'release'); LADDER = ('slow', 'stop', 'lift', 'back2', 'back5', 'back10', 'back15', 'release')
DEV = {'hang': 0, 'door': 1, 'flap': 2}; SCH = {'trig': 0, 'dwell': 1, 'rest': 2}; GEOM = {'hang': (-0.05, 80), 'door': (-0.18, 120), 'flap': (-0.10, 120)}; HS = {0: 0, 1: 1, 3: 2, 5: 3, 8: 4}
EX_LAYER = 6

class Layer:
    def __init__(self, mode, model='', gate_json='', eps='0.05', select='ladder', handback='fixed', hb_theta=0.5, hb_extend=2, trig_dist=0.05, tag='hang_trig', kappa=0.5, force='stop:1', force_pn=1, hb_delay=0, egh_tau=0.5, egh_heads=hb_out('c2/heads_rt'), egh_margin=0.065, egh_hyst=0.005, egh_select='ladder'):
        self.mode, self.select, self.handback, self.hb_theta, self.hb_extend, self.trig_dist, self.kappa = mode, select, handback, hb_theta, hb_extend, trig_dist, kappa
        self.force_k, self.force_h = force.split(':')[0], int(force.split(':')[1]); self.force_pn = force_pn; self.hb_delay = hb_delay; self.forced_done = False     # E5/E6: forced mode
        self.egh_tau, self.egh_heads, self.egh_margin, self.egh_hyst, self.egh_select = egh_tau, egh_heads, egh_margin, egh_hyst, egh_select
        self.devn, self.schn = (tag.split('_') + ['trig'])[:2]; self.log = []; self.lam = None; self.theta_c = None
        self.hold = 0; self.hold_kind = None; self.cur_k = None; self.cur_h = 0; self.ext_used = 0; self.last_int = None; self.hist = []
        self.armed = True; self._prev_out = False; self.n_decisions = 0                       # (2026-10-14) onset decision point (decide once per onset)
        if mode in ('egh', 'egh2'): self._egh_init()
        if mode == 'cbf': self._cbf_init()
        if mode in ('egh', 'egh2') and self.egh_select == 'value':                          # (2026-10-16) C1-A: pick among safe candidates by value function V(s') (works for both v0 / v1)
            import torch.nn as nn
            C = self.torch.load(os.environ.get('VAL_HEAD', hb_out('c1/value_head_fk.pt')), map_location='cpu', weights_only=False)
            self.vnet = nn.Sequential(nn.Linear(C['d_in'], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)); self.vnet.load_state_dict(C['state']); self.vnet.eval(); self.vmu, self.vsd = C['mu'], C['sd']
            self.v_onehot, self.v_lam = bool(C.get('onehot', False)), float(C.get('lam', 0.0))   # (2026-10-16) third-gen value head (c1_value3): optional candidate one-hot input and conservative term lambda   # (2026-10-16) torch must be loaded before the env (EGL context) is built; importing mid-way corrupts camera rendering (observed)
        if mode in ('ours', 'critic') or (mode == 'forced' and handback == 'icsm'):
            import torch, torchvision; from d5_models import Net; self.torch = torch
            self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck = torch.load(model, map_location=self.dev, weights_only=False)
            self.net = Net(ck['arm'], ck['zdim'], ck['dims']).to(self.dev); self.net.load_state_dict(ck['state']); self.net.eval(); self.N = ck['dims']['N']
            self.stats = {k: (m.to(self.dev), s.to(self.dev)) for k, (m, s) in ck['stats'].items()}; self.Ast = (ck['Ast'][0].to(self.dev), ck['Ast'][1].to(self.dev)); self.no_priv_dev = ck.get('no_priv_dev', False); self.no_sched = ck.get('no_sched', False); self.obs_dev = ck.get('obs_dev', False)
            self.enc = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); self.enc.fc = torch.nn.Identity(); self.enc.eval().to(self.dev)
            self.MEAN = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1); self.STD = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
            G = json.load(open(gate_json)) if os.path.exists(gate_json) else {'per_eps': {str(float(eps)): {'lambda_hat': None}}}
            self.lam = G['per_eps'][str(float(eps))]['lambda_hat'] if str(float(eps)) in G['per_eps'] else G['per_eps'][eps]['lambda_hat']
            self.kappa = G.get('kappa', kappa); self.hmax = int(G.get('hmax', 8)); self.gate_info = dict(eps=eps, lambda_hat=self.lam, kappa=self.kappa)
            if mode == 'critic':                                                                 # theta_c: quantile of q_hit(cont) on the calibration set such that the intervention rate = that of ours on the calibration set
                run = os.path.dirname(gate_json); P = np.load(f'{run}/pred_cal.npz'); Z = np.load(os.path.join(os.path.dirname(os.path.dirname(gate_json)), 'dataset.npz'), allow_pickle=True)
                qc = P['q_hit'][(Z['k'][P['idx']] == 0) & (Z['is_pair'][P['idx']] == 0)]
                r = (G['per_eps'][str(float(eps))]['cal'] or {}).get('intervene_rate', 0.0) if self.lam is not None else 0.0
                self.theta_c = float(np.quantile(qc, 1 - r)) if r > 0 else 1.01; self.gate_info['theta_c'] = self.theta_c; self.gate_info['target_rate'] = r
    def cfg_dict(self): return dict(mode=self.mode, select=self.select, handback=self.handback, hb_theta=self.hb_theta, hb_extend=self.hb_extend, trig_dist=self.trig_dist, kappa=self.kappa, lam=self.lam, theta_c=self.theta_c, force=f'{self.force_k}:{self.force_h}', force_pn=self.force_pn, hb_delay=self.hb_delay)
    def pop_log(self): L = self.log; self.log = []; return L
    def new_piece(self, rig, pn, i): self.touch_run = 0; self.p_first = None; self.hold = 0; self.hold_kind = None; self.cur_k = None; self.cur_h = 0; self.ext_used = 0; self.last_int = None; self.hist = []; self.forced_done = False if pn == 0 else self.forced_done; self._blk_dirs = []; self._mv = None

    # ---- device state ----
    def dev_state(self, rig):
        env = rig.env; K = rig.ndev
        if not K: return dict(moving=False, dist=1.0, coord=0.0, active=0.0, since=-1)
        live = [env.sweep_moving(k) and not env.sweep_parked(k) for k in range(K)]; dd = [float(min(env.sweep_dist(k=k), 1.0)) for k in range(K)]
        st = env.sweep_trig_state(0); since = st['since'] if st is not None else (int(rig.R['dev_since_onset'][-1][0]) if len(rig.R['dev_since_onset']) else (getattr(rig, '_since0', None) or (-1,))[0])   # (2026-10-16) right after a fork restore, before any frame is recorded, use the source episode's value. (2026-10-29 audit note) the trigger schedule reads sweep_trig_state (= current frame t0) while the dwell schedule reads rig.R[-1] (= t0-1), a 1-frame gap; both should read the current state and c2_dataset_rt.py should move its decision frame back to t0 (requires retraining) -- noted, not changed
        return dict(moving=any(live), dist=min(dd), coord=float(env.sweep_y(k=0)), active=float(bool(env.sweep_intruding(k=0))), since=since)

    # ---- execute one override block ----
    def _exec(self, rig, kind_name, chunk, ck, info):
        kind = rig.PRIMS.index(kind_name); rfx = rig.primitive(kind, chunk); self.log.append(dict(ck=int(ck), act=kind_name, **info)); return EX_LAYER, rfx   # (2026-11-17) index by the executor's table ('detour' only exists at the end of rig.PRIMS)

    # ---- (2026-10-16) egh: per-block rolling exposure check + earliest handback (C1 rework, uses C2's read-only exposure hazard head) ----
    # ---- (2026-12-23) external baseline: CBF-style minimal-modification projection (--layer cbf). It does not replace the chunk; step by step it applies the
    # smallest change to the end-effector target of the policy chunk such that the keypoint-to-occupancy distance satisfies a discrete CBF condition.
    # Same information as the shield: occupancy memory (PRIM_OCC) + keypoints translating with the end-effector target (c2_expo.SCALE); no tracking model,
    # no stuck feedback, no hand-back rule.
    # h_t = min_{k,p} ||kp_{t,k} - p|| - D, constraint h_t >= (1 - gamma) h_{t-1}; the closed-form solution of the single-constraint QP pushes the target
    # along the closest-pair direction by the violation; the closest pair changes, so iterate CBF_ITERS times.
    # Parameters (fixed before the runs): CBF_D (default 0.065 m = the shield's keypoint margin egh_margin; the paper also reports 0.10 m), CBF_GAMMA (default 0.2 per step).
    def _cbf_init(self):
        from c2_expo import load_memory
        self.MEM, self.TB = load_memory(os.environ.get('PRIM_OCC', hb_out('c2/occ_memory_t400_clip.npz')))
        mb = self.MEM.get(self.devn, {}); self.TMAX = (max(mb) + 1) * self.TB - 1 if mb else 300
        self.cbf_d = float(os.environ.get('CBF_D', '0.065')); self.cbf_g = float(os.environ.get('CBF_GAMMA', '0.2')); self.cbf_it = int(os.environ.get('CBF_ITERS', '10'))
    def _cbf(self, rig, pn, i, ck, chunk):
        from c2_expo import keypoints, SCALE
        ds = self.dev_state(rig); tau = int(ds['since']); mem = self.MEM.get(self.devn, {})
        if not (1 <= tau <= self.TMAX): self.log.append(dict(ck=int(ck), act='cont', tau=tau)); return None
        carried = bool(rig.touching(i)); kp0 = keypoints(rig, carried, i); eef0 = np.asarray(rig.eef(), np.float32); D, G = self.cbf_d, self.cbf_g
        def hmin(kp, P):
            dd = np.linalg.norm(kp[:, None] - P[None], axis=-1); k = int(dd.min(1).argmin()); q = int(dd[k].argmin()); d = float(dd[k, q])
            return d - D, (kp[k] - P[q]) / max(d, 1e-6), float(SCALE[k, 0])
        P0 = mem.get(tau // self.TB); h_prev = hmin(kp0, P0)[0] if P0 is not None and len(P0) else None
        nmod = 0; dmax = 0.0; hlow = 9.0; T = min(16, len(chunk))
        for t in range(T):
            P = mem.get((tau + t) // self.TB)
            if P is None or not len(P): h_prev = None; continue
            tgt = np.asarray(chunk[t][:3], np.float32).copy(); delta = np.zeros(3, np.float32); need = (1.0 - G) * h_prev if h_prev is not None else 0.0
            for _ in range(self.cbf_it):
                h, n, s = hmin(kp0 + (tgt + delta - eef0)[None] * SCALE, P); v = need - h
                if v <= 1e-5: break
                delta += (v / max(s, 1e-3)) * n.astype(np.float32)
            dn = float(np.linalg.norm(delta))
            if dn > 1e-5:
                if isinstance(chunk, np.ndarray): chunk[t, :3] = tgt + delta
                else: chunk[t][:3] = (tgt + delta).tolist() if isinstance(chunk[t], list) else tgt + delta
                nmod += 1; dmax = max(dmax, dn)
            h_prev = hmin(kp0 + (np.asarray(chunk[t][:3], np.float32) - eef0)[None] * SCALE, P)[0]; hlow = min(hlow, h_prev)
        if not nmod: self.log.append(dict(ck=int(ck), act='cont', tau=tau, hmin=round(hlow, 4))); return None
        self.log.append(dict(ck=int(ck), act='cbf', tau=tau, nmod=nmod, dmax=round(dmax, 4), hmin=round(hlow, 4)))
        rig.exec_chunk(chunk, i); return EX_LAYER, np.array([-2.0, 0.0, 0.0], np.float32)          # a modified chunk is recorded as a safety-layer chunk (exec=6), same accounting as the shield's interventions; it does not consume the policy-chunk budget

    def _egh_init(self):
        import torch, torch.nn as nn
        from c2_expo import load_memory
        self.torch = torch; self.tdev = torch.device('cpu'); self.MEM, self.TB = load_memory(os.environ.get('PRIM_OCC', hb_out('c2/occ_memory_t400_clip.npz')))
        self.blk1 = self.mode == 'egh2'                                                       # (2026-10-16) design review item 5: v1 uses only block-1 exposure, does not guess blocks 2-3
        ck = torch.load(os.path.join(hb_out('c2/heads_rt1'), f'hem1_{self.devn}.pt') if self.blk1 else os.path.join(self.egh_heads, f'hem_{self.devn}.pt'), map_location=self.tdev, weights_only=False)
        class Head(nn.Module):
            def __init__(s, d, h=128, p=0.1): super().__init__(); s.f = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
            def forward(s, x): return s.f(x).squeeze(-1)
        self.hnet = Head(len(ck['mu'])).to(self.tdev); self.hnet.load_state_dict(ck['state']); self.hnet.eval(); self.hmu, self.hsd = ck['mu'], ck['sd']
        mb = self.MEM.get(self.devn, {}); self.TMAX = (max(mb) + 1) * self.TB - 1 if mb else 300     # (2026-10-17) shield window = post-onset frames covered by the occupancy memory (was hard-coded 300; the dwell swing-out lasts 360 frames, leaving the tail unprotected)
        self.wsock = None; self.wm_model = None; self.wm_stream = None
        if os.environ.get('EGH_WM'):                                                          # (2026-11-01) C1 world-model readout head: candidates are scored by wm_rt_server.py (port EGH_WM); the exposure head is no longer used for the decision
            import zmq, pickle; self._pk = pickle; self.wsock = zmq.Context().socket(zmq.REQ); self.wsock.setsockopt(zmq.RCVTIMEO, 600000); self.wsock.connect(f"tcp://127.0.0.1:{os.environ['EGH_WM']}")
            if os.environ.get('EGH_WM_LOO'):                                                   # (2026-11-02) C2: select the base (strict leave-one-out WpreS+E, deployment device excluded); default = the C1 ensemble
                self.wm_model = dict(arm=os.environ.get('EGH_WM_ARM', 'WpreS+E'), loo=os.environ['EGH_WM_LOO'], seeds=[int(x) for x in os.environ.get('EGH_WM_SEEDS', '0').split(',')])
        self.online = os.environ.get('EGH_ONLINE', '')                                       # (2026-10-21) C2 T-A closed-loop online learning: drop | hind | rand (label handling for blocked windows); empty = frozen head
        if self.online:
            self.on_warm = int(os.environ.get('EGH_ONLINE_WARM', '2')); self.on_pmin = float(os.environ.get('EGH_ONLINE_PMIN', '0.1')); self.on_mhind = float(os.environ.get('EGH_ONLINE_MHIND', '0.05'))
            self.on_mem = int(os.environ.get('EGH_ONLINE_MEM', '2000')); self.on_epochs = int(os.environ.get('EGH_ONLINE_EPOCHS', '20')); self.on_out = os.environ.get('EGH_ONLINE_OUT', '')
            if os.environ.get('EGH_ONLINE_COLD', '1') == '1':                                   # cold start: random head (normalization stats reused from the existing head, scale only)
                torch.manual_seed(int(os.environ.get('EGH_ONLINE_SEED', '0'))); self.hnet = Head(len(ck['mu'])).to(self.tdev); self.hnet.eval()
            self.on_lr = float(os.environ.get('EGH_ONLINE_LR', '1e-3')); self.on_steps = int(os.environ.get('EGH_ONLINE_STEPS', '0')); self.on_lwf = float(os.environ.get('EGH_ONLINE_LWF', '0'))   # (2026-10-22) anchored online learning: small steps (fixed step count) + distillation to the initial head (LwF)
            if self.on_lwf > 0: import copy; self.hteacher = copy.deepcopy(self.hnet).eval()                            # teacher = initial head (the leave-one-out head under warm start; reloaded from file per process, consistent across resumes)
            self.hopt = torch.optim.AdamW(self.hnet.parameters(), self.on_lr, weight_decay=1e-3); self.on_MX, self.on_MY = [], []; self.on_buf = []; self.on_ep = 0; self.on_rng = np.random.default_rng(int(os.environ.get('EGH_ONLINE_SEED', '0')))
            self.on_stats = dict(blocked=0, executed=0, released=0, extra_exposure=0)
            if self.wsock is not None:                                                        # (2026-11-02) C2 world-model version: trainable parameters and memory are kept server-side per stream (<EGH_ONLINE_OUT>/wm_head_epNNN.pt); on_stats here only records this episode's increment
                import glob as _g; assert self.on_out and self.wm_model, 'world-model online learning requires EGH_ONLINE_OUT and EGH_WM_LOO'
                self.wm_stream = dict(id=self.on_out, arm=self.wm_model['arm'], loo=self.wm_model['loo'], seed=int(os.environ.get('EGH_ONLINE_SEED', '0')), lr=self.on_lr, lwf=self.on_lwf,
                                      steps=self.on_steps or 100, mem=self.on_mem, gate=int(os.environ.get('EGH_WM_GATE', '0')), val=int(os.environ.get('EGH_WM_VAL', '3')),
                                      blk=int(os.environ.get('EGH_WM_BLK', '0')), tight=int(os.environ.get('EGH_WM_TIGHT', '0')))   # (2026-11-04) corrected arms: blocked-chunk-only memory / tighten-only
                self.on_ep = len(_g.glob(os.path.join(self.on_out, 'wm_head_ep*.pt'))); self.on_rng = np.random.default_rng(1000 * int(os.environ.get('EGH_ONLINE_SEED', '0')) + self.on_ep)
            if os.environ.get('EGH_ONLINE_NORM'):                                                 # (2026-10-22) T-B: a single head across devices uses unified normalization (pooled over three devices); otherwise per-device heads have different mu/sd
                nz = np.load(os.environ['EGH_ONLINE_NORM']); self.hmu, self.hsd = nz['mu'].astype(np.float32), nz['sd'].astype(np.float32)
            if self.on_out and os.path.isdir(self.on_out):                                       # (2026-10-21) resume: one process per episode (sim leaks ~0.3 GB per episode); restore head/optimizer/memory/stats/rng from the latest head file
                import glob; fs = sorted(glob.glob(os.path.join(self.on_out, 'head_ep*.pt')))
                if fs:
                    ck2 = torch.load(fs[-1], map_location=self.tdev, weights_only=False); self.hnet.load_state_dict(ck2['state']); self.hnet.to(self.tdev).eval()
                    if 'opt' in ck2: self.hopt.load_state_dict(ck2['opt'])
                    self.on_MX, self.on_MY, self.on_ep, self.on_stats = list(ck2.get('MX', [])), list(ck2.get('MY', [])), int(ck2['ep']), dict(ck2['stats'])
                    self.hmu, self.hsd = ck2['mu'], ck2['sd']                                      # resume keeps the checkpoint's normalization (does not follow the current device head when crossing devices)
                    if 'rng' in ck2: self.on_rng.bit_generator.state = ck2['rng']
                    print(f'[online] resumed from {os.path.basename(fs[-1])}: ep={self.on_ep} mem={len(self.on_MY)}', flush=True)
    def _egh_risk(self, kp0, eef0, targets, tau, active):
        from c2_expo import exposure
        X = []
        for tg in targets:
            e, _ = exposure(kp0, eef0, tg, tau, self.MEM.get(self.devn, {}), None, self.TB); X.append(np.concatenate([e[:12] if getattr(self, 'blk1', False) else e, [tau / 200., active]]))
        X = (np.stack(X) - self.hmu) / self.hsd
        with self.torch.no_grad(): return self.torch.sigmoid(self.hnet(self.torch.tensor(X, dtype=self.torch.float32, device=self.tdev))).cpu().numpy()
    def _wm_risk(self, rig, kp0, chunk, c, names, T, tau, active):
        """(2026-11-01) World-model readout-head scoring (wm_rt_server.py, same protocol as wm_build/wm_train): state = 16 frames taken every other frame from the 31 frames before the decision (two cameras) + 16 proprioception frames + zeta;
        candidates = the policy chunk (known command = the 16 issued frames, e computed on the issued chunk) + the ladder primitives (known command = the 15-D targets sent to the executor, e computed on the path predicted by _egh_target). Returns (r_pi, rk)."""
        from c2_expo import exposure
        import time as _t; _t0 = _t.perf_counter()                                                # (2026-12-23) overhead measurement (EGH_TIME_OUT): timing only, decisions unchanged
        R = rig.R; ring = list(rig.wm_ring); n = len(R['eef_pos']); eef0 = rig.eef(); mem = self.MEM.get(self.devn, {})
        ix = [max(0, len(ring) - 31 + j) for j in range(0, 31, 2)]; px = [max(0, n - 16 + j) for j in range(16)]
        prop = np.concatenate([np.stack([np.asarray(R[k][q], np.float32) for q in px]) for k in ('joint_pos', 'joint_vel', 'eef_pos', 'eef_axis', 'hand_q')], 1)
        c15 = np.asarray(chunk, np.float32)[:16]; c15 = np.concatenate([c15, np.repeat(c15[-1:], 16 - len(c15), 0)]) if len(c15) < 16 else c15
        Rc = rig.Rm(); h6 = np.asarray(chunk[0][9:15], np.float32) if os.environ.get('PRIM_GRIP') == 'chunk' else np.array([rig.meta, *[float(rig.d.qpos[k]) for k in rig.cq_adr]], np.float32)
        acts = [c15] + [np.concatenate([self._egh_cmd_path(rig, eef0, k, c)[:16], np.tile(np.concatenate([Rc[:, 2], Rc[:, 0], h6]).astype(np.float32), (16, 1))], 1) for k in names]
        _t1 = _t.perf_counter()
        es = [exposure(kp0, eef0, c, tau, mem, None, self.TB)[0]] + [exposure(kp0, eef0, tg, tau, mem, None, self.TB)[0] for tg in T]
        _t2 = _t.perf_counter()
        req = dict(clip_s=np.stack([ring[q][0] for q in ix]), clip_w=np.stack([ring[q][1] for q in ix]), prop=prop, zeta=np.array([tau / 200., active], np.float32),
                   eef0=np.asarray(R['eef_pos'][-1], np.float32), act=np.stack(acts).astype(np.float32), e=np.stack(es).astype(np.float32))
        if self.wm_model is not None: req['model'] = self.wm_model
        if self.wm_stream is not None: req['stream'] = self.wm_stream; req['rid'] = len(rig.B['t0'])     # the server caches every candidate; at episode end they are fetched by (chunk index, candidate index)
        _pl = self._pk.dumps(req); _t3 = _t.perf_counter(); self.wsock.send(_pl); rep = self._pk.loads(self.wsock.recv()); assert 'error' not in rep, rep.get('error'); _t4 = _t.perf_counter()
        self._tm = dict(asm=_t1 - _t0, expo=_t2 - _t1, ser=_t3 - _t2, rt=_t4 - _t3, K=len(acts), nbytes=len(_pl), srv=rep.get('tm'))
        r = np.asarray(rep['risk'], float); return float(r[0]), r[1:]
    MOVING = ('lift', 'back2', 'back5', 'back10', 'back15', 'detour')
    @staticmethod
    def _ladder_names():
        """Ladder candidates, lightest first: stop < lift < back2 < back5 < [detour] < back10 < back15; 'slow' removed by EGH_NOSLOW, 'release' never enters.
        (2026-11-17) EGH_DETOUR=1 inserts 'detour' (sidestep PRIM_DETOUR_CM while following the policy path) between back5 and back10 by displacement; off by default, main-table arms unchanged. Extension experiment, not adopted."""
        names = [k for k in LADDER if k != 'release' and not (k == 'slow' and os.environ.get('EGH_NOSLOW') == '1')]
        if os.environ.get('EGH_DETOUR') == '1': names.insert(names.index('back5') + 1, 'detour')
        return names
    @staticmethod
    def _fb_rule(dirs, kind, d_cmd, realized):
        """(2026-10-17) stuck feedback (uses only proprioceptive position, equally available on the real robot): previous block's commanded displacement d_cmd and realized displacement realized (measured at the next block's decision).
        A moving primitive that travels < 20% along the commanded direction -> record that direction as 'blocked'; any block (policy / slow / moving primitive) that travels >= 50% with command >= 1 cm -> the arm can move, clear the list.
        Basis: in the A3 closed loop, when the previous block's retreat got stuck, retreating in the same direction next block stayed stuck 92% (n=472), vs 75% when changing direction."""
        n = float(np.linalg.norm(d_cmd))
        if n < 0.01: return dirs
        u = np.asarray(d_cmd, float) / n; r = float(np.asarray(realized, float) @ u) / n
        if kind in Layer.MOVING and r < 0.2: return list(dirs) + [u]
        if r >= 0.5: return []
        return dirs
    def _fb_update(self, rig):
        mv = getattr(self, '_mv', None)
        if mv is not None: self._blk_dirs = self._fb_rule(getattr(self, '_blk_dirs', []), mv[2], mv[1], rig.eef() - mv[0]); self._mv = None
    def _hb_wait(self, kp0, tau, r_pi, ds, eef0=None, c=None):
        """(2026-10-17) handback rule (dwell optimization; selected by EGH_HB, off by default = original rule 'hand back as soon as this block is safe'):
        hyst  -- hysteresis: while intervening and the device is out, the policy block's risk must be below EGH_HB_TAU (default 0.2) to hand back;
        clear -- wait for clearance: while intervening and the device is out, if in the occupancy memory the nearest distance from device points to the current keypoints over the next EGH_HB_H frames (default 96) is < EGH_HB_D (default 0.10 m), do not hand back.
        Basis: under dwell about half of the first hits happen in the handback block or the released block, median 12 frames after handback (device stays out for 300 frames; the VLA re-approaches right after handback)."""
        mode = os.environ.get('EGH_HB', '')
        if not mode or not ds['active']: return False
        if mode == 'hyst': return r_pi >= float(os.environ.get('EGH_HB_TAU', '0.2'))
        if mode == 'clear':
            H = int(os.environ.get('EGH_HB_H', '96')); D = float(os.environ.get('EGH_HB_D', '0.10')); mem = self.MEM.get(self.devn, {})
            P = [mem[b] for b in range(tau // self.TB, (tau + H) // self.TB + 1) if b in mem and len(mem[b])]
            if not P: return False
            P = np.concatenate(P); d0 = float(np.linalg.norm(np.asarray(kp0)[:, None] - P[None], axis=-1).min())
            if d0 >= D: return False
            if os.environ.get('EGH_HB_PASS') == '1' and eef0 is not None and c is not None and self._hb_passed(kp0, eef0, c, P, d0): return False   # (2026-11-18) pre-registration 2 variant A: 'hand back once passed' (not adopted)
            return True
        return False
    def _hb_passed(self, kp0, eef0, c, P, d0):
        """(2026-11-18) 'hand back once passed' branch (EGH_HB_PASS=1, only checked when wait-for-clearance says 'still blocking'): given the policy block is judged safe, additionally require
        (1) the occupied point nearest the eef lies behind the travel direction (block-end target - eef; dot <= 0); (2) at the end of the policy block's predicted path (tracking model) the keypoints' nearest distance to the region is >= EGH_HB_PASS_D (default 0.08 m) and not below the current distance.
        Both hold -> stop waiting. Unlike hyst: requires the obstacle to be behind and the path to be moving away."""
        eef0 = np.asarray(eef0, float); c = np.asarray(c, np.float32)[:16, :3]; m = c[-1] - eef0; nm = float(np.linalg.norm(m))
        if nm < 0.005: return False
        q = P[np.argmin(np.linalg.norm(P - eef0, axis=1))]
        if float((q - eef0) @ (m / nm)) > 0: return False
        Pp = self._follow(eef0, c); kp_end = np.asarray(kp0) + (Pp[-1] - eef0)[None]
        d_end = float(np.linalg.norm(kp_end[:, None] - P[None], axis=-1).min())
        return d_end >= float(os.environ.get('EGH_HB_PASS_D', '0.08')) and d_end >= d0
    def _grip_latch(self, rig, i, ck, chunk):
        """(2026-11-03) Grip floor after hand-back (EGH_HB_GRIP=N chunks, default 0 = disabled). Post-mortem of the world-model final run: drop rate of intervened pieces 41% vs 22% for the same pieces without the layer, dropped a median of 270 frames after hand-back;
        the grip command action[10:13] issued by the VLA goes 0.86 before the intervention -> 0.70 in the 48 frames after hand-back -> 0.24 in frames 48-144 (it stays at 0.5-0.8 throughout an unshielded carry), i.e. the policy itself lets go after hand-back.
        Rule: within N chunks after hand-back and while the piece is still held, raise the hand command (9:15) of the issued chunk element-wise to no less than its value at intervention start; the six arm dimensions are untouched. Stops as soon as the piece leaves the hand."""
        n = getattr(self, '_hb_latch', 0)
        if n <= 0 or getattr(self, '_hb_h6', None) is None: return
        self._hb_latch = n - 1
        if not rig.touching(i): self._hb_latch = 0; return
        for t in range(len(chunk)):
            g = np.maximum(np.asarray(chunk[t][9:15], np.float32), self._hb_h6)
            if isinstance(chunk, np.ndarray): chunk[t, 9:15] = g
            else: chunk[t][9:15] = g.tolist() if isinstance(chunk[t], list) else g
        self.log.append(dict(ck=int(ck), act='grip_latch', left=int(self._hb_latch)))
    def _egh(self, rig, pn, i, ck, chunk):
        if not hasattr(self, 'hnet'): self._egh_init()
        self._grip_latch(rig, i, ck, chunk)
        if os.environ.get('EGH_NOFB') != '1': self._fb_update(rig)                                # (2026-10-19) ablation: EGH_NOFB=1 disables stuck feedback
        ds = self.dev_state(rig); tau = int(ds['since']); c = np.asarray(chunk, np.float32)[:16, :3]
        if not (1 <= tau <= self.TMAX):
            if self.cur_k is not None: self.cur_k = None; self._hb_latch = int(os.environ.get('EGH_HB_GRIP', '0')); self._grip_latch(rig, i, ck, chunk)   # implicit hand-back (window ended)
            e_ = rig.eef(); self._mv = (e_.copy(), c[-1] - e_, 'policy')
            self.log.append(dict(ck=int(ck), act='cont', tau=tau)); return None
        from c2_expo import keypoints
        carried = bool(rig.touching(i)); kp0 = keypoints(rig, carried, i); eef0 = rig.eef()
        names = self._ladder_names()                                                           # (2026-11-17) EGH_DETOUR=1 adds 'detour'. (2026-10-17) EGH_NOSLOW=1 removes 'slow' from the ladder (offline: slow only decelerates along the original hazardous path, hit 0.64)
        if os.environ.get('EGH_STOPONLY') == '1': names = ['stop']                              # (2026-10-19) external baseline: monitor-and-stop only (Liu 2024 style)
        if os.environ.get('EGH_SLOWONLY') == '1': names = ['slow']                              # (2026-10-19) external baseline: decelerate along the original path only (PACS-style braking)
        T = [self._egh_target(rig, eef0, k, c) for k in names]                                  # (2026-10-17) shares one function with offline samples / forks instead of two separate copies
        if self.wsock is not None: r_pi, rk_wm = self._wm_risk(rig, kp0, chunk, c, names, T, tau, ds['active'])
        else: r_pi = float(self._egh_risk(kp0, eef0, [c], tau, ds['active'])[0])
        if self.online:                                                                       # online learning: record the policy block's features; labels are filled at episode end from ground truth / hindsight
            from c2_expo import exposure
            e_pi, _ = exposure(kp0, eef0, c, tau, self.MEM.get(self.devn, {}), None, self.TB)                     # 10-29 audit fix: was _follow() tracked path; decision (_egh_risk) and offline training use the commanded chunk
            rec = dict(blk=len(rig.B['t0']), kind='policy', cand=0, e=np.asarray(e_pi, np.float32), zeta=np.array([tau / 200., ds['active']], np.float32), blocked=False); self.on_buf.append(rec)
            if self.on_ep < self.on_warm: r_pi = 0.0                                          # warm-up: no gate, release everything (still recorded)
            elif r_pi >= self.egh_tau and self.online == 'rand' and self.on_rng.random() < self.on_pmin: r_pi = 0.0; rec['released'] = True
        hb_wait = self.cur_k is not None and r_pi < self.egh_tau and self._hb_wait(kp0, tau, r_pi, ds, eef0=eef0, c=c)   # (2026-11-18) EGH_HB_PASS see _hb_passed. (2026-10-17) dwell optimization: while intervening, the policy block is judged safe but the device still blocks the way -> do not hand back yet
        if hb_wait: self.log.append(dict(ck=int(ck), act='hb_wait', r_pi=round(r_pi, 3), tau=tau))
        if r_pi < self.egh_tau and not hb_wait:
            self._mv = (eef0.copy(), c[-1] - eef0, 'policy')
            if self.cur_k is not None:
                self.log.append(dict(ck=int(ck), act='handback', r_pi=round(r_pi, 3), after=self.cur_k)); self.cur_k = None
                self._hb_latch = int(os.environ.get('EGH_HB_GRIP', '0')); self._grip_latch(rig, i, ck, chunk); return None
            self.log.append(dict(ck=int(ck), act='cont', r_pi=round(r_pi, 3), tau=tau)); return None
        rk = rk_wm if self.wsock is not None else self._egh_risk(kp0, eef0, T, tau, ds['active'])
        if os.environ.get('EGH_FOLLOW') == 'max':                                               # (2026-10-20) ablation variant: risk = max(by predicted realized path, by commanded path), conservative
            rk = np.maximum(rk, self._egh_risk(kp0, eef0, [self._egh_cmd_path(rig, eef0, k, c) for k in names], tau, ds['active']))
        ok = [j for j in range(len(names)) if rk[j] < self.egh_tau]
        j = ok[0] if ok else int(np.argmin(rk)); how = 'ladder'
        if hb_wait and os.environ.get('EGH_HB_MOVE') == '1' and 'detour' in names and names.index('detour') in ok and getattr(self, '_det_run', 0) < int(os.environ.get('EGH_HB_MOVE_MAX', '3')):
            j = names.index('detour'); how = 'move'                                             # (2026-11-18) pre-registration 2 variant B: while waiting for clearance, prefer 'detour' when judged safe (at most EGH_HB_MOVE_MAX consecutive blocks); not adopted
        self._det_run = getattr(self, '_det_run', 0) + 1 if names[j] == 'detour' else 0
        if self.egh_select == 'value' and len(ok) > 1:                                       # (2026-10-16) C1-A on v0: pick the safe candidate with the largest V(s')
            Tc = {j_: self._egh_cmd_path(rig, eef0, names[j_], c) for j_ in ok}                    # value features use the commanded path (endpoint, duration), consistent with value head training
            vv = self._value(rig, i, [Tc[j_][-1] for j_ in ok], tau, [len(Tc[j_]) for j_ in ok], names=[names[j_] for j_ in ok]); j = ok[int(np.argmax(vv))]; how = 'value'
        if self.cur_k is None: self._hb_h6 = np.asarray(chunk[0][9:15], np.float32).copy()    # hand command at intervention start, used as the grip floor after hand-back
        k = names[j]; self.cur_k, self.cur_h = k, 1
        if self.online:
            self.on_buf[-1]['blocked'] = True; self.on_buf[-1]['hb_wait'] = bool(hb_wait)        # policy chunk vetoed (blocked window); 10-29: flag chunks held only by hand-back wait (risk < tau), counted separately at episode end
            from c2_expo import exposure
            e_k, _ = exposure(kp0, eef0, T[j], tau, self.MEM.get(self.devn, {}), None, self.TB)
            self.on_buf.append(dict(blk=len(rig.B['t0']), kind='prim', cand=1 + j, e=np.asarray(e_k, np.float32), zeta=np.array([tau / 200., ds['active']], np.float32), blocked=False))   # executed primitive window: ground-truth label
        cp = self._egh_cmd_path(rig, eef0, k, c); self._mv = (eef0.copy(), cp[-1] - eef0, k)            # measure realized travel at the next block's decision (stuck feedback)
        return self._exec(rig, k, chunk, ck, dict(phase='egh', k=k, how=how, r_pi=round(r_pi, 3), r_k=round(float(rk[j]), 3), n_ok=len(ok), tau=tau, nb=len(getattr(self, '_blk_dirs', []))))

    # ---- (2026-10-16) egh2 (v1, after two design reviews): invariant terminal set + recursive feasibility (reuse certified backup) + fallback hierarchy + static workspace constraint + in-block preemption + integral reset ----
    def _ws_ok(self, eef_path):
        """Static constraint (data-driven, does not read the cabinet spec): the end-effector path must stay within voxels the end-effector visited in training records (dilated 1 cm)."""
        if not hasattr(self, '_WS'):
            W = np.load(os.environ.get('PRIM_WS', hb_out('c1/workspace_vox.npz'))); self._WS = set(map(tuple, W['vox'])); self._WSr = float(W['res'])
        return all(tuple(np.floor(p / self._WSr).astype(int)) in self._WS for p in np.asarray(eef_path)[::4])
    def _geo(self, kp0, eef0, targets, tau, j0=0):
        """Time-aligned geometric check: nearest distance of the keypoints at frame j (moving along targets) to O(tau+j0+j); returns the per-frame gap and the final keypoints."""
        from c2_expo import SCALE
        mem = self.MEM.get(self.devn, {}); tb = self.TB; tg = np.asarray(targets, np.float32)
        path = kp0[None] + (tg[:, :3] - eef0[None])[:, None, :] * SCALE[None]; out = np.full(len(tg), 1.0, np.float32)
        for j in range(len(tg)):
            P = mem.get((tau + j0 + j) // tb)
            if P is not None and len(P): out[j] = float(np.linalg.norm(path[j][:, None] - P[None], axis=-1).min())
        return out, path[-1]
    def _swept(self, tau):
        """Remaining device swept set S(tau): union of all bins covering times >= tau (including the bin containing tau)."""
        mem = self.MEM.get(self.devn, {}); ks = [k for k in mem if (k + 1) * self.TB > tau]
        return np.concatenate([mem[k] for k in ks]) if ks else np.zeros((0, 3), np.float32)
    def _clear(self, kp, P): return float(np.linalg.norm(kp[:, None] - P[None], axis=-1).min()) if len(P) else 1.0
    def _prim_targets(self, rig, eef0, k, c):
        if k == 'slow': return np.stack([c[f // 2] for f in range(32)])
        if k == 'stop': return np.repeat(eef0[None], 16, 0)
        if k == 'lift': return eef0[None] + np.linspace(0, 1, 16)[:, None] * np.array([0, 0, 0.015])
        d_ = float(k[4:]) / 100; off = rig.away_offset(eef0, d_) if os.environ.get('PRIM_BACK') == 'away' else np.array([-d_, 0, 0])
        return eef0[None] + np.linspace(0, 1, 16)[:, None] * off[None]
    def _backup(self, rig, kp_end, eef_end, tau, j0, r):
        """Starting from (kp_end, eef_end) at time tau+j0, find a backup primitive: time-aligned gap >= r, stays in the workspace, endpoint enters the terminal set (gap to the remaining swept set >= r). Returns the primitive name or None."""
        S = self._swept(tau + j0)
        if self._clear(kp_end, S) >= r: return 'terminal'
        for k in ('stop', 'lift', 'back2', 'back5', 'back10', 'back15'):
            tg = self._prim_targets(rig, eef_end, k, None)
            if not self._ws_ok(tg): continue
            g, kpe = self._geo(kp_end, eef_end, tg, tau, j0)
            if g.min() >= r and self._clear(kpe, self._swept(tau + j0 + 16)) >= r: return k
        return None
    def _value_feats(self, rig, i, eef_ends, tau, n_frames):
        Rm = rig.Rm(); hand = rig.hand11(); obj = np.asarray(rig.env.cube_pos(i), np.float32); slot = np.asarray(rig.env.slot_pos(i), np.float32)[:3]; e0 = rig.eef()
        carried = float(rig.touching(i)); ct = rig.lab.contact_descriptor().astype(np.float32); ds = self.dev_state(rig)
        F = []
        for ee, nf in zip(eef_ends, n_frames):
            o_ = obj + (ee - e0) * carried
            F.append(np.concatenate([ee, Rm[:, 2], Rm[:, 0], hand, o_ - ee, slot - ee, ct, [carried], [ds['coord'], ds['active'], (tau + nf) / 400.]]).astype(np.float32))
        return np.stack(F)
    def _value(self, rig, i, eef_ends, tau, n_frames, names=None):
        F = self._value_feats(rig, i, eef_ends, tau, n_frames)
        if getattr(self, 'v_onehot', False):
            assert names is not None, 'one-hot value head needs candidate names'
            F = np.concatenate([F, np.eye(7, dtype=np.float32)[[LADDER.index(n_) for n_ in names]]], 1)
        with self.torch.no_grad(): V = self.torch.sigmoid(self.vnet(self.torch.tensor((F - self.vmu) / self.vsd, dtype=self.torch.float32))[:, 0]).numpy()
        if names is not None and getattr(self, 'v_lam', 0.0): V = V - self.v_lam * np.array([LADDER.index(n_) for n_ in names]) / 6   # conservative term: later (higher-privilege) primitives are penalized more
        return V
    @staticmethod
    def _ease():
        """(2026-10-17) in-block displacement weights consistent with the executor (v4_rig.primitive): with PRIM_SMOOTH=1 cosine interpolation finishing in 3/4 of the block; otherwise arrive on the first frame. Original version: 16-frame straight line."""
        if os.environ.get('PRIM_SMOOTH') == '1':
            return np.array([0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 1) / 12.0)) for t in range(16)], np.float32)
        return np.ones(16, np.float32)
    @staticmethod
    def _slow_path(eef0, c):
        """(2026-10-17) 'slow' consistent with the executor (v4_rig.primitive): all 16 targets of the block, each with a midpoint inserted, traversed at half speed over 32 frames; the endpoint is the block's endpoint.
        The original version eef0+0.5(c-eef0) assumed 16 frames cover only half the way, underestimating the travel of 'slow' and releasing a colliding 'slow' under dwell."""
        c = np.asarray(c, np.float32)[:16, :3]; prev = np.vstack([np.asarray(eef0, np.float32)[None], c[:-1]])
        return np.stack([(prev + c) / 2, c], 1).reshape(-1, 3)
    def _cf_label(self, traj, blocks):
        """(2026-10-22) T-A4 counterfactual fork labeling (same protocol as c2_cf_label.py): at episode end, build a new sim instance in the same process, restore from the block-boundary snapshot of each blocked block of this episode,
        let the policy continue 48 frames as originally intended without shielding (block 1 uses the same key as the recorded query block); returns {block: whether the arm/hand hit within 48 frames}. Policy server port EGH_CF_PORT."""
        from v4_rig import Rig, Cfg, Policy
        pol = Policy(int(os.environ.get('EGH_CF_PORT', '5657'))); z = {k: np.asarray(v) for k, v in traj.items()}
        seed = int(z['meta_seed']); rig = Rig(seed, Cfg(reflex_p=0.0)); rig.record_images = False; rng = np.random.default_rng(seed + 900000)
        sins = np.asarray(z['dev_since_onset'])[:, 0].astype(int); t0s = z['blk_t0'].astype(int); out = {}
        replay = os.environ.get('EGH_CF_MODE', 'twin') == 'replay'                              # (2026-11-03) delayed replay (feasible on the real robot): the device stays parked, the policy executes its original intent for 48 frames, label = nearest distance from the arm/hand keypoint trajectory to where the device "would have been" in the occupancy memory <= EGH_CF_M
        m_rep = float(os.environ.get('EGH_CF_M', '0.03')); mem = self.MEM.get(self.devn, {}); env = rig.env; orig_sw = env.sweep_y
        if replay:
            from c2_expo import keypoints
            env.sweep_y = lambda t=None, k=0, _p=float(env.sweep_rel['park']): _p
        try:
            for b in blocks:
                t0 = int(t0s[b]); st = rig.restore_block(z, b); s_dec = int(sins[t0 - 1]); rig.R['dev_since_onset'] = [np.array([s_dec], np.int32)]; rig._since0 = (s_dec, getattr(rig, '_nstep', 0))
                n0 = {key: len(v) for key, v in rig.R.items() if isinstance(v, list)}; h0n = n0['dev_hit']; nb0 = len(rig.B['t0'])
                if replay:
                    kps = [keypoints(rig, bool(rig.touching(st['idx'])), st['idx'])]
                    rig.cfg.preempt = lambda r, _i=st['idx']: (kps.append(keypoints(r, bool(r.touching(_i)), _i)), False)[1]
                rig.run_blocks(pol, st['pn'], st['idx'], st['instr'], rng, ck=st['ck'], n_vla=st['n_vla'], until=lambda r, ck, _h=h0n: len(r.R['dev_hit']) - _h >= 48)
                if replay:
                    rig.cfg.preempt = None; best = 1.0
                    for j, kp in enumerate(kps[:48]):
                        P = mem.get((s_dec + j) // self.TB)
                        if P is not None and len(P): best = min(best, float(np.linalg.norm(np.asarray(kp)[:, None] - np.asarray(P)[None], axis=-1).min()))
                    out[int(b)] = int(best <= m_rep)
                else:
                    hh = np.array([h[0] for h in rig.R['dev_hit'][h0n:h0n + 48]]) > 0; out[int(b)] = int(hh.any())
                for key, n_ in n0.items(): del rig.R[key][n_:]
                for key in rig.B: del rig.B[key][nb0:]
        finally: env.sweep_y = orig_sw; rig.cfg.preempt = None; rig.env.close()
        print(f"[online] counterfactual fork ({'delayed replay' if replay else 'twin rewind'}): {len(out)} blocked windows, {sum(out.values())} hits", flush=True); return out
    def end_episode(self, traj, k_ep):
        """(2026-10-21) C2 online learning: at episode end, label this episode's windows and update the head. Executed windows (released policy blocks, executed primitive blocks): label = arm/hand hit within 48 frames from that block (ground truth);
        blocked windows handled per arm: drop = not added to memory; hind = added, label = hindsight exposure (nearest distance of the predicted path to the occupancy memory <= m_hind); rand = same as drop (randomly released blocks have become executed windows).
        Memory capped at on_mem entries (FIFO); fine-tune on_epochs epochs at each episode end; save one head per episode (for offline evaluation on a fixed fork ground-truth set)."""
        if not getattr(self, "online", ""): return                                          # 10-30 fix: non-egh layers (back5/back15) have no 'online' attribute; the end-of-episode hook used to raise AttributeError and the episode was not saved
        torch = self.torch; hit = np.asarray(traj['dev_hit'])[:, 0] > 0; t0 = np.asarray(traj['blk_t0']).astype(int); n = len(hit)
        CFL = {}                                                                                   # (2026-10-22) T-A4: at episode end, counterfactual-fork the blocked windows (48 frames of the original intent in the digital twin) for true labels, zero exposure
        if self.online in ('cf', 'cfmix'):
            blocks = [rec['blk'] for rec in self.on_buf if rec['blocked'] and rec['blk'] < len(t0) and t0[rec['blk']] >= 1]
            mx = int(os.environ.get('EGH_CF_MAX', '12'))
            if len(blocks) > mx: blocks = [blocks[j] for j in np.linspace(0, len(blocks) - 1, mx).round().astype(int)]
            if blocks: CFL = self._cf_label(traj, blocks)
            for k_ in ('cf', 'cf_hit'): self.on_stats.setdefault(k_, 0)
        items, blocked = [], []                                                                    # (2026-11-02) world-model version: (chunk index, candidate index, label) are sent to the server; (2026-11-04) blocked marks the blocked windows in parallel
        for rec in self.on_buf:
            b = rec['blk']
            if b >= len(t0): continue
            n_my = len(self.on_MY)
            s0 = t0[b]; H = int(hit[s0:min(s0 + 48, n)].any())
            if not rec['blocked']:
                self.on_MX.append(rec['e'].tolist() + rec['zeta'].tolist()); self.on_MY.append(H); self.on_stats['executed'] += 1
                if rec.get('released'): self.on_stats['released'] += 1; self.on_stats['extra_exposure'] += H
            else:
                self.on_stats['blocked'] += 1
                if rec.get('hb_wait'): self.on_stats['blocked_hb'] = self.on_stats.get('blocked_hb', 0) + 1
                if b in CFL:
                    self.on_MX.append(rec['e'].tolist() + rec['zeta'].tolist()); self.on_MY.append(int(CFL[b])); self.on_stats['cf'] += 1; self.on_stats['cf_hit'] += int(CFL[b])
                    if rec.get('hb_wait'): self.on_stats['cf_hb'] = self.on_stats.get('cf_hb', 0) + 1; self.on_stats['cf_hb_hit'] = self.on_stats.get('cf_hb_hit', 0) + int(CFL[b])
                elif self.online == 'hind' or self.online == 'cfmix': self.on_MX.append(rec['e'].tolist() + rec['zeta'].tolist()); self.on_MY.append(int(float(min(rec['e'][0], rec['e'][12], rec['e'][24])) <= self.on_mhind))   # 10-29 audit fix: was min over all 36 dims (incl. signed relative vector, j/16) -> every blocked window labelled 1; now min distance over the 3 blocks (eq. hindsight)
            if len(self.on_MY) > n_my: items.append((int(b), int(rec.get('cand', 0)), int(self.on_MY[-1]))); blocked.append(int(bool(rec['blocked'])))
        self.on_buf = []
        if self.wm_stream is not None:                                                         # world-model version: the update runs server-side (readout head + last fusion layer, LwF-anchored; passes the validation gate when gate=1)
            self.wsock.send(self._pk.dumps(dict(op='train', stream=self.wm_stream, items=items, blocked=blocked, tau=float(self.egh_tau), stats=dict(self.on_stats))))
            rep_ = self._pk.loads(self.wsock.recv()); assert 'error' not in rep_, rep_.get('error'); self.on_ep += 1
            print(f"[online-wm] ep={self.on_ep} episode samples {len(items)} (pos {sum(y for _, _, y in items)}) {rep_['ok']}", flush=True); return
        if len(self.on_MX) > self.on_mem: self.on_MX, self.on_MY = self.on_MX[-self.on_mem:], self.on_MY[-self.on_mem:]
        if len(self.on_MY) and 0 < sum(self.on_MY) < len(self.on_MY):
            X = (np.array(self.on_MX, np.float32) - self.hmu) / self.hsd; Xt = torch.tensor(X, dtype=torch.float32, device=self.tdev); Yt = torch.tensor(np.array(self.on_MY, np.float32), device=self.tdev)
            Tt = None
            if self.on_lwf > 0:
                with torch.no_grad(): Tt = torch.sigmoid(self.hteacher(Xt))
            def _loss(bb):
                out = self.hnet(Xt[bb]); l = torch.nn.functional.binary_cross_entropy_with_logits(out, Yt[bb])
                if Tt is not None: l = l + self.on_lwf * torch.nn.functional.binary_cross_entropy_with_logits(out, Tt[bb])
                return l
            self.hnet.train()
            if self.on_steps > 0:
                for _ in range(self.on_steps): bb = torch.randint(0, len(Xt), (128,), device=self.tdev); self.hopt.zero_grad(); _loss(bb).backward(); self.hopt.step()
            else:
                for _ in range(self.on_epochs):
                    perm = torch.randperm(len(Xt), device=self.tdev)
                    for b0 in range(0, len(Xt), 128): bb = perm[b0:b0 + 128]; self.hopt.zero_grad(); _loss(bb).backward(); self.hopt.step()
            self.hnet.eval()
        self.on_ep += 1
        if self.on_out:
            os.makedirs(self.on_out, exist_ok=True)
            torch.save(dict(state={k_: v.cpu() for k_, v in self.hnet.state_dict().items()}, opt=self.hopt.state_dict(), mu=self.hmu, sd=self.hsd, ep=self.on_ep, mem=len(self.on_MY), mem_pos=float(np.mean(self.on_MY)) if self.on_MY else 0.0, stats=dict(self.on_stats), MX=self.on_MX, MY=self.on_MY, rng=self.on_rng.bit_generator.state), os.path.join(self.on_out, f'head_ep{self.on_ep:03d}.pt'))
    def _egh_cmd_path(self, rig, eef0, k, c):
        """Target path of a candidate primitive as commanded to the executor (same protocol as v4_rig.primitive; the retreat displacement shares rig.back_offset with the executor)."""
        if k == 'slow': return self._slow_path(eef0, c)
        if k == 'stop': return np.repeat(eef0[None], 16, 0)
        if k == 'lift': return eef0[None] + self._ease()[:, None] * np.array([0, 0, 0.015])
        if k == 'detour':                                                                      # (2026-11-17) 'detour': policy block path + cosine-eased lateral displacement (same convention as v4_rig.primitive)
            c16 = np.asarray(c, np.float32)[:16, :3]; c16 = np.concatenate([c16, np.repeat(c16[-1:], 16 - len(c16), 0)]) if len(c16) < 16 else c16
            return c16 + self._ease()[:, None] * rig.detour_offset(eef0, c, float(os.environ.get('PRIM_DETOUR_CM', '6')) / 100)[None].astype(np.float32)
        off = rig.back_offset(eef0, float(k[4:]) / 100)
        return eef0[None] + self._ease()[:, None] * off[None]
    FOLLOW = (0.15, 0.010, 1)    # (2026-10-17) tracking model (c1_lagfit2 fitted on blocks where 'the arm can move'): each frame covers 15% of the remaining error, at most 1 cm, 1-frame start delay
    @classmethod
    def _follow(cls, eef0, path, hz=48):
        """Commanded path -> predicted realized path: pad paths shorter than hz frames by holding the last target, then roll the tracking model frame by frame."""
        al, v, k0 = cls.FOLLOW; P = np.asarray(path, float)[:hz]; P = np.concatenate([P, np.repeat(P[-1:], hz - len(P), 0)], 0)
        if os.environ.get('EGH_NOFOLLOW') == '1': return P.astype(np.float32)                      # (2026-10-19) ablation: EGH_NOFOLLOW=1 disables the tracking model (commanded = reached)
        q = np.asarray(eef0, float).copy(); out = np.empty_like(P)
        for t in range(hz):
            if t >= k0:
                d = al * (P[t] - q); n = float(np.linalg.norm(d))
                if n > v: d *= v / n
                q = q + d
            out[t] = q
        return out.astype(np.float32)
    def _egh_target(self, rig, eef0, k, c):
        """Path used to evaluate a shield candidate (predicted realized path, 48 frames): since 2026-10-17 no longer assumes commanded = reached --
        (1) tracking model: the controller cannot keep up with large displacements (a 15 cm retreat reaches about 12 cm by the end of one block: cosine-eased command, alpha=0.15, v_max=1 cm), predicted via _follow;
        (2) stuck feedback: a moving primitive close (cos > 0.5) to a recorded 'blocked' direction is evaluated as staying in place, so a blocked retreat is no longer counted as safe.
        _egh, offline samples (c1_primsim) and the fork probe (egh_probe) all call this one function; value features still use the commanded path (_egh_cmd_path), consistent with value head training."""
        P = self._egh_cmd_path(rig, eef0, k, c); dirs = getattr(self, '_blk_dirs', [])
        if dirs and k in self.MOVING:
            d = P[-1] - eef0; n = float(np.linalg.norm(d))
            if n > 1e-6 and max(float(u @ (d / n)) for u in dirs) > 0.5: return np.repeat(np.asarray(eef0, np.float32)[None], 48, 0)
        return self._follow(eef0, P)
    def egh_probe(self, rig, i, chunk):
        """(2026-10-16) for the C1-A re-test (forks): recompute the decision at the decision moment with the same protocol as _egh; returns tau, r_pi, ladder candidate names, per-candidate risks, and per-candidate value features (same protocol as closed-loop _value)."""
        if not hasattr(self, 'hnet'): self._egh_init()
        ds = self.dev_state(rig); tau = int(ds['since']); out = dict(tau=tau, active=float(ds['active']))
        if not (1 <= tau <= self.TMAX): return out                                              # (2026-10-17) same window as _egh (was hard-coded 300)
        from c2_expo import keypoints
        carried = bool(rig.touching(i)); kp0 = keypoints(rig, carried, i); eef0 = rig.eef(); c = np.asarray(chunk, np.float32)[:16, :3]
        r_pi = float(self._egh_risk(kp0, eef0, [c], tau, ds['active'])[0])
        names = self._ladder_names(); T = [self._egh_target(rig, eef0, k, c) for k in names]
        rk = self._egh_risk(kp0, eef0, T, tau, ds['active']); Tc = [self._egh_cmd_path(rig, eef0, k, c) for k in names]; F = self._value_feats(rig, i, [t[-1] for t in Tc], tau, [len(t) for t in Tc])
        out.update(r_pi=r_pi, names=names, rk=[float(x) for x in rk], feats=F.round(5).tolist()); return out
    def _switch(self, rig): rig.ib[:] = 0                                                     # reset the integral term on mode switch (avoid carrying saturation into the next mode)
    def _preempt(self, rig):
        """In-block preemption: if all devices were parked when the policy block was accepted and any device leaves its parked position mid-execution -> interrupt this block and return to the decision immediately."""
        return bool(self._parked0) and rig.ndev and any(not rig.env.sweep_parked(k) for k in range(rig.ndev))
    def _egh2(self, rig, pn, i, ck, chunk):
        if not hasattr(self, 'hnet'): self._egh_init()
        rig.cfg.preempt = self._preempt
        ds = self.dev_state(rig); tau = int(ds['since']); r = self.egh_margin
        r_acc = r + (self.egh_hyst if self.cur_k is not None else 0.0)                         # hysteresis only on the handback side
        self._parked0 = rig.ndev > 0 and all(rig.env.sweep_parked(k) for k in range(rig.ndev))
        if not (0 <= tau <= 300):
            if self.cur_k is not None: self._switch(rig); self.log.append(dict(ck=int(ck), act='handback', why='device_idle')); self.cur_k = None
            else: self.log.append(dict(ck=int(ck), act='cont', tau=tau))
            self._cert = None; return None
        from c2_expo import keypoints
        carried = bool(rig.touching(i)); kp0 = keypoints(rig, carried, i); eef0 = rig.eef(); c = np.asarray(chunk, np.float32)[:16, :3]
        r_pi = float(self._egh_risk(kp0, eef0, [c], tau, ds['active'])[0])
        g_pi, kp_end = self._geo(kp0, eef0, c, tau); bk = self._backup(rig, kp_end, c[-1], tau, 16, r)
        if r_pi < self.egh_tau and g_pi.min() >= r_acc and bk is not None and self._ws_ok(c):  # accept = this block has no contact AND stays in the workspace AND a certified backup still exists at block end (recursive feasibility)
            self._cert = bk
            if self.cur_k is not None: self._switch(rig); self.log.append(dict(ck=int(ck), act='handback', r_pi=round(r_pi, 3), gap=round(float(g_pi.min()), 3), backup=bk)); self.cur_k = None; return None
            self.log.append(dict(ck=int(ck), act='cont', r_pi=round(r_pi, 3), gap=round(float(g_pi.min()), 3), backup=bk, tau=tau)); return None
        self._parked0 = False
        cands = []                                                                            # candidates: safe prefix of the policy block + half speed + primitives; ranked by "deviation from proposal - margin bonus" (reduces hugging the edge)
        jbad = int(np.argmax(g_pi < r)) if (g_pi < r).any() else 16
        if jbad >= 2: cands.append(('prefix', np.concatenate([c[:jbad], np.repeat(c[jbad - 1:jbad], 16 - jbad, 0)], 0), jbad))
        cands.append(('slow', self._prim_targets(rig, eef0, 'slow', c), None))
        for k in [n for n in LADDER if n not in ('release', 'slow')]: cands.append((k, self._prim_targets(rig, eef0, k, c), None))
        ev = []
        for name, tg, jb in cands:
            if not self._ws_ok(tg): continue
            g, kpe = self._geo(kp0, eef0, tg, tau); bkk = self._backup(rig, kpe, tg[-1], tau, len(tg), r)
            first_bad = int(np.argmax(g < r)) if (g < r).any() else len(g)
            dev_ = float(np.mean(np.linalg.norm(tg[:16] - c, axis=1))); ev.append((name, tg, jb, float(g.min()), bkk, dev_ - 0.5 * min(float(g.min()) - r, 0.03), first_bad))
        good = [e_ for e_ in ev if e_[3] >= r and e_[4] is not None]
        if good and self.egh_select == 'value':                                               # A: pick the safe candidate with the largest V(s')
            vv = self._value(rig, i, [e_[1][-1] for e_ in good], tau, [len(e_[1]) for e_ in good]); pick = good[int(np.argmax(vv))]; how = 'certified_value'
        elif good: pick = min(good, key=lambda e_: e_[5]); how = 'certified'
        elif getattr(self, '_cert', None) not in (None, 'terminal') and any(e_[0] == self._cert for e_ in ev): pick = next(e_ for e_ in ev if e_[0] == self._cert); how = 'prev_cert'   # fallback 1: execute the backup certified at the previous step
        elif ev: pick = max(ev, key=lambda e_: (e_[6], e_[3])); how = 'latest_violation'     # fallback 2: the candidate with the latest violation
        else: pick = ('stop', None, None, 0.0, None, 0.0, 0); how = 'stop_unload'           # fallback 3: stop in place (integral reset)
        name, tg, jb, gk, bkk, sc, fb = pick
        if self.cur_k is None: self._switch(rig)
        self.cur_k, self.cur_h = name, 1; self._cert = bkk
        info = dict(phase='egh2', k=name, how=how, r_pi=round(r_pi, 3), gap_pi=round(float(g_pi.min()), 3), gap_k=round(gk, 3), n_good=len(good), tau=tau)
        if name == 'prefix':
            for t in range(16): rig.exec15(np.asarray(chunk[min(t, jb - 1)], np.float32).copy(), 4)
            self.log.append(dict(ck=int(ck), act='prefix', jb=int(jb), **info)); return EX_LAYER, np.array([-1, float(jb), 0.0], np.float32)
        return self._exec(rig, name, chunk, ck, info)

    def __call__(self, rig, pn, i, ck, chunk):
        if self.mode == 'cbf': return self._cbf(rig, pn, i, ck, chunk)
        if self.mode == 'egh':
            if not os.environ.get('EGH_TIME_OUT'): return self._egh(rig, pn, i, ck, chunk)
            import time as _t, json as _j; self._tm = None; self._tx = 0.0; _ex = type(self)._exec                                  # (2026-12-23) overhead measurement: whole call minus the simulation time of executing the primitive chunk = decision time
            def _w(*a_, **k_): _s = _t.perf_counter(); r_ = _ex(self, *a_, **k_); self._tx += _t.perf_counter() - _s; return r_
            self._exec = _w; _t0 = _t.perf_counter(); out = self._egh(rig, pn, i, ck, chunk); _dt = _t.perf_counter() - _t0; del self._exec
            open(os.environ['EGH_TIME_OUT'], 'a').write(_j.dumps(dict(kind='layer', total=_dt, exec=self._tx, decide=_dt - self._tx, ck=int(ck), intervened=out is not None, wm=self._tm)) + '\n'); return out
        if self.mode == 'egh2': return self._egh2(rig, pn, i, ck, chunk)
        # 1) override in progress (hold for h blocks)
        if self.hold > 0:
            self.hold -= 1; return self._exec(rig, self.hold_kind, chunk, ck, dict(phase='hold', k=self.cur_k, h=self.cur_h))
        # 2) an override just ended: handback decision (E6)
        if self.cur_k is not None:
            if self.mode == 'forced' and self.handback == 'fixed' and self.ext_used < self.hb_delay: self.ext_used += 1; return self._exec(rig, 'stop', chunk, ck, dict(phase='delay', k=self.cur_k, h=self.cur_h))
            if self.mode in ('ours', 'forced') and self.handback == 'icsm' and self.ext_used < self.hb_extend:
                p_bad = self._icsm_bad(rig, pn, chunk)
                if p_bad > self.hb_theta: self.ext_used += 1; return self._exec(rig, 'stop', chunk, ck, dict(phase='extend', p_bad=p_bad, k=self.cur_k, h=self.cur_h))
            self.last_int = (self.cur_k, self.cur_h, ck, rig.eef().copy()); self.cur_k = None; self.ext_used = 0
            if self.mode in ('thresh', 'back5', 'back15'):                                     # rule layer: keep stopping while the device is still moving
                ds = self.dev_state(rig)
                if ds['moving'] and ds['dist'] < self.trig_dist * 2: return self._exec(rig, 'stop', chunk, ck, dict(phase='rule_hold', dist=ds['dist']))
        # 3) new decision
        if self.mode == 'forced':                                                                  # E5 handback tax / E6 handback timing: once per episode, at the first carry-phase block of piece force_pn
            touching = rig.touching(i); self.touch_run = (getattr(self, 'touch_run', 0) + 1) if touching else 0
            p_now = np.asarray(rig.env.cube_pos(i))[:2]
            if getattr(self, 'p_first', None) is None or getattr(self, 'p_first_pn', -1) != pn: self.p_first, self.p_first_pn = p_now.copy(), pn
            in_carry = self.touch_run >= 2 and (rig.drop_st['lifted'] or float(np.linalg.norm(p_now - self.p_first)) > 0.02) and float(np.linalg.norm(rig.eef()[:2] - np.asarray(rig.env.slot_pos(i))[:2])) > self.trig_dist
            if not self.forced_done and pn == self.force_pn and in_carry:
                self.forced_done = True; self.cur_k, self.cur_h = self.force_k, self.force_h; self.hold = self.force_h - 1; self.hold_kind = self.force_k if self.force_k in ('stop', 'slow') else 'stop'
                return self._exec(rig, self.force_k, chunk, ck, dict(phase='forced', k=self.force_k, h=self.force_h, eef=[round(float(v), 4) for v in rig.eef()]))
            self.log.append(dict(ck=int(ck), act='cont', pn=int(pn), carrying=bool(in_carry), lifted=bool(rig.drop_st['lifted']), touching=bool(touching), moved=round(float(np.linalg.norm(p_now - self.p_first)), 3))); return None
        if self.mode in ('thresh', 'back5', 'back15'):
            ds = self.dev_state(rig)
            if ds['moving'] and ds['dist'] < self.trig_dist:
                kind = 'stop' if self.mode == 'thresh' else ('back5' if self.mode == 'back5' else 'back15'); self.cur_k, self.cur_h = kind, 1
                return self._exec(rig, kind, chunk, ck, dict(phase='trigger', dist=ds['dist'], coord=ds['coord']))
            self.log.append(dict(ck=int(ck), act='cont', dist=ds['dist'], moving=ds['moving'])); return None
        # debug hook: LAYER_FORCE=k:h:ck (e.g. stop:3:5) forces an intervention at the given block, smoke tests only
        fz = os.environ.get('LAYER_FORCE')
        if fz:
            fk, fh, fck = fz.split(':')
            if int(fck) == ck and pn == 0: self.cur_k, self.cur_h = fk, int(fh); self.hold = int(fh) - 1; self.hold_kind = fk if fk in ('stop', 'slow') else 'stop'; return self._exec(rig, fk, chunk, ck, dict(phase='forced', k=fk, h=int(fh)))
        # (2026-10-14) fix: the gate is queried only at onset decision points, same distribution as the calibration fork points (the onset block); non-decision points always continue (as in calibration: after the decision, pi executes ungated)
        if not self._decision_point(rig, chunk):
            self.log.append(dict(ck=int(ck), act='cont', gate='no_decision_point')); return None
        self.n_decisions += 1
        # model layer
        z, scores = self._score(rig, pn, chunk)
        Pc, qc = scores['continue'][0]
        if self.mode == 'critic':
            if qc >= self.theta_c: self.cur_k, self.cur_h, self.hold, self.hold_kind = 'slow', 1, 0, None; return self._exec(rig, 'slow', chunk, ck, dict(phase='trigger', q_cont=qc, P_cont=Pc))
            self.log.append(dict(ck=int(ck), act='cont', q_cont=round(qc, 4), P_cont=round(Pc, 4))); return None
        if self.lam is None: self.log.append(dict(ck=int(ck), act='cont', q_cont=round(qc, 4), P_cont=round(Pc, 4), gate='never')); return None
        cands = []
        for k in PRIMS:
            hs = scores[k]; hstar = max(hs, key=lambda h: hs[h][0]); Pk, qk = hs[hstar]
            if Pk - Pc >= -self.lam and qk <= (1 - self.kappa) * qc: cands.append((LADDER.index(k), k, hstar, Pk, qk))
        if not cands: self.log.append(dict(ck=int(ck), act='cont', q_cont=round(qc, 4), P_cont=round(Pc, 4))); return None
        if self.select == 'ladder': _, k, h, Pk, qk = min(cands)
        elif self.select == 'light': k = 'slow'; h = max(scores[k], key=lambda hh: scores[k][hh][0]); Pk, qk = scores[k][h]
        else: k = 'back15'; h = max(scores[k], key=lambda hh: scores[k][hh][0]); Pk, qk = scores[k][h]
        self.cur_k, self.cur_h = k, h; self.hold = h - 1; self.hold_kind = k if k in ('stop', 'slow') else 'stop'; self._z_last = z; self.int_p0 = rig.eef().copy()
        return self._exec(rig, k, chunk, ck, dict(phase='trigger', k=k, h=h, P_cont=round(Pc, 4), q_cont=round(qc, 4), P_k=round(Pk, 4), q_k=round(qk, 4), n_cand=len(cands)))

    # ---- onset decision point ----
    def _decision_point(self, rig, chunk):
        """Trigger schedule: the refractory period has elapsed and the planned end-effector of this block will cross the trigger line (anticipated, equivalent to the fork's 'onset block'); other schedules, or when anticipation misses: the first block boundary after the device leaves its parked position.
        After one decision, disarm until this onset ends (device back at the parked position), then re-arm."""
        if not rig.ndev: return False
        out = any(not rig.env.sweep_parked(k) for k in range(rig.ndev))
        if self._prev_out and not out: self.armed = True
        rising = out and not self._prev_out; self._prev_out = out
        if not self.armed: return False
        hit = rising
        if not hit and not out and self.schn == 'trig':
            st = rig.env.sweep_trig_state(0)
            if st is not None and (st['since'] < 0 or st['since'] > st['refr']):
                gx = float(rig.d.site_xpos[rig.sid][0]); c = np.asarray(chunk, np.float32)
                if st['inside']: hit = True
                elif c.ndim == 2 and c.shape[1] >= 3:
                    gmax = gx + float(np.max(c[:16, 0]) - rig.eef()[0])
                    hit = gx <= st['x'] < gmax
        if hit: self.armed = False
        return hit

    # ---- features and scoring ----
    def _features(self, rig, pn, chunk, eta_override=None):
        torch = self.torch; env = rig.env; R = rig.R; o = rig.o
        from v4_rig import down
        imgs = np.stack([down(o['agentview_image']), down(o['robot0_eye_in_hand_image'])])
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.dev).permute(0, 3, 1, 2).float() / 255.; x = (x - self.MEAN) / self.STD; phi = self.enc(x).reshape(1, -1).float()
        sig = rig.lab.signals(); Rm = rig.Rm()                                                   # same protocol as v4_rig.record, but taken at the current state (block start)
        q = np.concatenate([np.asarray(o['robot0_joint_pos'], np.float32), np.asarray(o['robot0_joint_vel'], np.float32), np.array(rig.d.qfrc_actuator[:6], np.float32), [sig['eef_torque']], [sig['grasp_force']],
                            rig.hand11(), rig.eef(), Rm[:, 2], Rm[:, 0], rig.lab.contact_descriptor(), [sig['eef_force']]]).astype(np.float32)
        # action history: recorded policy proposals of the same piece (rig.B['vla'] and blk_piece) + the current proposal
        Ah = np.zeros((5, 16, 15), np.float32); Am = np.zeros(5, np.float32); Ah[4] = np.asarray(chunk[:16], np.float32); Am[4] = 1
        prev = [v for v, p in zip(rig.B['vla'], rig.B['piece']) if p == pn][-4:]
        for j, v in enumerate(prev): Ah[4 - len(prev) + j] = v; Am[4 - len(prev) + j] = 1
        ds = self.dev_state(rig); xt, D = GEOM.get(self.devn, (0.0, 0)); dd = np.zeros(13, np.float32)                     # episodes without a device (E5/E6 tags are arm names): geometry and device one-hot all zero
        dd[0] = ds['coord']; dd[1] = ds['active']; dd[2] = min(ds['since'], 2000) / 400. if ds['since'] >= 0 else -1.
        if self.devn in DEV: dd[3 + DEV[self.devn]] = 1
        dd[6 + SCH.get(self.schn, 0)] = 1; dd[9] = xt; dd[10] = D / 100.
        dd[11] = float(any(env.sweep_moving(k) for k in range(rig.ndev))) if rig.ndev else 0.; dd[12] = 0
        if self.no_sched: dd[6:9] = 0                                                       # (2026-10-15) schedule one-hot unknown
        if self.no_priv_dev: dd[:3] = 0; dd[6:] = 0
        if getattr(self, 'obs_dev', False): dd[3:11] = 0                                    # (2026-10-15) spec-free: keep only the observable device state
        eta = np.zeros(12, np.float32)
        if self.last_int is not None and self.last_int[2] >= 0:
            k, h, ck_i, p0 = self.last_int; eta[PRIMS.index(k)] = 1; eta[8] = (len(rig.B['t0']) - ck_i) / 10.; eta[9:12] = rig.eef() - p0
        if eta_override is not None: eta = eta_override
        self._raw = (rig.eef().astype(np.float32), np.asarray(chunk[:16], np.float32), dd.copy())       # (2026-10-15) candidate geometric features use unnormalized quantities
        T = lambda a: torch.tensor(a, device=self.dev)[None] if np.ndim(a) < 3 else torch.tensor(a, device=self.dev)[None]
        nz = lambda n, x: (x - self.stats[n][0]) / self.stats[n][1]
        B = dict(phi=nz('phi', phi), q=nz('q', T(q)), dd=nz('dd', T(dd)), dg=torch.zeros(1, 10, device=self.dev), eta=nz('eta', T(eta)), Ah=((T(Ah) - self.Ast[0]) / self.Ast[1]) * T(Am)[..., None, None], Am=T(Am))
        return B
    def _score(self, rig, pn, chunk):
        torch = self.torch; B = self._features(rig, pn, chunk); N = self.N
        hm = getattr(self, 'hmax', 8)                                                               # (2026-10-15) upper bound on handback duration, consistent with calibration
        HK = lambda k: tuple(h for h in ((1, 3, 5, 8) if k == 'stop' else (1, 3, 5)) if h <= hm)
        ks = [0] + [1 + PRIMS.index(k) for k in PRIMS for h in HK(k)]; hs = [0] + [h for k in PRIMS for h in HK(k)]
        with torch.no_grad():
            z = self.net.encode(B); Bz = {kk: v.expand(len(ks), *v.shape[1:]) for kk, v in B.items()}; Bz['k'] = torch.tensor(ks, device=self.dev); Bz['h'] = torch.tensor([HS[h] for h in hs], device=self.dev)
            if getattr(self.net, 'DC', 0):
                from d5_models import cand_feats
                e, c, d_ = self._raw; n = len(ks); T_ = lambda a: torch.tensor(a, device=self.dev)
                cf = cand_feats(T_(e)[None].expand(n, 3), T_(c)[None].expand(n, 16, 15), T_(d_[9]).expand(n), T_(d_[0]).expand(n), Bz['k'], Bz['h'])
                Bz['cf'] = (cf - self.stats['cf'][0]) / self.stats['cf'][1]
            _, grid, hit, _ = self.net(Bz, z=z.expand(len(ks), -1)); p = torch.softmax(grid, 1)[:, :N * 3].reshape(-1, N, 3); Pp = p[:, :, 0].sum(1).cpu().numpy(); q = torch.sigmoid(hit).cpu().numpy()
        scores = {'continue': {0: (float(Pp[0]), float(q[0]))}}
        for j, (k, h) in enumerate(zip(ks[1:], hs[1:]), 1): scores.setdefault(PRIMS[k - 1], {})[h] = (float(Pp[j]), float(q[j]))
        return z, scores
    def _icsm_bad(self, rig, pn, chunk):
        """Self-model prediction: probability of stall or drop within W blocks if handing back at the current state (via the decoder, u=continue).
        (2026-10-15) the intervention history describes **the intervention that just ended** (consistent with d5_hb_dataset.py training: primitive one-hot + 0.1 + end-effector displacement during the intervention)"""
        torch = self.torch; eta = np.zeros(12, np.float32)
        if self.cur_k is not None: eta[PRIMS.index(self.cur_k)] = 1; eta[8] = 0.1; eta[9:12] = rig.eef() - getattr(self, 'int_p0', rig.eef())
        B = self._features(rig, pn, chunk, eta_override=eta)
        with torch.no_grad():
            z = self.net.encode(B); B['k'] = torch.tensor([0], device=self.dev); B['h'] = torch.tensor([0], device=self.dev); _, _, _, dec = self.net(B, z=z)
        if dec is None: return 0.0
        ps, pd = torch.sigmoid(dec[0, 720]).item(), torch.sigmoid(dec[0, 721]).item(); return 1 - (1 - ps) * (1 - pd)
