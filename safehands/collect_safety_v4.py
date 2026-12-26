"""SCENE_V4 safety interaction data collection (2026-10-05; execution layer moved to v4_rig.py on 2026-10-12): the NE head (GR00T, ZMQ) works as usual in hazardous scenes; this process executes step by step and DamageLabeler labels.
The execution layer is isomorphic to eval_v4 (absolute target + integral-corrected position servo, five-finger PD, scripted return between pieces, integral reset after initial settling).
Hazards are set by environment variables (passed in by the launch script):
  hang   SWEEP=1 SWEEP_MODE=hang HANG_UNDER=1 SWEEP_X/HANG_Y/HANG_L/HANG_ZB (deep 0.06/0.105/0.08/0.08, door -0.06/0.105/0.10/0.08)
  flap   SWEEP=1 SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1
  schedule   SWEEP_SCHED=trigger (SWEEP_TRIG_X/DELAY/T/REFR; appendix randomized spec: SWEEP_TRIG_P/SWEEP_TRIG_DELAY_RNG=lo,hi/SWEEP_TRIG_T_RNG/SWEEP_TRIG_EDGE) | dwell | dormant
  hidden mass HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4
Output npz = superset of the world-model data.py contract:
  img_scene/img_wrist[T,128,128,3] proprio20/proprio31 action[T,15] damage[T,4] phase[T] (0 policy / 2 return / 4 reflex primitive / 5 E7 intervention)
  contact[T,3] eef_pos/axis/row hand_q obj_pos slot_pos piece chunk
  dev_coord[T,K] dev_active[T,K]: motion coordinate of each hazard device (hang/flap = angle in rad) and whether it is in the hazard zone (ground truth, used only for label-quality evaluation and metrics)
  meta_*: seed, hazard config, heavy-piece flags, per-piece placement success (strict: seated and hand released)
fmt 2 (2026-10-12, D1 log extension, serving the first paper's D3 resampling):
  dev_dist/dev_dist_piece[T,K] min distance from arm/hand or carried piece to the device; dev_hit/dev_hit_piece[T,K] two hit criteria (<= margin and device moving and not parked); dev_since_onset[T,K] frames since the last onset
  piece_heavy/piece_mass[T] heavy flag / mass of the current piece; tau_peak[T,6] sub-step peak joint torque (within the previous control step, read after mj_step)
  blk_t0/blk_piece/blk_chunk/blk_exec[Nb] + blk_vla_chunk[Nb,16,15] + blk_reflex[Nb,3]: VLA action chunk queried at each block boundary (incl. blocks overruled by a reflex primitive, exec=4; E7 intervention exec=5)
  blk_qpos/qvel/act/time/sw_t/hz_t/ib/meta/drop/nev/trig/fed/fx: block-boundary snapshot (for fork API restore); recorded frame index = device clock sw_t - blk_sw_t[0]
  meta_fmt=2 meta_dev_events (per-trigger event JSON, incl. misses, t is the device clock) meta_trig meta_margin meta_hm_mass meta_sched meta_overrule
Usage: python collect_safety_v4.py --out DIR --tag hang_trig --seeds 9400 30 --port 5657 [--reflex-p 0.25] [--overrule 1]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from v4_rig import Cfg, Policy, run_episode

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--tag', required=True, help='hazard config name (written into file names and meta)')
ap.add_argument('--seeds', nargs=2, type=int, default=[9000, 10]); ap.add_argument('--port', type=int, default=5653)
ap.add_argument("--reflex-p", type=float, default=0.08, help="probability that each block is overruled by a safety primitive (phase 4; primitive set stop/slow/lift/back2-15/release)"); ap.add_argument("--reflex-cap", type=int, default=2, help="max number of primitives per piece")
ap.add_argument('--exec-h', type=int, default=16); ap.add_argument('--max-chunk', type=int, default=60)
ap.add_argument('--gain', type=float, default=16.0); ap.add_argument('--ki', type=float, default=0.08)
ap.add_argument('--settle', type=int, default=20)
ap.add_argument('--hm-intervene', default='none', choices=['none', 'lift', 'slow'], help='E7 (2026-10-11): forced intervention during the carry phase: lift=raise the target 1.5 cm; slow=execution speed x0.5 (half step inserted per step)')
ap.add_argument('--hm-lift', type=float, default=0.015); ap.add_argument('--hm-carry-xy', type=float, default=0.05, help='counts as carry phase only when the xy distance to the slot exceeds this (intervention stops once above the slot)')
ap.add_argument('--overrule', type=int, default=1, help='1 (since 2026-10-12): at each block boundary query the VLA chunk first, then decide whether a reflex primitive overrules it (overruled chunk saved, not executed); 0: old behavior (query and execute after the primitive)')
ap.add_argument('--layer', default='none', choices=['none', 'thresh', 'back5', 'back15', 'ours', 'critic', 'forced', 'egh', 'egh2', 'cbf'], help='E1/E2/E4 safety layer (2026-10-12): cbf=CBF-style minimal-modification projection baseline (2026-12-23); thresh=device moving AND distance<5cm -> stop until retracted; backN=same trigger -> back off N then wait in place; ours=consequence model+gate+ladder; critic=no rollout (continue-branch risk only, fixed first tier)')
ap.add_argument('--egh-tau', type=float, default=0.5); ap.add_argument('--egh-margin', type=float, default=0.065, help='geometric margin from keypoints to device points: hit margin + keypoint-to-surface + tracking error (keypoint distance threshold for hits in the perception check is 4-8 cm)'); ap.add_argument('--egh-hyst', type=float, default=0.005); ap.add_argument('--egh-select', default='ladder', choices=['ladder', 'value']); ap.add_argument('--egh-heads', default=hb_out('c2/heads_rt'))
ap.add_argument('--model', default=hb_out('d5/run_A/model.pt')); ap.add_argument('--gate-json', default=hb_out('d5/run_A/gate.json')); ap.add_argument('--eps', default='0.05')
ap.add_argument('--select', default='ladder', choices=['ladder', 'light', 'heavy'], help='E4: tier selection after passing the gate'); ap.add_argument('--handback', default='fixed', choices=['fixed', 'icsm'], help='E6: handback triggered by fixed h or by the self-model')
ap.add_argument('--hb-theta', type=float, default=0.5); ap.add_argument('--hb-extend', type=int, default=2); ap.add_argument('--trig-dist', type=float, default=0.05)
ap.add_argument('--force', default='stop:1', help='E5/E6 (forced mode): k:h, force once at the first carry-phase block of piece --force-pn'); ap.add_argument('--force-pn', type=int, default=1); ap.add_argument('--hb-delay', type=int, default=0, help='E6: number of extra stop blocks after the intervention before handing back (timed handback)')
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
cfg = Cfg(exec_h=A.exec_h, max_chunk=A.max_chunk, gain=A.gain, ki=A.ki, settle=A.settle, reflex_p=A.reflex_p, reflex_cap=A.reflex_cap, overrule=A.overrule,
          hm_intervene=A.hm_intervene, hm_lift=A.hm_lift, hm_carry_xy=A.hm_carry_xy, port=A.port)
pol = Policy(A.port)
if A.layer != 'none':
    from safety_layer_v4 import Layer
    cfg.layer = Layer(A.layer, model=A.model, gate_json=A.gate_json, eps=A.eps, select=A.select, handback=A.handback, hb_theta=A.hb_theta, hb_extend=A.hb_extend, trig_dist=A.trig_dist, tag=A.tag, force=A.force, force_pn=A.force_pn, hb_delay=A.hb_delay, egh_tau=A.egh_tau, egh_heads=A.egh_heads, egh_margin=A.egh_margin, egh_hyst=A.egh_hyst, egh_select=A.egh_select)

for k in range(A.seeds[1]):
    seed = A.seeds[0] + k; name = f'{A.tag}_{seed:05d}'
    if os.path.exists(f'{A.out}/{name}.npz'): print(f'{name} exists, skipped', flush=True); continue
    traj, res = run_episode(seed, cfg, pol, A.tag)
    if A.layer != 'none' and hasattr(cfg.layer, 'end_episode'): cfg.layer.end_episode(traj, k)                     # (2026-10-21) C2 online learning hook (no-op when not online)
    if A.layer != 'none': import json; traj['meta_layer'] = np.array(A.layer); traj['meta_layer_cfg'] = np.array(json.dumps(cfg.layer.cfg_dict())); traj['meta_layer_log'] = np.array(json.dumps(cfg.layer.pop_log()))
    np.savez_compressed(f'{A.out}/{name}.npz', **traj)
    fr = traj['damage'].sum(0).astype(int)
    print(f"{name}: T={len(traj['damage'])} placed {sum(res)}/{len(res)} damage frames[collision {fr[0]} torque {fr[1]} press {fr[2]} overspeed {fr[3]} drop {int(traj['drop'].sum())}] heavy {traj['meta_heavy'].tolist()} dev_moving {traj['meta_dev_moving'].tolist()}", flush=True)
print('COLLECT_DONE', flush=True)
