"""Offline self-check (2026-11-17): runs a checkpoint on the real-robot LeRobot dataset, compares the predicted action chunk with the ground truth and with the naive "hold the current pose" baseline.
Usage: cd $GROOT_DIR && HF_HUB_OFFLINE=1 python $REAL_DIR/offline_check_real.py --model $GROOT_RUNS/<run>/checkpoint-2000 --data $OUT/lerobot/<dataset> [--trajs 0 30 60] [--steps 48]"""
import argparse, warnings, numpy as np, torch
warnings.simplefilter('ignore')
from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import Gr00tPolicy
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--data', required=True); ap.add_argument('--trajs', type=int, nargs='*', default=[0, 30, 60]); ap.add_argument('--steps', type=int, default=48); ap.add_argument('--backend', default='torchcodec')
a = ap.parse_args()
dc = load_data_config('piper_revo2_abs6')
pol = Gr00tPolicy(model_path=a.model, modality_config=dc.modality_config(), modality_transform=dc.transform(), embodiment_tag='new_embodiment', denoising_steps=4, device='cuda')
ds = LeRobotSingleDataset(dataset_path=a.data, modality_configs=pol.get_modality_config(), video_backend=a.backend, video_backend_kwargs=None, transforms=None, embodiment_tag='new_embodiment')
print('trajectories', len(ds.trajectory_lengths) if hasattr(ds, 'trajectory_lengths') else '?', flush=True)
H = 16; errs_p, errs_h, base_p, errs_hand, base_hand = [], [], [], [], []
for ti in a.trajs:
    T = int(ds.trajectory_lengths[ti]) if hasattr(ds, 'trajectory_lengths') else a.steps
    for s in range(0, min(a.steps, T - H - 1), H):
        dp = ds.get_step_data(ti, s); act = pol.get_action(dp)
        arm = np.asarray(act['action.arm']); hand = np.asarray(act['action.hand'])          # (16,9), (16,6)
        gt_arm = np.stack([ds.get_step_data(ti, s + j)['action.arm'][0] for j in range(H)]); gt_hand = np.stack([ds.get_step_data(ti, s + j)['action.hand'][0] for j in range(H)])
        cur = dp['state.eef_pos'][0]
        errs_p.append(np.linalg.norm(arm[:, :3] - gt_arm[:, :3], axis=1)); base_p.append(np.linalg.norm(cur[None] - gt_arm[:, :3], axis=1))
        errs_h.append(np.linalg.norm(arm[:, 3:9] - gt_arm[:, 3:9], axis=1)); errs_hand.append(np.abs(hand - gt_hand).mean(1)); base_hand.append(np.abs(dp['state.hand'][0][[1, 3, 5, 7, 9]][None] - gt_hand[:, 1:]).mean(1))   # 6-D action.hand = meta + five fingers; the baseline compares the five fingers only
    print(f'traj {ti}: len {T}', flush=True)
E = np.array(errs_p); B = np.array(base_p); EH = np.array(errs_h); HD = np.array(errs_hand); HB = np.array(base_hand)
print(f'xyz error (m) prediction mean {E.mean():.4f}  step1 {E[:, 0].mean():.4f}  step16 {E[:, -1].mean():.4f} | hold baseline mean {B.mean():.4f} step16 {B[:, -1].mean():.4f}')
print(f'axis/row 6-D L2 error mean {EH.mean():.4f}; hand 5-D MAE prediction {HD.mean():.4f} vs hold baseline {HB.mean():.4f}')
