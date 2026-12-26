"""Open-loop check (run inside the openpi venv: python openloop_check.py <checkpoint_dir> <n_frames>): feed demonstration frames to the fine-tuned pi0.5 and compare the predicted chunk with the demonstrated one."""
import os, sys, json, numpy as np
from openpi.training import config as _config
from openpi.policies import policy_config
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
cfg = _config.get_config('pi05_piper_lora'); pol = policy_config.create_trained_policy(cfg, sys.argv[1]); N = int(sys.argv[2])
ds = LeRobotDataset('local/piper_cavity_v7', delta_timestamps={'action': [t / 20 for t in range(16)]})
rng = np.random.default_rng(0); idx = np.sort(rng.choice(len(ds), N, replace=False)); R = []
for n, i in enumerate(idx):
    it = ds[int(i)]; st = it['observation.state'].numpy().astype(np.float32); gt = it['action'].numpy().astype(np.float32)
    if 'action_is_pad' in it and bool(it['action_is_pad'].any()): continue
    obs = {'observation/image': it['observation.images.agentview'].numpy(), 'observation/wrist_image': it['observation.images.wrist'].numpy(), 'observation/state': st, 'prompt': it['task']}
    pr = np.asarray(pol.infer(obs, noise=np.random.default_rng(int(i)).standard_normal((cfg.model.action_horizon, cfg.model.action_dim)).astype(np.float32))['actions'], np.float32)[:16]
    f = lambda a: (np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1).mean(), np.linalg.norm(a[0, :3] - st[:3]), np.linalg.norm(a[-1, :3] - st[:3]))
    R.append((*f(gt), *f(pr), np.linalg.norm(pr[:, :3] - gt[:, :3], axis=1).mean(), np.abs(pr[:, 9:] - gt[:, 9:]).mean()))
    if n % 50 == 0: print(n, flush=True)
R = np.array(R); np.save(os.path.join(os.environ.get('SAFEHANDS_OUT', '.'), 'vla2_pi05', 'openloop_ck.npy'), R); q = lambda x: (np.percentile(x, [25, 50, 75]) * 1000).round(2).tolist()
print('n', len(R)); mv = R[:, 0] > 0.001
for nm, m in (('all', np.ones(len(R), bool)), ('demo moving (>1mm/step)', mv), ('demo still', ~mv)):
    print(nm, int(m.sum()), '| step mm demo', q(R[m, 0]), 'pred', q(R[m, 3]), '| lead mm demo', q(R[m, 1]), 'pred', q(R[m, 4]), '| 16-step travel mm demo', q(R[m, 2]), 'pred', q(R[m, 5]), '| pos err mm', q(R[m, 6]))
print('ratio pred/demo of 16-step travel on moving frames: median', np.median(R[mv, 5] / R[mv, 2]).round(3))
