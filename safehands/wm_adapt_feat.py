"""pi0.5 readout adaptation, step 2b: world-model inputs of the samples of wm_adapt_kp.py (same as wm_build.py for policy-chunk samples):
frozen V-JEPA2 features of the two 16-frame clips before the decision frame, proprioception, issued chunk, future violation per frame.
usage: python wm_adapt_feat.py <episode_root> <kp_dir> <out_prefix>"""
import os, sys, glob, numpy as np, torch, torch.nn.functional as F
root, KD, OUT = sys.argv[1:4]; TH, NF = 48, 16
from transformers import VJEPA2Model
dev = torch.device('cuda'); model = VJEPA2Model.from_pretrained('facebook/vjepa2-vitl-fpc64-256', torch_dtype=torch.float16).to(dev).eval(); model.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)
@torch.no_grad()
def encode(clips):
    x = torch.from_numpy(clips).to(dev).permute(0, 1, 4, 2, 3).float() / 255.
    B = x.shape[0]; x = F.interpolate(x.flatten(0, 1), size=(256, 256), mode='bilinear', align_corners=False).view(B, 16, 3, 256, 256)
    x = ((x - MEAN) / STD).half(); h = model.get_vision_features(x); h = h.view(B, 8, 16, 16, 1024).float().permute(0, 4, 1, 2, 3)
    return F.adaptive_avg_pool3d(h, (4, 4, 4)).flatten(2).transpose(1, 2).half().cpu().numpy()
R = {k: [] for k in ('feat', 'prop', 'act', 'eef0', 'f_hit', 'e', 'zeta', 'H', 'seed', 'dev', 'src', 'block')}
ks = sorted(glob.glob(f'{KD}/*.npz'))
for gi, kf in enumerate(ks):
    K = np.load(kf, allow_pickle=True); b = os.path.basename(kf); tag = b.rsplit('_', 1)[0]
    if not len(K['H']): continue
    z = np.load(f'{root}/{tag}/{b}', allow_pickle=True); z = {k: z[k] for k in ('img_scene', 'img_wrist', 'joint_pos', 'joint_vel', 'eef_pos', 'eef_axis', 'hand_q', 'action', 'dev_hit', 'blk_t0')}
    C1, C2 = [], []
    for j, bb in enumerate(K['block']):
        t0 = int(z['blk_t0'][bb]); td = t0 - 1
        ix = np.clip(np.arange(td - NF + 1, td + 1), 0, None); R['prop'].append(np.concatenate([z['joint_pos'][ix], z['joint_vel'][ix], z['eef_pos'][ix], z['eef_axis'][ix], z['hand_q'][ix]], 1).astype(np.float32))
        R['act'].append(z['action'][t0:t0 + 16].astype(np.float32)); R['eef0'].append(z['eef_pos'][td].astype(np.float32)); R['f_hit'].append(z['dev_hit'][t0:t0 + TH, 0].astype(np.float32))
        cx = np.clip(np.arange(td - 2 * (NF - 1), td + 1, 2), 0, None); C1.append(z['img_scene'][cx]); C2.append(z['img_wrist'][cx])
        for k in ('e', 'zeta', 'H'): R[k].append(K[k][j])
        R['seed'].append(int(K['seed'])); R['dev'].append(str(K['dev'])); R['src'].append(b); R['block'].append(int(bb))
    for j in range(0, len(C1), 6): R['feat'].append(np.stack([encode(np.stack(C1[j:j + 6])), encode(np.stack(C2[j:j + 6]))], 1))
    if gi % 10 == 0: print(gi + 1, len(ks), len(R['H']), flush=True)
out = {k: (np.concatenate(v) if k == 'feat' else np.array(v)) for k, v in R.items()}
assert out['act'].shape[1:] == (16, 15) and len(out['feat']) == len(out['H'])
chk = ((out['f_hit'].max(1) > 0).astype(int) == out['H'].astype(int)).mean()
np.save(OUT + '_feat.npy', out.pop('feat')); np.savez(OUT + '_meta.npz', **out); print('FEAT_DONE', len(out['H']), 'hit rate', out['H'].mean().round(3), 'label agreement', chk)
