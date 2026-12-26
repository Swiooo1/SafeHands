"""(2026-10-30) World-model backbone re-test (pre-registered protocol of 2026-10-30), step 1:
for every sample of the current hazard-head dataset dataset_rt400f_clip, collect the world-model inputs available at deployment and cache frozen V-JEPA2 video features.
  Policy-chunk samples: source episode $OUT/d3_resample/<tag>/<src>; primitive samples: decision state from $OUT/c1_fix5/egh_nscl/<tag>/<src>, future from the fork $OUT/c1_forkB/<tag>/fk_*.
  Video = 16 frames taken every other frame from the 32 frames before the decision frame td=t0-1 (cabinet + wrist cameras); features keep 4 temporal segments x 4x4 spatial grid (64 tokens per camera).
Run wm_render_prim.py first. Usage: python wm_build.py [--out $OUT/wm_retest]"""
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
import os, sys, glob, json, argparse, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--data', default=hb_out('c2/dataset_rt400f_clip.npz')); ap.add_argument('--out', default=hb_out('wm_retest'))
ap.add_argument('--batch', type=int, default=6); A = ap.parse_args()
D = np.load(A.data, allow_pickle=True); N = len(D['H']); src = D['src'].astype(str); blk = D['block']; U = D['u'].astype(str); kind = D['kind']
os.makedirs(A.out, exist_ok=True); TH, NF, NA = 48, 16, 32
fp = f'{A.out}/feat.npy'
feat = np.lib.format.open_memmap(fp, mode='r+' if os.path.exists(fp) else 'w+', dtype=np.float16, shape=(N, 2, 64, 1024))
mp = f'{A.out}/meta_partial.npz'
M = dict(np.load(mp)) if os.path.exists(mp) else dict(done=np.zeros(N, bool), prop=np.zeros((N, NF, 29), np.float32), act=np.zeros((N, NA, 15), np.float32), amask=np.zeros((N, NA), np.float32),
        f_eef=np.zeros((N, TH, 3), np.float32), f_coord=np.zeros((N, TH), np.float32), f_dist=np.zeros((N, TH), np.float32), f_hit=np.zeros((N, TH), np.float32), eef0=np.zeros((N, 3), np.float32))
from transformers import VJEPA2Model
dev = torch.device('cuda'); model = VJEPA2Model.from_pretrained('facebook/vjepa2-vitl-fpc64-256', torch_dtype=torch.float16).to(dev).eval(); model.requires_grad_(False)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)
@torch.no_grad()
def encode(clips):                                                                           # clips uint8 [B,16,128,128,3] -> [B,64,1024]
    x = torch.from_numpy(clips).to(dev).permute(0, 1, 4, 2, 3).float() / 255.
    B = x.shape[0]; x = F.interpolate(x.flatten(0, 1), size=(256, 256), mode='bilinear', align_corners=False).view(B, 16, 3, 256, 256)
    x = ((x - MEAN) / STD).half(); h = model.get_vision_features(x)                         # [B, 8*16*16, 1024], time-major order
    h = h.view(B, 8, 16, 16, 1024).float().permute(0, 4, 1, 2, 3)                           # [B,C,T,H,W]
    h = F.adaptive_avg_pool3d(h, (4, 4, 4)).flatten(2).transpose(1, 2)                       # [B,64,C]
    return h.half().cpu().numpy()
def prop(z, td):
    ix = np.clip(np.arange(td - NF + 1, td + 1), 0, None)
    return np.concatenate([z['joint_pos'][ix], z['joint_vel'][ix], z['eef_pos'][ix], z['eef_axis'][ix], z['hand_q'][ix]], 1).astype(np.float32)
def clips(z, td):
    ix = np.clip(np.arange(td - 2 * (NF - 1), td + 1, 2), 0, None)
    return z['img_scene'][ix], z['img_wrist'][ix]
def fut(R, a, i):                                                                            # R = source of the future frames, 48 frames starting at frame a
    sl = slice(a, a + TH); n = len(R['eef_pos'][sl])
    pad = lambda v: np.concatenate([v, np.repeat(v[-1:], TH - n, 0)]) if n < TH else v
    M['f_eef'][i] = pad(R['eef_pos'][sl]); M['f_coord'][i] = pad(R['dev_coord'][sl][:, 0]); M['f_dist'][i] = pad(R['dev_dist'][sl][:, 0]); M['f_hit'][i] = pad(R['dev_hit'][sl][:, 0].astype(np.float32))
groups = {}
for i in range(N):
    if M['done'][i]: continue
    tag = src[i].rsplit('_', 1)[0]
    p = hb_out(f'd3_resample/{tag}/{src[i]}') if kind[i] == 0 else hb_out(f'c1_fix5/egh_nscl/{tag}/{src[i]}')
    groups.setdefault(p, []).append(i)
print('todo samples', sum(len(v) for v in groups.values()), 'segments', len(groups), flush=True); t_start = time.time(); nd = 0; bad = 0
for gi, (p, idx) in enumerate(sorted(groups.items())):
    z = np.load(p, allow_pickle=True); z = {k: z[k] for k in ('img_scene', 'img_wrist', 'joint_pos', 'joint_vel', 'eef_pos', 'eef_axis', 'hand_q', 'action', 'dev_coord', 'dev_dist', 'dev_hit', 'blk_t0') if k in z.files}   # most primitive source episodes were recorded without images; frames come from the re-render of wm_render_prim.py
    tag = os.path.basename(p).rsplit('_', 1)[0]; seed = int(os.path.basename(p).rsplit('_', 1)[1][:5]); C1, C2, keep = [], [], []
    for i in idx:
        t0 = int(z['blk_t0'][blk[i]]); td = t0 - 1
        if kind[i] == 0:
            R, a = z, t0; act = z['action'][t0:t0 + 16]
        else:
            fk = hb_out(f'c1_forkB/{tag}/fk_{tag}_{seed:05d}_b{int(blk[i]):03d}_{U[i]}.npz')
            if not os.path.exists(fk): bad += 1; continue
            Fz = np.load(fk, allow_pickle=True); R, a = {k: Fz[k] for k in ('eef_pos', 'dev_coord', 'dev_dist', 'dev_hit')}, 0; act = Fz['action'][:16]
        M['prop'][i] = prop(z, td); M['act'][i, :len(act)] = act; M['amask'][i, :len(act)] = 1; M['eef0'][i] = z['eef_pos'][td]; fut(R, a, i)
        if kind[i] == 0: s, w = clips(z, td)
        else: Q = np.load(f'{A.out}/prim_clips/{os.path.basename(p)[:-4]}_b{int(blk[i]):03d}.npz'); s, w = Q['img_scene'], Q['img_wrist']
        C1.append(s); C2.append(w); keep.append(i)
    for j in range(0, len(keep), A.batch):
        ii = keep[j:j + A.batch]
        feat[ii, 0] = encode(np.stack(C1[j:j + A.batch])); feat[ii, 1] = encode(np.stack(C2[j:j + A.batch]))
    M['done'][keep] = True; nd += len(keep)
    if gi % 10 == 0 or gi == len(groups) - 1:
        feat.flush(); np.savez(mp, **M); el = time.time() - t_start
        print(f'[{gi + 1}/{len(groups)}] samples {nd}, missing forks {bad}, {el / 60:.1f} min, eta {el / max(nd, 1) * (sum(len(v) for v in groups.values()) - nd) / 60:.0f} min', flush=True)
feat.flush(); np.savez(mp, **M)
chk = (M['f_hit'].max(1) > 0).astype(int) == D['H'].astype(int)
print('label agreement (future hit vs H) policy', chk[(kind == 0) & M['done']].mean().round(4), 'primitive', chk[(kind == 1) & M['done']].mean().round(4))
print('WM_BUILD_DONE', int(M['done'].sum()), '/', N)
