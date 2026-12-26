"""(2026-10-31) Deployment latency measurement: each chunk boundary = V-JEPA2 encoding of 16 frames from two cameras + world-model fusion and 12-step rollout; candidate primitives only rerun the rollout (encoding and fusion are shared).
Numbers measured while simulation and training jobs share the GPU are pessimistic. Usage: python wm_latency.py"""
import time, numpy as np, torch, torch.nn.functional as F
from transformers import VJEPA2Model
dev = torch.device('cuda'); model = VJEPA2Model.from_pretrained('facebook/vjepa2-vitl-fpc64-256', torch_dtype=torch.float16).to(dev).eval()
x = torch.randn(2, 16, 3, 256, 256, device=dev).half(); ts = []
with torch.no_grad():
    for i in range(25):
        torch.cuda.synchronize(); t = time.time(); h = model.get_vision_features(x); h = F.adaptive_avg_pool3d(h.view(2, 8, 16, 16, 1024).float().permute(0, 4, 1, 2, 3), (4, 4, 4)); torch.cuda.synchronize(); ts.append(time.time() - t)
ts = np.array(ts[5:]) * 1000; print(f'encode 2 cams x16 frames: median {np.median(ts):.1f} ms  p95 {np.percentile(ts, 95):.1f} ms  mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
d = 256; fuse = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True), 2).to(dev).eval()
aenc = torch.nn.Sequential(torch.nn.Linear(61, d), torch.nn.GELU(), torch.nn.Linear(d, d)).to(dev); cell = torch.nn.GRUCell(d, d).to(dev); gru = torch.nn.GRU(29, d, batch_first=True).to(dev)
tok = torch.randn(1, 131, d, device=dev); prop = torch.randn(1, 16, 29, device=dev); a = torch.randn(9, 12, 61, device=dev); tw = []
with torch.no_grad():
    for i in range(55):
        torch.cuda.synchronize(); t = time.time(); gru(prop); h = fuse(tok)[:, 0].expand(9, -1).contiguous()
        for k in range(12): h = cell(aenc(a[:, k]), h)
        torch.cuda.synchronize(); tw.append(time.time() - t)
tw = np.array(tw[5:]) * 1000; print(f'fuse + 12-step rollout for policy chunk + 8 primitive candidates: median {np.median(tw):.1f} ms  p95 {np.percentile(tw, 95):.1f} ms')
print(f'per block boundary total ~ {np.median(ts) + np.median(tw):.0f} ms (block = 16 frames @ 20 Hz = 800 ms)')
