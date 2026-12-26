"""D5 model definitions (2026-10-12): ICSM encoder + consequence head + ICSM decoder; the four arms A / Bp / C / D share one class, input branches selected by arm (see the header of d5_train.py).
dims = dict(DP=visual feature dim, DQ=proprio dim, DD=device descriptor dim, DG=privileged geometry dim, DE=intervention history dim, N=grid chunks, NK=number of candidate primitives (incl. continue/onset))"""
import torch, torch.nn as nn

HVAL = torch.tensor([0, 1, 3, 5, 8])                                  # h level -> number of chunks
BACK_D = {4: 0.02, 5: 0.05, 6: 0.10, 7: 0.15}                         # k index (1..8 = stop, slow, lift, back2, back5, back10, back15, release) -> back distance in m

def cand_feats(eef, chunk, xt, dcoord, k, hidx):
    """(2026-10-15) Candidate geometry features (paper IV-B, no privileged geometry): end-effector position relative to the trigger line after executing candidate u=(k,h).
    eef [B,3] current end-effector; chunk [B,16,15] current policy proposal (first 3 dims = end-effector target); xt [B] trigger line; dcoord [B] device angle; k [B] 0=continue 1..8 primitive 9=forced onset; hidx [B] h level.
    Returns [B,8]: dx, dz, x_after-xt, x_max-xt, crosses line, h/8, releases, device angle"""
    ex, ez = eef[:, 0], eef[:, 2]; cx = chunk[:, :, 0]; xmax = cx.max(1).values; xend = cx[:, -1]; zend = chunk[:, -1, 2]
    dx = torch.zeros_like(ex); dz = torch.zeros_like(ex); xm = ex.clone()
    cont = (k == 0) | (k == 9); slow = k == 2; lift = k == 3
    dx = torch.where(cont, xend - ex, dx); dz = torch.where(cont, zend - ez, dz); xm = torch.where(cont, xmax, xm)
    dx = torch.where(slow, 0.5 * (xend - ex), dx); dz = torch.where(slow, 0.5 * (zend - ez), dz); xm = torch.where(slow, ex + 0.5 * (xmax - ex), xm)
    dz = torch.where(lift, torch.full_like(dz, 0.015), dz)
    for kk, d in BACK_D.items(): dx = torch.where(k == kk, torch.full_like(dx, -d), dx)
    xa = ex + dx; xm = torch.maximum(xm, xa)
    h = HVAL.to(k.device)[hidx].float()
    return torch.stack([dx, dz, xa - xt, xm - xt, (xm > xt).float(), h / 8., (k == 8).float(), dcoord], 1)

class Net(nn.Module):
    def __init__(s, arm, zdim, dims, p_drop=0.1):
        super().__init__(); s.arm = arm; s.N = dims['N']; d_in = 0
        if arm in ('A', 'Bp', 'C', 'I'): s.f_phi = nn.Sequential(nn.Linear(dims['DP'], 256), nn.GELU()); d_in += 256
        s.f_q = nn.Sequential(nn.Linear(dims['DQ'], 64), nn.GELU()); d_in += 64
        s.f_dd = nn.Sequential(nn.Linear(dims['DD'], 32), nn.GELU()); d_in += 32
        if arm == 'D': s.f_dg = nn.Sequential(nn.Linear(dims['DG'], 32), nn.GELU()); d_in += 32
        if arm in ('A', 'D', 'I'): s.f_eta = nn.Sequential(nn.Linear(dims['DE'], 32), nn.GELU()); d_in += 32
        if arm in ('A', 'Bp', 'I'): s.f_chunk = nn.Linear(240, 128); s.gru = nn.GRU(128, 128, batch_first=True); d_in += 128
        s.enc = nn.Sequential(nn.Linear(d_in, 512), nn.GELU(), nn.Dropout(p_drop), nn.Linear(512, zdim), nn.LayerNorm(zdim))
        s.emb_k = nn.Embedding(dims['NK'], 32); s.emb_h = nn.Embedding(5, 16); s.DC = dims.get('DC', 0)
        if s.DC: s.f_cf = nn.Sequential(nn.Linear(s.DC, 32), nn.GELU())
        s.head = nn.Sequential(nn.Linear(zdim + 48 + (32 if s.DC else 0), 256), nn.GELU(), nn.Dropout(p_drop), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, s.N * 3 + 1 + 1))   # grid + not-terminated + hit logit
        if arm in ('A', 'Bp'): s.dec = nn.Sequential(nn.Linear(zdim + 48, 256), nn.GELU(), nn.Linear(256, 3 * 240 + 2))                                     # ICSM decoder: 3 chunks of actions after hand-back + stall/drop
        if arm == 'I':                                                                                                                                      # rollout arm: latent transition rolled chunk by chunk, risk read per chunk (imagined-rollout control, fifth arm of E3)
            s.step_emb = nn.Embedding(s.N + 2, 16); s.emb_cont = nn.Parameter(torch.zeros(32))
            s.trans = nn.Sequential(nn.Linear(zdim + 32 + 16 + 16, 256), nn.GELU(), nn.Linear(256, zdim)); s.tnorm = nn.LayerNorm(zdim)
            s.haz = nn.Linear(zdim, 4); s.hit_t = nn.Linear(zdim, 1); s.sdec = nn.Sequential(nn.Linear(zdim, 128), nn.GELU(), nn.Linear(128, dims.get('DS', 21)))
    def encode(s, B):
        parts = []
        if hasattr(s, 'f_phi'): parts.append(s.f_phi(B['phi']))
        parts.append(s.f_q(B['q'])); parts.append(s.f_dd(B['dd']))
        if hasattr(s, 'f_dg'): parts.append(s.f_dg(B['dg']))
        if hasattr(s, 'f_eta'): parts.append(s.f_eta(B['eta']))
        if hasattr(s, 'gru'):
            x = s.f_chunk(B['Ah'].reshape(B['Ah'].shape[0], 5, 240)); o, _ = s.gru(x); parts.append((o * B['Am'][..., None]).sum(1) / B['Am'].sum(1, keepdim=True).clamp(min=1))
        return s.enc(torch.cat(parts, 1))
    def rollout(s, B, z0):
        """Rollout arm: roll N chunks from z0; the first h chunks are under primitive k (h recovered from the level index B['h']), then the policy continues; returns (log p grid [B, N*3+1], hit logit, per-chunk state prediction, per-chunk hit prob)"""
        N = s.N; Bn = z0.shape[0]; HS_val = torch.tensor([0, 1, 3, 5, 8], device=z0.device)[B['h']]                                 # level -> number of chunks
        ek = s.emb_k(B['k']); nz_mask = ((B['k'] == 0) | (B['k'] == 9)); z = z0; logs_none = []; logp_rows = []; hits = []; states = []
        for t in range(1, N + 1):
            under = (t <= HS_val).float()[:, None]; eu = under * ek + (1 - under) * s.emb_cont[None]
            z = s.tnorm(z + s.trans(torch.cat([z, eu, s.emb_h(B['h']), s.step_emb(torch.full((Bn,), t, device=z.device))], 1)))
            l = s.haz(z); l = l.masked_fill(nz_mask[:, None] & (torch.arange(4, device=z.device) == 2)[None, :], -1e4); lp = torch.log_softmax(l, 1)       # [P, S, F_hb, none]
            surv_prev = torch.stack(logs_none, 1).sum(1) if logs_none else torch.zeros(Bn, device=z.device)
            logp_rows.append(lp[:, :3] + surv_prev[:, None]); logs_none.append(lp[:, 3]); hits.append(torch.sigmoid(s.hit_t(z)).squeeze(1)); states.append(s.sdec(z))
        beyond = torch.stack(logs_none, 1).sum(1)
        grid_logp = torch.cat([torch.stack(logp_rows, 1).reshape(Bn, N * 3), beyond[:, None]], 1)
        hits = torch.stack(hits, 1).clamp(1e-4, 1 - 1e-4); logS = torch.log1p(-hits).sum(1).clamp(max=-1e-6)                                                  # accumulate log(1-H) in log domain to avoid 1-H underflowing to 0
        hit_logit = torch.log1p(-torch.exp(logS)) - logS
        return grid_logp, hit_logit, torch.stack(states, 1), hits
    def forward(s, B, z=None):
        N = s.N; z = s.encode(B) if z is None else z
        if s.arm == 'I':
            grid_logp, hit_logit, st, hs = s.rollout(B, z); s._extra = (st, hs); return z, grid_logp, hit_logit, None                                    # log p as logits: softmax gives p
        u = torch.cat([z, s.emb_k(B['k']), s.emb_h(B['h'])], 1)
        o = s.head(torch.cat([u, s.f_cf(B['cf'])], 1) if s.DC else u)
        grid = o[:, :N * 3 + 1].clone(); hit = o[:, -1]
        nz_mask = ((B['k'] == 0) | (B['k'] == 9))                                                       # structural zero: F_hb column for continue/onset
        g3 = grid[:, :N * 3].reshape(-1, N, 3); g3 = g3.masked_fill(nz_mask[:, None, None] & (torch.arange(3, device=g3.device) == 2)[None, None, :], -1e4)
        grid = torch.cat([g3.reshape(-1, N * 3), grid[:, -1:]], 1)
        dec = s.dec(u) if hasattr(s, 'dec') else None
        return z, grid, hit, dec
