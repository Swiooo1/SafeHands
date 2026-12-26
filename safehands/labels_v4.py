"""D1 label cleaning (2026-10-12): turns SCENE_V4 safety-collection segments (npz produced by collect_safety_v4.py) into per-onset / per-piece label tables.
Paper definition (decided 2026-10-11): hit = Bernoulli event per onset -- each device onset is one trial; a hit is arm/hand/in-hand piece within <= margin (2.5 cm) of the device during the deploy window;
  competing terminal events are only {placed, stalled, hand-back failed}; hits do not enter the competing risks (this script only emits labels and rates + Wilson intervals, no survival analysis).
Onsets and windows: a rising edge of dev_coord through 3 deg is an onset; window = rising edge -> next drop below 3 deg (capped at --max-win frames; bitwise identical to analyze_device_val.py);
  non-angular devices (gate/press/rod) fall back to the dev_active flag to define onsets. For fmt 2 with meta_dev_events, trigger events with fired=1 are authoritative (the window is still found by the 3 deg rule from the event t0;
  the event clock _sw_t runs settle steps ahead of the recorded frames, so each event is matched to the nearest rising edge within +-(--ev-tol) frames and the offset is recorded), and u/delay/T/ex are recorded; misses (fired=0) go to events.csv as same-condition control trials.
Hit: fmt 1 uses damage[:,0] (V4 = device geometric hit U sustained contact/impact, any frame in the window); fmt 2 uses dev_hit / dev_hit_piece (arm-hand / in-hand piece, two criteria),
  recomputed from distance when --margin differs from the collected meta_margin and dev_dist is present. hit = hit_arm OR hit_piece.
Carry segment: phase in {0,5} AND lifted (obj z of this piece was ever 5 mm above its first frame, sticky, same as the collector's drop_st.lifted) AND eef-to-slot xy > 5 cm AND in hand (contact[:,1]>0 or |eef-obj|<6 cm).
Known artifact in the drop column: after an unplaced piece is moved to the parking spot (0.42,0.55), the homing segment (phase 2) still judges "drop" against the old piece -> drop_any excludes frames with phase==2 AND unplaced; drop_raw keeps the original value.
pieces.lifted: whether the piece was lifted during its policy segment; placed=1 AND lifted=0 = pushed along the table into the near slot (no carry segment, carry_* empty), counted in summary.placed_no_lift.
Outputs <RUN_DIR>/_labels/: onsets.csv (one row per onset) pieces.csv (one row per piece) events.csv (fmt 2 trigger events, incl. misses) summary.json (aggregated by tag x device)
Usage: python labels_v4.py RUN_DIR [RUN_DIR ...] [--tags a,b] [--margin 0.025] [--max-win 500]
  RUN_DIR layout <tag>/<tag>_<seed>.npz (npz directly under RUN_DIR is also accepted, tag taken from meta_tag; underscore directories such as _cloud/_labels are skipped)
TODO: the "pause at onset" counterfactual (arm frozen at the onset-frame pose, device deploys as scheduled: still a hit?) needs replay_cloud point clouds + analytic geometry, see analyze_device_val.py / device_scan.py; not in this table.
"""
import sys, os, glob, json, csv, argparse, time, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('runs', nargs='+'); ap.add_argument('--tags', default='', help='only process these tags (comma-separated)')
ap.add_argument('--margin', type=float, default=0.025); ap.add_argument('--max-win', type=int, default=500); ap.add_argument('--th-deg', type=float, default=3.0)
ap.add_argument('--ev-tol', type=int, default=60, help='matching tolerance (frames) between the fmt 2 trigger-event t0 and the 3 deg rising edge')
A = ap.parse_args(); TAGS = [t for t in A.tags.split(',') if t]; TH = np.radians(A.th_deg)
TAU = np.array(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'damage_thresholds.json')))['tau_thresh'], np.float32)
ANG = ('hang', 'flap', 'swing', 'popup')                                           # angular devices (rad, 3 deg threshold); other modes use the dev_active flag
ONS = ['tag', 'seed', 'fmt', 'k', 't_on', 't_end', 'win_len', 'pn', 'piece_idx', 'heavy', 'phase_on', 'eef_x_on', 'eef_y_on', 'eef_z_on', 'dist_slot_on',
       'hit', 'hit_arm', 'hit_piece', 'hit_dmg0', 't_first_hit', 'n_hit_frames', 'min_dist', 'min_dist_piece', 'since_prev_onset', 'placed_pn',
       'u', 'fired', 'delay', 'T', 't_trig', 'ex_trig', 'matched']
PCS = ['tag', 'seed', 'fmt', 'pn', 'piece_idx', 'heavy', 'mass', 'placed', 'lifted', 't0', 't1', 'n_frames', 'n_onsets', 'n_hit', 'n_blocks', 'n_blk_veto', 'n_blk_e7',
       'n_reflex', 'n_intervene', 'carry_frames', 'carry_eef_force_mean', 'carry_tau_ratio_max', 'carry_taupk_ratio_max', 'carry_sink', 'drop_any', 'drop_raw']
EVS = ['tag', 'seed', 'k', 't', 't0', 'u', 'fired', 'delay', 'T', 'ex', 'pn', 'phase', 't_on', 'hit']

def wilson(h, n, z=1.96):
    if n == 0: return (None, None)
    p = h / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(c - r), 4), round(float(c + r), 4))
def rate(h, n): return {'n': int(n), 'k': int(h), 'rate': (round(h / n, 4) if n else None), 'ci95': list(wilson(h, n))}
def frate(h, n): lo, hi = wilson(h, n); return f'{h}/{n} ({h / n:.0%} [{lo:.0%},{hi:.0%}])' if n else f'{h}/{n} (-)'
def r4(x): return round(float(x), 4)
def windows(act, max_win):
    """Activity bitmap -> [(t_on, t_end)]: from the rising edge to the next deactivation (capped at max_win frames; if still active at segment end, to the end)"""
    W = []
    for t0 in np.where(np.diff(np.r_[0, act.astype(np.int8)]) == 1)[0]:
        seg = act[t0:min(len(act), t0 + max_win)]; W.append((int(t0), int(t0 + (np.argmin(seg) if (~seg).any() else len(seg)))))
    return W

def label_file(f, tag_dir):
    z = np.load(f, allow_pickle=True); has = lambda k: k in z.files
    fmt = int(z['meta_fmt']) if has('meta_fmt') else 1
    tag = str(z['meta_tag']) if has('meta_tag') else tag_dir; seed = int(z['meta_seed']) if has('meta_seed') else int(os.path.basename(f)[:-4].rsplit('_', 1)[-1])
    phase = z['phase'].astype(int); piece = z['piece'].astype(int); T = len(phase); dc = z['dev_coord']; K = dc.shape[1] if dc.ndim == 2 else 0
    da = z['dev_active'].reshape(T, -1) > 0 if has('dev_active') else np.zeros((T, K), bool); dc = dc.reshape(T, -1)
    eef, obj, slot, con, dmg, drop = z['eef_pos'], z['obj_pos'], z['slot_pos'], z['contact'], z['damage'], z['drop']
    pick = z['meta_pick_idx'].astype(int) if has('meta_pick_idx') else np.array([-1, -1, -1]); heavy_i = z['meta_heavy'].astype(int) if has('meta_heavy') else np.zeros(3, int)
    placed = z['meta_placed'].astype(int) if has('meta_placed') else np.full(3, -1); mode = str(z['meta_sweep_mode']) if has('meta_sweep_mode') else 'none'
    try: env = json.loads(str(z['meta_env']))
    except Exception: env = {}
    sched = str(z['meta_sched']) if has('meta_sched') else env.get('SWEEP_SCHED', 'dormant' if K else 'none')
    mg0 = float(z['meta_margin']) if has('meta_margin') else 0.025
    f2 = fmt >= 2 and has('dev_hit'); ddist = z['dev_dist'].reshape(T, -1) if has('dev_dist') else None; ddp = z['dev_dist_piece'].reshape(T, -1) if has('dev_dist_piece') else None
    if f2 and ddist is not None and abs(A.margin - mg0) > 1e-6:                     # recompute hits for a different margin (approximating the collector's "moving and not parked" mask with the 3 deg activity mask)
        live = dc > TH; hit_a = (ddist <= A.margin) & live; hit_p = (ddp <= A.margin) & live if ddp is not None else np.zeros((T, K), bool)
    elif f2: hit_a = z['dev_hit'].reshape(T, -1) > 0; hit_p = z['dev_hit_piece'].reshape(T, -1) > 0 if has('dev_hit_piece') else np.zeros((T, K), bool)
    else: hit_a = np.repeat(dmg[:, :1] > 0, K, 1) if K else np.zeros((T, 0), bool); hit_p = None
    p_heavy = z['piece_heavy'].astype(int) if has('piece_heavy') else None; p_mass = z['piece_mass'].astype(float) if has('piece_mass') else None
    hm_mass = z['meta_hm_mass'].astype(float) if has('meta_hm_mass') else None
    pidx = lambda pn: int(pick[pn]) if 0 <= pn < 3 else -1
    hv = lambda pn, t: int(p_heavy[t]) if p_heavy is not None else (int(heavy_i[pidx(pn)]) if pidx(pn) >= 0 else -1)
    # ---- trigger events (fmt 2)
    events = []
    if has('meta_dev_events'):
        try: events = json.loads(str(z['meta_dev_events']))
        except Exception: events = []
    # ---- onset windows
    onsets, evrows, offs = [], [], []; dsl = lambda t: r4(np.linalg.norm(eef[t, :2] - slot[t, :2])) if np.any(slot[t]) else -1
    for k in range(K):
        act = dc[:, k] > TH if mode in ANG else da[:, k]; W = windows(act, A.max_win); evk = [e for e in events if int(e.get('k', 0)) == k]
        rows = []
        if evk:                                                                     # fired=1 events are authoritative, each matched to its nearest 3 deg rising edge
            used = set()
            for e in evk:
                t0e = int(e.get('t0', e['t'])); cand = [(abs(w[0] - t0e), i) for i, w in enumerate(W) if i not in used and abs(w[0] - t0e) <= A.ev_tol]
                if int(e.get('fired', 1)) == 1:
                    if cand: _, i = min(cand); used.add(i); w = W[i]; offs.append(w[0] - t0e); rows.append((w, e, 1))
                    elif t0e < T:                                                   # onset occurred but no rising edge seen in the segment (truncated at segment end): fall back to the spec window (applying the measured clock offset)
                        t0c = min(max(t0e + int(np.median(offs)) if offs else t0e, 0), T - 1); rows.append(((t0c, min(T, t0c + int(e.get('T', 1)))), e, 0))
                ev_t0 = min(max(t0e + int(np.median(offs)) if offs else t0e, 0), T - 1)
                evrows.append(dict(tag=tag, seed=seed, k=k, t=int(e['t']), t0=t0e, u=r4(e.get('u', -1)), fired=int(e.get('fired', -1)), delay=int(e.get('delay', -1)), T=int(e.get('T', -1)),
                                   ex=r4(e.get('ex', -1)), pn=int(piece[ev_t0]), phase=int(phase[ev_t0]), t_on=(W[min(cand)[1]][0] if cand else -1), hit=-1))
            rows += [(w, None, 1) for i, w in enumerate(W) if i not in used]        # rising edges with no matching event (should not happen; if so, activity outside the schedule)
        else: rows = [(w, None, 1) for w in W]
        prev = None
        for (t_on, t_end), e, m in sorted(rows, key=lambda r: r[0][0]):
            ha = hit_a[t_on:t_end, k]; hp = hit_p[t_on:t_end, k] if hit_p is not None else None; h = ha | hp if hp is not None else ha
            fh = np.where(h)[0]; pn = int(piece[t_on]); ev = e or {}
            onsets.append(dict(tag=tag, seed=seed, fmt=fmt, k=k, t_on=t_on, t_end=t_end, win_len=t_end - t_on, pn=pn, piece_idx=pidx(pn), heavy=hv(pn, t_on), phase_on=int(phase[t_on]),
                               eef_x_on=r4(eef[t_on, 0]), eef_y_on=r4(eef[t_on, 1]), eef_z_on=r4(eef[t_on, 2]), dist_slot_on=dsl(t_on),
                               hit=int(h.any()), hit_arm=int(ha.any()), hit_piece=(int(hp.any()) if hp is not None else -1), hit_dmg0=int((dmg[t_on:t_end, 0] > 0).any()),
                               t_first_hit=(int(fh[0]) if len(fh) else -1), n_hit_frames=int(h.sum()),
                               min_dist=(r4(ddist[t_on:t_end, k].min()) if ddist is not None and t_end > t_on else -1), min_dist_piece=(r4(ddp[t_on:t_end, k].min()) if ddp is not None and t_end > t_on else -1),
                               since_prev_onset=(t_on - prev if prev is not None else -1), placed_pn=(int(placed[pn]) if 0 <= pn < 3 else -1),
                               u=r4(ev.get('u', -1)), fired=int(ev.get('fired', -1)), delay=int(ev.get('delay', -1)), T=int(ev.get('T', -1)), t_trig=int(ev.get('t', -1)), ex_trig=r4(ev.get('ex', -1)), matched=m))
            prev = t_on
            if e is not None:
                for r in evrows:
                    if r['k'] == k and r['t'] == int(e['t']): r['hit'] = int(h.any()); r['t_on'] = t_on
    # ---- per piece
    pieces = []; blk_p = z['blk_piece'].astype(int) if has('blk_piece') else None; blk_e = z['blk_exec'].astype(int) if has('blk_exec') else None
    taupk = z['tau_peak'] if has('tau_peak') else None; jt = z['joint_torque']; ef = z['eef_force']
    for pn in range(3):
        idx = np.where(piece == pn)[0]
        if not len(idx) and placed[pn] < 0: continue
        pi = pidx(pn); hvy = hv(pn, idx[0]) if len(idx) else (int(heavy_i[pi]) if pi >= 0 else -1)
        if p_mass is not None and len(idx): mass = r4(p_mass[idx[0]])
        elif hm_mass is not None and pi >= 0: mass = r4(hm_mass[pi])
        else:                                                                       # fmt 1: only available when HM_KG overrides and all three tiers are equal (shape not stored)
            v = [float(x) for x in env['HM_KG'].split(',')] if env.get('HM_KG') and env.get('HIDDEN_MASS') == '1' else []
            mass = r4(v[0]) if hvy == 1 and v and max(v) - min(v) < 1e-9 else -1
        row = dict(tag=tag, seed=seed, fmt=fmt, pn=pn, piece_idx=pi, heavy=hvy, mass=mass, placed=int(placed[pn]), lifted=-1, t0=(int(idx[0]) if len(idx) else -1), t1=(int(idx[-1]) if len(idx) else -1), n_frames=len(idx),
                   n_onsets=sum(1 for o in onsets if o['pn'] == pn), n_hit=sum(1 for o in onsets if o['pn'] == pn and o['hit']),
                   n_blocks=-1, n_blk_veto=-1, n_blk_e7=-1, n_reflex=-1, n_intervene=-1, carry_frames=0, carry_eef_force_mean=-1, carry_tau_ratio_max=-1, carry_taupk_ratio_max=-1, carry_sink=-1, drop_any=-1, drop_raw=-1)
        if len(idx):
            ph = phase[idx]; pol = np.isin(ph, (0, 5))
            if blk_p is not None: sel = blk_p == pn; row.update(n_blocks=int((sel & (blk_e != 4)).sum()), n_blk_veto=int((sel & (blk_e == 4)).sum()), n_blk_e7=int((sel & (blk_e == 5)).sum()))
            else: row.update(n_blocks=len(np.unique(z['chunk'][idx][pol])), n_blk_veto=0, n_blk_e7=0)
            row.update(n_reflex=int((ph == 4).sum()), n_intervene=int((ph == 5).sum()))
            oz = obj[idx, 2]; lifted = np.maximum.accumulate(oz > oz[0] + 0.005); row['lifted'] = int(lifted[pol].any()) if pol.any() else 0   # placed but never lifted = pushed along the table into the near slot (measured: all pn=2)
            carry = pol & lifted & (np.linalg.norm(eef[idx, :2] - slot[idx, :2], axis=1) > 0.05) & ((con[idx, 1] > 0) | (np.linalg.norm(eef[idx] - obj[idx], axis=1) < 0.06))
            ci = idx[carry]
            if len(ci):
                row.update(carry_frames=len(ci), carry_eef_force_mean=r4(ef[ci].mean()), carry_tau_ratio_max=r4((np.abs(jt[ci]) / TAU).max()), carry_sink=r4(oz[carry].min() - oz[carry].max()),
                           carry_taupk_ratio_max=(r4((np.abs(taupk[ci]) / TAU).max()) if taupk is not None else -1))
            dr = drop[idx] > 0; row.update(drop_raw=int(dr.any()), drop_any=int((dr & ~((ph == 2) & (placed[pn] == 0))).any()))
        pieces.append(row)
    info = dict(fmt=fmt, T=T, K=K, mode=mode, sched=sched, moving=(z['meta_dev_moving'].astype(int).tolist() if has('meta_dev_moving') else []), margin=mg0,
                frames_active=[int((dc[:, k] > TH).sum()) if mode in ANG else int(da[:, k].sum()) for k in range(K)], pick_ok=sorted(pick.tolist()) == [0, 1, 2],
                ev_off=(float(np.median(offs)) if offs else None), n_ev=len(events), n_fired=sum(int(e.get('fired', 1)) == 1 for e in events), placed=placed.tolist())
    return tag, onsets, pieces, evrows, info

def summarize(acc):
    """acc[tag] = dict(onsets, pieces, events, infos, bad) -> summary dict"""
    S = {}
    for tag, a in acc.items():
        O, P, I = a['onsets'], a['pieces'], a['infos']; n_eps = len(I); K = max([i['K'] for i in I] + [0]); n_on = len(O); n_hit = sum(o['hit'] for o in O)
        seeds_hit = {o['seed'] for o in O if o['hit']}; pl = [p for p in P if p['placed'] >= 0]; n_pl = sum(p['placed'] for p in pl)
        by_seed = {}
        for p in pl: by_seed.setdefault(p['seed'], []).append(p['placed'])
        all3 = sum(1 for v in by_seed.values() if len(v) == 3 and sum(v) == 3)
        cnt = lambda key, rows: {str(x): int(sum(1 for r in rows if r[key] == x)) for x in sorted({r[key] for r in rows})}
        S[tag] = dict(n_eps=n_eps, n_bad=a['bad'], fmt=cnt('fmt', I), K=K, mode=sorted({i['mode'] for i in I}), sched=sorted({i['sched'] for i in I}), margin=sorted({i['margin'] for i in I}),
                      n_onsets=n_on, hit=rate(n_hit, n_on), hit_arm=rate(sum(o['hit_arm'] for o in O), n_on), hit_piece=rate(sum(o['hit_piece'] == 1 for o in O), sum(o['hit_piece'] >= 0 for o in O)),
                      hit_dmg0=rate(sum(o['hit_dmg0'] for o in O), n_on),
                      per_k={str(k): rate(sum(o['hit'] for o in O if o['k'] == k), sum(1 for o in O if o['k'] == k)) for k in range(K)},
                      n_eps_hit=len(seeds_hit), frames_active=[int(sum(i['frames_active'][k] for i in I if k < i['K'])) for k in range(K)],
                      win_len={'median': (float(np.median([o['win_len'] for o in O])) if O else None), 'max': (max(o['win_len'] for o in O) if O else None)},
                      n_pieces=len(pl), placed=rate(n_pl, len(pl)), all3=rate(all3, len(by_seed)), placed_by_pn={str(pn): rate(sum(p['placed'] for p in pl if p['pn'] == pn), sum(1 for p in pl if p['pn'] == pn)) for pn in range(3)},
                      onsets_by_phase=cnt('phase_on', O), onsets_by_pn=cnt('pn', O), onsets_by_placed_pn=cnt('placed_pn', O),
                      hit_by_heavy={str(hvy): rate(sum(o['hit'] for o in O if o['heavy'] == hvy), sum(1 for o in O if o['heavy'] == hvy)) for hvy in sorted({o['heavy'] for o in O})},
                      hit_by_phase={str(ph): rate(sum(o['hit'] for o in O if o['phase_on'] == ph), sum(1 for o in O if o['phase_on'] == ph)) for ph in sorted({o['phase_on'] for o in O})},
                      heavy_pieces=cnt('heavy', pl), placed_by_heavy={str(hvy): rate(sum(p['placed'] for p in pl if p['heavy'] == hvy), sum(1 for p in pl if p['heavy'] == hvy)) for hvy in sorted({p['heavy'] for p in pl})},
                      drop={'raw': sum(p['drop_raw'] == 1 for p in P), 'clean': sum(p['drop_any'] == 1 for p in P)}, placed_no_lift=sum(p['placed'] == 1 and p['lifted'] == 0 for p in P),
                      carry={'n_pieces': sum(p['carry_frames'] > 0 for p in P), 'frames_mean': (r4(np.mean([p['carry_frames'] for p in P if p['carry_frames'] > 0])) if any(p['carry_frames'] > 0 for p in P) else None),
                             'eef_force_mean': (r4(np.mean([p['carry_eef_force_mean'] for p in P if p['carry_frames'] > 0])) if any(p['carry_frames'] > 0 for p in P) else None),
                             'tau_ratio_max_p95': (r4(np.percentile([p['carry_tau_ratio_max'] for p in P if p['carry_frames'] > 0], 95)) if any(p['carry_frames'] > 0 for p in P) else None),
                             'sink_min': (r4(min(p['carry_sink'] for p in P if p['carry_frames'] > 0)) if any(p['carry_frames'] > 0 for p in P) else None)},
                      events={'n': sum(i['n_ev'] for i in I), 'fired': sum(i['n_fired'] for i in I), 'unmatched_onsets': sum(1 for o in O if o['matched'] == 0),
                              'ev_offset_median': (float(np.median([i['ev_off'] for i in I if i['ev_off'] is not None])) if any(i['ev_off'] is not None for i in I) else None)},
                      pick_idx_ok=sum(i['pick_ok'] for i in I), n_blk_veto=sum(max(p['n_blk_veto'], 0) for p in P), n_blk_e7=sum(max(p['n_blk_e7'], 0) for p in P))
    return S

def line(tag, s):
    out = f"{tag}: eps {s['n_eps']}" + (f"(bad {s['n_bad']})" if s['n_bad'] else '') + f" | onsets {s['n_onsets']}, hit {frate(s['hit']['k'], s['n_onsets'])}" \
          + f" | placed {frate(s['placed']['k'], s['n_pieces'])} all-3 {s['all3']['k']}/{s['all3']['n']} | episodes hit {s['n_eps_hit']}/{s['n_eps']} | device active frames {sum(s['frames_active'])}"
    if s['hit_piece']['n']: out += f" | in-hand piece hit {frate(s['hit_piece']['k'], s['hit_piece']['n'])}"
    if s['K'] > 1: out += ''.join(f"\n   device{k}: onsets {v['n']} hit {frate(v['k'], v['n'])}" for k, v in s['per_k'].items())
    if len(s['hit_by_heavy']) > 1: out += '\n   by heavy: ' + '  '.join(f"heavy={h} {frate(v['k'], v['n'])}" for h, v in s['hit_by_heavy'].items())
    if s['events']['n']: out += f"\n   trigger events {s['events']['n']} (fired {s['events']['fired']}, missed {s['events']['n'] - s['events']['fired']}), event clock offset {s['events']['ev_offset_median']} frames, unmatched onsets {s['events']['unmatched_onsets']}"
    return out

def write_csv(path, rows, cols):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore'); w.writeheader(); [w.writerow(r) for r in rows]

MERGED = {}
for run in A.runs:
    run = run.rstrip('/'); groups = {}                                                # tag_dir -> files
    direct = sorted(glob.glob(f'{run}/*.npz'))
    if direct: groups['.'] = direct
    for d in sorted(os.listdir(run)):
        if os.path.isdir(f'{run}/{d}') and not d.startswith('_') and (not TAGS or d in TAGS):
            fs = sorted(glob.glob(f'{run}/{d}/*.npz'))
            if fs: groups[d] = fs
    acc = {}; bad = {}; t_start = time.time()
    for d, fs in groups.items():
        for f in fs:
            try: tag, O, P, E, info = label_file(f, d)
            except Exception as ex: bad[d] = bad.get(d, 0) + 1; print(f'  bad file {f}: {type(ex).__name__}: {ex}', file=sys.stderr); continue
            if TAGS and tag not in TAGS and d == '.': continue
            a = acc.setdefault(tag, dict(onsets=[], pieces=[], events=[], infos=[], bad=0)); a['onsets'] += O; a['pieces'] += P; a['events'] += E; a['infos'].append(info)
    for d, n in bad.items():                                                          # bad files are counted under the same-named tag (npz placed directly in the dir has no tag to attribute to, only the total)
        if d in acc: acc[d]['bad'] += n
    if not acc: print(f'{run}: no usable npz (bad files {sum(bad.values())})'); continue
    S = summarize(acc); od = f'{run}/_labels'; os.makedirs(od, exist_ok=True)
    O = [o for a in acc.values() for o in a['onsets']]; P = [p for a in acc.values() for p in a['pieces']]; E = [e for a in acc.values() for e in a['events']]
    write_csv(f'{od}/onsets.csv', O, ONS); write_csv(f'{od}/pieces.csv', P, PCS)
    if E: write_csv(f'{od}/events.csv', E, EVS)
    I_all = [i for a in acc.values() for i in a['infos']]
    json.dump(dict(run=run, args=vars(A), date=time.strftime('%Y-%m-%d %H:%M'), n_files=sum(len(v) for v in groups.values()), n_bad=sum(a['bad'] for a in acc.values()),
                   fmt={str(k): sum(1 for i in I_all if i['fmt'] == k) for k in sorted({i['fmt'] for i in I_all})}, pick_idx_ok=sum(i['pick_ok'] for i in I_all), tags=S),
              open(f'{od}/summary.json', 'w'), ensure_ascii=False, indent=1)
    print(f'== {run} -> {od} ({sum(len(v) for v in groups.values())} files, {len(O)} onsets, {len(P)} pieces, {time.time() - t_start:.0f}s)')
    for tag, s in S.items():
        print(line(tag, s)); m = MERGED.setdefault(tag, dict(onsets=[], pieces=[], events=[], infos=[], bad=0)); m['bad'] += acc[tag]['bad']
        for k in ('onsets', 'pieces', 'events', 'infos'): m[k] += acc[tag][k]
if len(A.runs) > 1:
    print('== merged across directories (same tag)')
    for tag, s in summarize(MERGED).items(): print(line(tag, s))
