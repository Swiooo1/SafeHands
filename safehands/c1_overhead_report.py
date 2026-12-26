"""Closed-loop overhead summary (2026-12-23; paper: "overhead"). Reads the timing.jsonl written by script 53
(EGH_TIME_OUT on the shield / policy client, WM_TIME=1 on the world-model server) and prints per-stage statistics in milliseconds.
  decide_eval  shield decision time on chunk boundaries where candidates were scored by the world model (simulation time of executing a primitive excluded)
  decide_skip  shield call on chunk boundaries without scoring (obstacle not active)
  enc / head   server side: encoding of the two camera clips / fusion + rollout + readout of all candidates
  expo         client side: exposure features of all candidates;  comm = round trip minus server time;  policy = policy query round trip
Usage: python c1_overhead_report.py [--inp $OUT/c1_overhead_wm/timing.jsonl] [--out summary.json]"""
import json, argparse, numpy as np
from paths import ROOT, HB_DIR, HB_OUT, hb_out, hb_data   # repository-relative paths (see paths.py)
ap = argparse.ArgumentParser(); ap.add_argument('--inp', default=hb_out('c1_overhead_wm/timing.jsonl')); ap.add_argument('--out', default=''); A = ap.parse_args()
L = [json.loads(l) for l in open(A.inp) if l.strip()]; lay = [l for l in L if l['kind'] == 'layer']; ev = [l for l in lay if l.get('wm')]; sk = [l for l in lay if not l.get('wm')]
ms = lambda x: 1e3 * np.asarray(x, float)
S = {'decide_eval': ms([l['decide'] for l in ev]), 'decide_skip': ms([l['decide'] for l in sk]), 'expo': ms([l['wm']['expo'] for l in ev]),
     'asm_ser': ms([l['wm']['asm'] + l['wm']['ser'] for l in ev]), 'rt': ms([l['wm']['rt'] for l in ev]), 'policy': ms([l['total'] for l in L if l['kind'] == 'policy'])}
if ev and ev[0]['wm'].get('srv'):
    for k in ('srv', 'enc', 'head', 'dec'): S[k] = ms([l['wm']['srv'][k] for l in ev])
    S['comm'] = S['rt'] - S['srv']; S['other'] = S['decide_eval'] - S['rt'] - S['expo'] - S['asm_ser']
R = {k: dict(n=int(len(v)), median=float(np.median(v)), mean=float(v.mean()), p95=float(np.percentile(v, 95)), p99=float(np.percentile(v, 99)), max=float(v.max())) for k, v in S.items() if len(v)}
for k, r in R.items(): print('%-12s n=%5d  median %7.1f  mean %7.1f  p95 %7.1f  max %7.1f ms' % (k, r['n'], r['median'], r['mean'], r['p95'], r['max']))
print('candidates per scored decision:', sorted(set(int(l['wm']['K']) for l in ev)))
if A.out: json.dump(R, open(A.out, 'w'), indent=1)
