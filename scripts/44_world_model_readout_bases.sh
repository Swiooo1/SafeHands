#!/bin/bash
# SafeHands paper, world-model backbone: readout-style bases used in closed loop.
# (2026-10-31) Readout-style interface: (1) dump the latent states of the trained Wpre / WpreS arms, (2) Wpre+E in-distribution,
#   3 seeds (the C1 ensemble served by wm_rt_server.py) + WpreS+E strict leave-one-out, 3 seeds x 3 devices (the bases of the C2
#   deployment streams, selected with EGH_WM_LOO / EGH_WM_SEEDS). Run after scripts 42 and 43.
#   Afterwards: (cd $HB_DIR && $APY wm_report.py; $APY wm_readout.py)   # report.json; readout-only upper bound + control-source probe
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
R=$OUT/wm_retest; PY=$APY; cd $HB_DIR
for s in 0 1 2; do
  [ -f $R/runs/Wpre_all_s${s}_lat.npz ] || $PY wm_train.py --arm Wpre --seed $s --dump_only 2>&1 | tail -1 >> $R/driver_pe.log
  for l in door flap hang; do [ -f $R/runs/WpreS_${l}_s${s}_lat.npz ] || $PY wm_train.py --arm WpreS --seed $s --loo $l --dump_only 2>&1 | tail -1 >> $R/driver_pe.log; done
done
for s in 0 1 2; do t="Wpre+E_all_s$s"; [ -f $R/runs/$t.npz ] || { $PY wm_train.py --arm Wpre+E --seed $s > $R/runs_log_$t.txt 2>&1; tail -1 $R/runs_log_$t.txt >> $R/driver_pe.log; }; done
for s in 0 1 2; do for l in door flap hang; do t="WpreS+E_${l}_s$s"; [ -f $R/runs/$t.npz ] || { $PY wm_train.py --arm WpreS+E --seed $s --loo $l > $R/runs_log_$t.txt 2>&1; tail -1 $R/runs_log_$t.txt >> $R/driver_pe.log; }; done; done
echo "WM_PE_DONE $(date +%m-%d_%H:%M)" >> $R/driver_pe.log
