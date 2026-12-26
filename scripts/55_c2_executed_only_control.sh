#!/bin/bash
# SafeHands paper, executed-only control of deployment-time learning (text: "what drives the effect").
# Arm dropgate of script 49: blocked chunks get no label, the readout is updated on executed chunks only, with the same validation gate.
# Door obstacle, 3 streams x 40 episodes, same seeds as the frozen / cfgate streams of script 49 ($OUT/c2_wm/formal), tau = 0.35.
# Prerequisites as script 49: two policy servers (5657/5658) and a world-model server on WMPORT.
# Report: python c2_wm_drop_report.py --formal $OUT/c2_wm/formal --drop $O
# Usage: [O=...] [WMPORT=5671] bash 55_c2_executed_only_control.sh [N=40] [parallel=3]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export O=${O:-$OUT/c2_wm_drop}
bash "$(dirname "${BASH_SOURCE[0]}")/49_c2_world_model_online.sh" "dropgate door 0|dropgate door 1|dropgate door 2" ${1:-40} ${2:-3} 0.35
(cd $HB_DIR && $APY c2_wm_drop_report.py --formal $OUT/c2_wm/formal --drop $O | tee $O/report.txt)
