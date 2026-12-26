#!/bin/bash
# SafeHands paper, hand-back tax measurement of AFR-Bench (text: "where the cost comes from"; 42 pieces, forced slow / stop / back 5, 10, 15 cm).
# No obstacle, hidden mass on. On the first chunk of the transport phase of the 2nd piece one override is forced for one chunk (--layer forced
# --force <k>:1 --force-pn 1), then control is handed back; every arm is paired by seed with the `none` arm. Primitive execution is the final
# configuration of the main table (PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h).
# Six arms x 60 episodes (seeds 9700-9759) + three delayed hand-back arms x 40 episodes (back 10 cm, hand-back delayed by 2 / 5 / 10 chunks).
# Prerequisite: one policy server on port 5657.  Summary: python e56_analyze.py --root $O --out $O/summary.md
# Usage: [O=...] bash 52_handback_tax.sh [WORKERS=4]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
W=${1:-4}; S0=${S0:-9700}; O=${O:-$OUT/e56_handback_v2}; mkdir -p $O; cd $HB_DIR
layer_args() { case $1 in
  none) echo "--layer none";;
  slow1) echo "--layer forced --force slow:1";; stop1) echo "--layer forced --force stop:1";; back5_1) echo "--layer forced --force back5:1";; back10_1) echo "--layer forced --force back10:1";; back15_1) echo "--layer forced --force back15:1";;
  back10_d2) echo "--layer forced --force back10:1 --hb-delay 2";; back10_d5) echo "--layer forced --force back10:1 --hb-delay 5";; back10_d10) echo "--layer forced --force back10:1 --hb-delay 10";;
  esac; }
JOBS=$O/_jobs.txt; : > $JOBS
for arm in none slow1 stop1 back5_1 back10_1 back15_1; do mkdir -p $O/$arm; for k in $(seq 0 59); do echo "$arm $((S0+k))" >> $JOBS; done; done
for arm in back10_d2 back10_d5 back10_d10; do mkdir -p $O/$arm; for k in $(seq 0 39); do echo "$arm $((S0+k))" >> $JOBS; done; done
run_one() { local arm=$1 seed=$2; [ -f $O/$arm/${arm}_$(printf %05d $seed).npz ] && return 0
  env MUJOCO_GL=egl REC_IMAGES=0 HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $APY collect_safety_v4.py --out $O/$arm --tag $arm --seeds $seed 1 --port 5657 --reflex-p 0 --force-pn 1 $(layer_args $arm) >> $O/$arm/log_$seed.txt 2>&1 < /dev/null; }
export -f run_one layer_args; export APY O
sort -k2,2n -s $JOBS > $JOBS.ordered                                       # seed by seed, so that finished seeds are complete across all arms
until ss -ltn | grep -q ":5657 "; do sleep 5; done
xargs -P $W -L 1 bash -c 'run_one "$@"' _ < $JOBS.ordered
$APY e56_analyze.py --root $O --out $O/summary.md
echo "ALL_DONE $(date '+%F %T')" >> $O/ALL_DONE
