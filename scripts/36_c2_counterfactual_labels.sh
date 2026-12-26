#!/bin/bash
# SafeHands paper, counterfactual labels for shielded windows.
# For every episode of the 9 T-A2 streams, forks the twin simulator at up to 12 shielded blocks (c2_cf_label.py) to
# obtain the counterfactual outcome label of each window; output _windows/cf_<tag>_<stream>.npz.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-22) counterfactual fork labelling of shielded windows: 9 TA2 streams, at most 12 shielded blocks per episode, one process per episode (memory leak); resumes by skipping episodes already on disk; output _windows/cf_<tag>_<stream>.npz
cd $HB_DIR; O=$OUT/c2_online/_windows; TAG=${TAG:-TA2}; mkdir -p $O
one() { local d=$1 port=$2; local n=$(ls $OUT/c2_online/$TAG/$d/*_trig_*.npz | wc -l)
  for ((e=0; e<n; e++)); do MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $APY c2_cf_label.py --dir $OUT/c2_online/$TAG/$d --out $O/cf_${TAG}_$d.npz --port $port --max-blocks 12 --only $e >> $O/cf_${TAG}_$d.log 2>&1; done
  echo "STREAM_DONE $d $(date +%m-%d_%H:%M)" >> $O/cf_${TAG}_$d.log; }
export -f one; export APY O TAG
k=0; for d in ${STREAMS:-TA_drop_s0 TA_drop_s1 TA_drop_s2 TA_hind_s0 TA_hind_s1 TA_hind_s2 TA_rand_s0 TA_rand_s1 TA_rand_s2}; do echo "$d $((5657 + k % 2))"; k=$((k+1)); done | xargs -P ${P:-3} -L 1 bash -c 'one $0 $1'
echo "CF_ALL_DONE $TAG $(date +%m-%d_%H:%M)" >> $O/cf_ALL_DONE
