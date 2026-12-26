#!/bin/bash
# SafeHands paper, world-model arms (D5).
# Waits for the even-seed horizon-20 forks, merges them with the horizon-8 fork set into dataset_train20, retrains the
# six world-model arms (A, Bp, C, D, I and A without privileged device input, 300 epochs) and re-predicts / re-calibrates
# the gate of every arm on dataset_h20.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# (2026-10-13 09:05) wait for the even-seed h20 forks (run_h20e) -> merge the training set (horizon 8 all arms + horizon 20 six arms; on a name clash the h20 version wins) -> retrain the six arms with N=28 -> predict on dataset_h20 and re-calibrate the gate.
O=$OUT/d4_forks; D5=$OUT/d5; L=$D5/chain_retrain.log; M=$OUT/d4_forks_train20; mkdir -p $D5; cd $HB_DIR
until grep -q H20E_DONE $O/run_h20e.log 2>/dev/null; do sleep 180; done
echo "h20e forks done $(date +%H:%M): $(ls $O/onset_h20e/*.npz | wc -l); incomplete: $(grep -L FORK_DONE $O/logs_h20e/*.log | wc -l)" >> $L
rm -rf "${M:?}"; mkdir -p $M/onset; ln -sfn $O/pair $M/pair
for f in $O/onset_h20e/*.npz; do ln -s $f $M/onset/$(basename $f); done
for f in $O/onset/*.npz; do b=$(basename $f); [ -e $M/onset/$b ] || ln -s $f $M/onset/$b; done
echo "merged onset files: $(ls $M/onset | wc -l) (h20e $(ls $O/onset_h20e | wc -l))" >> $L
$APY d5_dataset.py --forks $M --N 28 --split-from $D5/dataset.npz --out $D5/dataset_train20.npz >> $D5/build_train20.log 2>&1; echo "dataset_train20 exit $? $(tail -1 $D5/build_train20.log | cut -c1-220)" >> $L
for arm in A Bp C D I; do $APY d5_train.py --data $D5/dataset_train20.npz --arm $arm --epochs 300 --out $D5/run_${arm}_v2 >> $D5/train_${arm}_v2.log 2>&1; echo "train $arm v2 exit $?" >> $L; done
$APY d5_train.py --data $D5/dataset_train20.npz --arm A --epochs 300 --no-priv-dev --out $D5/run_A_nopriv_v2 >> $D5/train_A_nopriv_v2.log 2>&1; echo "train A_nopriv v2 exit $?" >> $L
for arm in A Bp C D I A_nopriv; do base=${arm%_nopriv}; extra=""; [ $arm = A_nopriv ] && extra="--no-priv-dev"
  $APY d5_train.py --data $D5/dataset_h20.npz --arm $base $extra --predict-only --model-from $D5/run_${arm}_v2 --out $D5/run_${arm}_v2_h20 > $D5/predict_${arm}_v2_h20.log 2>&1; echo "predict $arm v2 exit $?" >> $L
  $APY d5_gate.py --data $D5/dataset_h20.npz --run $D5/run_${arm}_v2_h20 > $D5/gate_${arm}_v2_h20.log 2>&1; echo "gate $arm v2 exit $?" >> $L; done
echo RETRAIN_DONE >> $L
