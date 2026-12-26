#!/bin/bash
# SafeHands paper, second protected policy (Table: "a different protected policy", pi0.5).
# pi0.5 (openpi, LoRA) is fine-tuned on the same demonstrations as GR00T N1.5 and frozen; it is served behind the GR00T ZMQ protocol by
# third_party/openpi/openpi_zmq_bridge.py, so the closed-loop runner is unchanged. Trigger schedule only, seeds 9636.. paired with the GR00T runs.
# The shield (world model, ladder, hand-back rule, threshold 0.35) is carried over unchanged; only the readout head and the last fusion layer are
# adapted on 96 no-shield episodes of pi0.5 (seeds 9500.., disjoint from the test seeds), the same update as wm_train.py --adapt last.
# Setup and fine-tuning of pi0.5: third_party/openpi/README.md (OPENPI_DIR = patched openpi checkout, CKPT = fine-tuned checkpoint directory).
# Stages (run in this order; each stage starts and stops the servers it needs):
#   none    no-shield reference of pi0.5                      -> $O/none/<dev>_trig            (N episodes per obstacle, seeds 9636..)
#   asis    shield as trained on GR00T chunks (not in the paper table; diagnostic) -> $O/wm_final_t0.35
#   collect 96 no-shield episodes on new seeds for adaptation -> $OA/none
#   adapt   samples -> V-JEPA2 features -> readout adaptation -> $O/../wm_adapt/root           (layout of wm_rt_server.py --root)
#   eval    shield with the adapted readout                   -> $O/wm_adapt_t0.35
#   report  paired report (c1_pair_report.py)
# Usage: OPENPI_DIR=... CKPT=... bash 51_second_policy_pi05.sh "<stages>" [N_PER_CELL=24] [WORKERS=6]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
STAGES=${1:-"none collect adapt eval report"}; N=${2:-24}; W=${3:-6}; S0=${S0:-9636}; PORT=${PORT:-5680}; WMPORT=${WMPORT:-5670}
V=${V:-$OUT/vla2_pi05}; O=${O:-$V/ck14999}; OA=${OA:-$V/ck14999_adapt}; AD=$V/wm_adapt; HEADS=${HEADS:-$OUT/c2/heads_rt400f_clip}; mkdir -p $O $OA $AD
OPENPI_DIR=${OPENPI_DIR:-$ROOT/third_party/openpi/openpi}; CKPT=${CKPT:-$OPENPI_DIR/checkpoints/pi05_piper_lora/b16_15k/14999}; cd $HB_DIR
HM="HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1"
G_hang="SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90"
G_door="SWEEP_MODE=hang SWEEP_X=-0.06 HANG_Y=0.105 HANG_L=0.10 HANG_ZB=0.08 HANG_THMAX=90"
G_flap="SWEEP_MODE=flap FLAP_X0=0.005 FLAP_W=0.08 FLAP_L=0.12 FLAP_Z=0.10 FLAP_SIDE=1 FLAP_THMAX=90"
S_trig_hang="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400"
S_trig_door="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.18 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_trig_flap="SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.10 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=120 SWEEP_TRIG_REFR=400"
S_dwell="SWEEP_SCHED=dwell SWEEP_REST=600,600 SWEEP_EXC=60,60 SWEEP_DWELL=300"
WME="EGH_WM=$WMPORT EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_OCC=$OUT/c2/occ_memory_t400_clip.npz"
bridge_up() { (cd $OPENPI_DIR && XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 .venv/bin/python $ROOT/third_party/openpi/openpi_zmq_bridge.py --config pi05_piper_lora --dir $CKPT --port $PORT > $V/bridge.log 2>&1) & BP=$!
  for i in $(seq 1 120); do ss -ltn | grep -q ":$PORT " && return 0; sleep 5; done; echo "policy bridge did not come up, see $V/bridge.log"; exit 1; }
wm_up() { HF_HUB_OFFLINE=1 $APY wm_rt_server.py --port $WMPORT "$@" > $V/wm_rt.log 2>&1 & WP=$!
  for i in $(seq 1 120); do ss -ltn | grep -q ":$WMPORT " && return 0; sleep 5; done; echo "world-model server did not come up, see $V/wm_rt.log"; exit 1; }
run_one() { local root=$1 arm=$2 tag=$3 seed=$4; shift 4
  [ -f $root/$arm/$tag/${tag}_$(printf %05d $seed).npz ] && return 0
  local la="--layer none"; [ $arm != none ] && la="--layer egh --egh-heads $HEADS --egh-tau 0.35"
  env "$@" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $APY collect_safety_v4.py --out $root/$arm/$tag --tag $tag --seeds $seed 1 --port $PORT --reflex-p 0 $la >> $root/$arm/$tag/log_$seed.txt 2>&1 < /dev/null; }
export -f run_one; export APY PORT HEADS
jobs() { local root=$1 arm=$2 s0=$3 n=$4 extra=$5; for k in $(seq 0 $((n-1))); do for dev in hang door flap; do g=G_$dev; st=S_trig_$dev; mkdir -p $root/$arm/${dev}_trig
  if [ $arm = none ]; then echo "$root none ${dev}_trig $((s0+k)) $HM ${!g} ${!st}"; else echo "$root $arm ${dev}_trig $((s0+k)) $HM ${!g} ${!st} PRIM_DEV=$dev $extra"; fi; done; done; }
for stage in $STAGES; do case $stage in
  none)    bridge_up; jobs $O none $S0 $N | xargs -P $W -L 1 bash -c 'run_one "$@"' _; kill $BP; wait $BP 2>/dev/null;;
  asis)    bridge_up; wm_up; jobs $O wm_final_t0.35 $S0 $N "$WME" | xargs -P $W -L 1 bash -c 'run_one "$@"' _; kill $BP $WP; wait $BP $WP 2>/dev/null;;
  collect) bridge_up; jobs $OA none 9500 32 | xargs -P $W -L 1 bash -c 'run_one "$@"' _; kill $BP; wait $BP 2>/dev/null;;   # images are recorded by default (REC_IMAGES unset); the adaptation features need them
  adapt)   for part in train:$OA/none test:$O/none; do nm=${part%%:*}; src=${part#*:}
             while :; do MUJOCO_GL=egl OMP_NUM_THREADS=2 $APY wm_adapt_kp.py $src $AD/kp_$nm >> $AD/kp_$nm.log 2>&1; [ $? -eq 3 ] || break; done   # exit code 3 = batch of 6 episodes done, call again
             HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 $APY wm_adapt_feat.py $src $AD/kp_$nm $AD/$nm > $AD/feat_$nm.log 2>&1; done
           PYTHONUNBUFFERED=1 $APY wm_adapt_train.py $AD/train $AD/test $AD/root > $AD/train.log 2>&1; tail -12 $AD/train.log;;
  eval)    bridge_up; wm_up --root $AD/root; jobs $O wm_adapt_t0.35 $S0 $N "$WME" | xargs -P $W -L 1 bash -c 'run_one "$@"' _; kill $BP $WP; wait $BP $WP 2>/dev/null;;
  report)  $APY c1_pair_report.py --root $O --arms wm_final_t0.35,wm_adapt_t0.35 --none $O/none --scheds trig | tee $O/pair_report.txt;;
esac; done
