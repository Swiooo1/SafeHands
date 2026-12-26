#!/bin/bash
# SafeHands paper, demonstration recording + VLA fine-tuning (v6 chain).
# Records the v6 expert demonstrations with 16 parallel workers (record_v4.py), exports them to a LeRobot dataset,
# fine-tunes GR00T N1.5 (ft_v6_ne, 40k steps, LoRA) and runs the strict closed-loop evaluation on three start conditions.
# The v7 dataset used in the paper is exported from the same raw episodes by 02_export_dataset_finetune_vla_v7.sh.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# v6 full chain (2026-10-06): SEAT_FIX=2 (hold the seating integral until the piece touches the rail) + SQ=0.45; record with 16 workers
#   -> stop the v5 inference service (port 5653) -> export -> fine-tune ft_v6_ne 40k -> strict evaluation (port 5654); resumable.
D=$OUT/v6_rec; E=$OUT/v4_eval
RAW=$DATA/piper_stage_v6; DS=$OUT/lerobot/piper_cavity_v6
mkdir -p $D/logs
log() { echo "=== $* $(date '+%m-%d %H:%M') ===" >> $D/chain.log; }
worker() {  # recording worker: $1=first seed $2=last seed $3=SKIP (baseline re-recording). v5 recipe + SEAT_FIX=2 + SQ=0.45 (stronger second tightening) + stall criterion 20 steps / 0.2 mm; resumable
  local s L; cd $HB_DIR
  for s in $(seq $1 $2); do
    L=$D/logs/log_$s.txt; grep -q "^seed$s:" $L 2>/dev/null && continue   # the per-seed summary line of record_v4.py marks a finished seed
    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SCENE_V4=1 EMB=piper PAD_ALIGN=1 MUJOCO_GL=egl NOOP_TH=0.15 NOOP_KEEP=8 GRIP_EXEMPT=25 PATH_NOISE=0 \
        SEAT_FIX=2 SQ=0.45 STALL_W=20 STALL_D=0.0002 PICK_JIT_P=0.5 SKIP=${3:-0} OUT_DIR=$RAW timeout 1500 $APY record_v4.py $s > $L 2>&1
  done
  echo DONE $1 $2 >> $D/done.txt
}
export -f worker; export D RAW
evalset() {  # $1=output root $2=port: strict evaluation on three conditions (base/sp1/sp2), 9 clients
  local O=$1 P=$2 PIDS=""; cd $HB_DIR
  for spec in "base 0 5 7000 7005 7010 7015" "sp1 1 7 7000 7007 7014" "sp2 2 10 7000 7010"; do
    set -- $spec; c=$1; sp=$2; n=$3; shift 3; mkdir -p $O/$c
    for s0 in "$@"; do OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup $APY eval_v4.py --head ne --port $P --seeds $s0 $n --start-piece $sp --settle 20 --strict --trace --out $O/$c > $O/$c/client_$s0.log 2>&1 < /dev/null & PIDS="$PIDS $!"; done
  done
  wait $PIDS
  $APY - <<PY >> $D/chain.log
import json
for c in ('base','sp1','sp2'):
    R=[json.loads(l) for l in open('$O/'+c+'/results.jsonl')]
    print('$O'.split('/')[-1], c, f"pieces {len(R)} placed(strict) {sum(r['placed'] for r in R)} safe {sum(r['safe'] for r in R)} | " + ' '.join(f"{['near','mid','far'][k]} {sum(r['placed'] for r in R if r['rank']==k)}/{sum(1 for r in R if r['rank']==k)}" for k in (2,1,0)) + " | damage frames " + str([sum(r['dmg'][j] for r in R) for j in range(4)]))
PY
}
# (1) recording with 16 workers (main run: 340 seeds + baseline re-recording SKIP=1/2, 50 seeds each)
if [ ! -f $D/REC_LAUNCHED ]; then
  log "v6 recording started"
  for w in $(seq 0 10); do setsid nohup bash -c 'worker "$@"' _ $((30000 + w * 30)) $((30000 + w * 30 + 29)) 0 > /dev/null 2>&1 < /dev/null & done
  setsid nohup bash -c 'worker "$@"' _ 30330 30339 0 > /dev/null 2>&1 < /dev/null &
  for spec in "30400 30424 1" "30425 30449 1" "30450 30474 2" "30475 30499 2"; do setsid nohup bash -c 'worker "$@"' _ $spec > /dev/null 2>&1 < /dev/null & done
  touch $D/REC_LAUNCHED
fi
# (3) wait for the recording -> stop the v5 inference service (port 5653, frees GPU memory) -> export
until [ $(wc -l < $D/done.txt 2>/dev/null || echo 0) -ge 16 ]; do sleep 120; done; touch $D/REC_DONE
log "recording finished: $(ls $RAW/ep*.pkl | wc -l) episodes"
# optional job control on a shared GPU: (2026-10-06) stop the v5 service by process (a port lookup cannot find the pid under setsid; a missed stop once caused a training OOM)
for p in $(ps -eo pid,cmd | grep -v grep | grep 'inference_service.py' | grep 'ft_v5_ne' | awk '{print $1}'); do kill $p; done; sleep 10
if [ ! -f $D/EXPORT_OK ]; then
  # v6 export = no no-op frame filtering (NOOP_D=0 NOOP_H=0 disable the v7 filter of export_lerobot_dataset.py)
  rm -rf "${DS:?}"; NOOP_D=0 NOOP_H=0 EXPORT_ROOT=$DS $GPY $HB_DIR/export_lerobot_dataset.py $RAW > $D/export.log 2>&1
  $GPY - <<PY
import json
p='$DS/meta/info.json'; d=json.load(open(p))
for k in ('observation.images.agentview','observation.images.wrist'): d['features'][k]['names']=['height','width','channel']
json.dump(d, open(p,'w'), indent=4)
PY
  cp $HB_DIR/groot_config/piper_revo2_abs6__modality.json $DS/meta/modality.json
  [ -f $DS/meta/info.json ] && touch $D/EXPORT_OK; log "export $(tail -1 $D/export.log)"
fi
[ -f $D/EXPORT_OK ] || { log "export failed"; exit 1; }
# (5) fine-tuning
RUN=$ROOT/groot_runs/ft_v6_ne
if [ ! -f $RUN/checkpoint-40000/adapter_model.safetensors ]; then
  cd $GROOT_DIR; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1; RES=""; ls -d $RUN/checkpoint-* > /dev/null 2>&1 && RES="--resume"
  log "fine-tuning ft_v6_ne started"
  $GPY scripts/gr00t_finetune.py --dataset-path $DS --data-config piper_revo2_abs6 --embodiment-tag new_embodiment --num-gpus 1 --batch-size 4 --gradient-accumulation-steps 4 \
    --max-steps 40000 --save-steps 5000 --output-dir $RUN --base-model-path $ROOT/models/GR00T-N1.5-3B $RES \
    --lora-rank 32 --lora-alpha 64 --lora-full-model --no-tune-diffusion-model --report-to tensorboard --dataloader-num-workers 8 >> $D/ft_v6_ne.log 2>&1
  log "fine-tuning finished EXIT=$?"
fi
[ -f $RUN/checkpoint-40000/adapter_model.safetensors ] || { log "checkpoint-40000 not produced, stopping (no evaluation)"; exit 1; }
# (6) v5-style strict evaluation
cd $GROOT_DIR
HF_HUB_OFFLINE=1 nohup $GPY scripts/inference_service.py --server --model_path $RUN/checkpoint-40000 --embodiment_tag new_embodiment --data_config piper_revo2_abs6 --port 5654 > $D/server.log 2>&1 < /dev/null &
SRV=$!; for i in $(seq 1 120); do ss -ltn | grep -q ":5654 " && break; sleep 5; done
evalset $E/v6ne40k_strict 5654; kill $SRV
log "all done"; touch $D/CHAIN_DONE
