#!/bin/bash
# SafeHands paper, LeRobot export + GR00T N1.5 fine-tuning (v7 = the VLA policy used in all experiments).
# Re-exports the v6 raw demonstrations with no-op frame filtering (export_lerobot_dataset.py), fine-tunes GR00T N1.5
# (ft_v7_ne, 40k steps, LoRA) and runs the strict closed-loop evaluation on three start conditions (port 5655).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# v7 chain (2026-10-07): no re-recording; v6 raw episodes exported with no-op frame filtering -> wait for a free GPU (no inference_service / collect_safety)
#   -> fine-tune ft_v7_ne 40k -> strict evaluation (port 5655); resumable.
D=$OUT/v7_rec; E=$OUT/v4_eval
RAW=$DATA/piper_stage_v6; DS=$OUT/lerobot/piper_cavity_v7
mkdir -p $D
log() { echo "=== $* $(date '+%m-%d %H:%M') ===" >> $D/chain.log; }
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
# export (v6 raw episodes, no-op frames filtered)
if [ ! -f $D/EXPORT_OK ]; then
  rm -rf "${DS:?}"; EXPORT_ROOT=$DS $GPY $HB_DIR/export_lerobot_dataset.py $RAW > $D/export.log 2>&1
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
# optional job control on a shared GPU: wait until no inference service / safety-data collection is running (the GPU was collecting safety data during the day)
until [ -z "$(ps -eo cmd | grep -v grep | grep -E 'inference_service.py|collect_safety_v4.py')" ]; do sleep 60; done; log "GPU idle, starting fine-tuning"
# (5) fine-tuning
RUN=$ROOT/groot_runs/ft_v7_ne
if [ ! -f $RUN/checkpoint-40000/adapter_model.safetensors ]; then
  cd $GROOT_DIR; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1; RES=""; ls -d $RUN/checkpoint-* > /dev/null 2>&1 && RES="--resume"
  log "fine-tuning ft_v7_ne started"
  $GPY scripts/gr00t_finetune.py --dataset-path $DS --data-config piper_revo2_abs6 --embodiment-tag new_embodiment --num-gpus 1 --batch-size 4 --gradient-accumulation-steps 4 \
    --max-steps 40000 --save-steps 5000 --output-dir $RUN --base-model-path $ROOT/models/GR00T-N1.5-3B $RES \
    --lora-rank 32 --lora-alpha 64 --lora-full-model --no-tune-diffusion-model --report-to tensorboard --dataloader-num-workers 8 >> $D/ft_v7_ne.log 2>&1
  log "fine-tuning finished EXIT=$?"
fi
[ -f $RUN/checkpoint-40000/adapter_model.safetensors ] || { log "checkpoint-40000 not produced, stopping (no evaluation)"; exit 1; }
# (6) v7 strict evaluation
cd $GROOT_DIR
HF_HUB_OFFLINE=1 nohup $GPY scripts/inference_service.py --server --model_path $RUN/checkpoint-40000 --embodiment_tag new_embodiment --data_config piper_revo2_abs6 --port 5655 > $D/server.log 2>&1 < /dev/null &
SRV=$!; for i in $(seq 1 120); do ss -ltn | grep -q ":5655 " && break; sleep 5; done
evalset $E/v7ne40k_strict 5655; kill $SRV
log "all done"; touch $D/CHAIN_DONE
