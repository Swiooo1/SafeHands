#!/bin/bash
# Real-robot fine-tuning, final version ("v14", 2026-11-25) -> checkpoint $GROOT_RUNS/ft_cotrain_1125d, the policy used in all real-robot experiments.
# Co-training of the simulation v7 dataset with the curated real demonstration set (118 episodes: 105 of session 1124 + 48 with random piece order of session 1125, 35 dropped by quality rules).
# Recipe: labels with light hand look-ahead for opening only, stay-in-place position labels before grasp / release, no hand state in the policy input + end-effector pose noise std 0.1
# (data config piper_revo2_abs6_nh), instruction paraphrase augmentation 50 %, instruction dropout 15 % (slot-free sentence, used for slot guidance at inference).
# The two datasets are not weighted by episode count (--no-balance-dataset-weights -> each dataset gets half of the samples), i.e. the real data is up-weighted about 13x. 10000 steps, saved every 2500.
# Usage: systemd-run --user --unit ft_cotrain_1125d bash real/run_ft_cotrain_chain_v14.sh      (or run it directly; it is resumable)
set -u
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
D=$OUT/ft_cotrain_1125d; mkdir -p $D
DS_SIM=$OUT/lerobot/piper_cavity_v7; DS_REAL=$OUT/lerobot/piper_real_1125d; MERGED=$MODELS/GR00T-N1.5-3B-v7merged; RUN=$GROOT_RUNS/ft_cotrain_1125d
log() { echo "=== $* $(date '+%m-%d %H:%M') ===" >> $D/chain.log; }
if [ ! -f $D/EXPORT_OK ]; then
  rm -rf "${DS_REAL:?}"; $GPY $REAL_DIR/export_lerobot_real.py --src $REAL_DATA/1125_curated --hand-la-steps 8 --hand-la-open-only 1 --keep-preclose-win 1.0 --keep-preopen-win 0.5 --instr-aug 0.5 --instr-null 0.15 --out $DS_REAL > $D/export.log 2>&1 && [ -f $DS_REAL/meta/info.json ] && touch $D/EXPORT_OK
  log "export $(tail -1 $D/export.log)"
fi
[ -f $D/EXPORT_OK ] && [ -f $DS_SIM/meta/info.json ] && [ -f $MERGED/config.json ] || { log "inputs missing"; exit 1; }
cd $GROOT_DIR; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1; RES=""; ls -d $RUN/checkpoint-* > /dev/null 2>&1 && RES="--resume"
log "finetune ft_cotrain_1125d start (v14: sim v7 + curated real set of 118 episodes; no hand state input + eef pose noise std 0.1 (data_config piper_revo2_abs6_nh) + instruction paraphrase 50% + instruction dropout 15%, equal dataset weight, base=v7merged, 10000 steps)"
$GPY scripts/gr00t_finetune.py --dataset-path $DS_SIM $DS_REAL --data-config piper_revo2_abs6_nh --embodiment-tag new_embodiment --num-gpus 1 --batch-size 4 --gradient-accumulation-steps 4 \
  --max-steps 10000 --save-steps 2500 --output-dir $RUN --base-model-path $MERGED $RES --no-balance-dataset-weights \
  --lora-rank 32 --lora-alpha 64 --lora-full-model --no-tune-diffusion-model --report-to tensorboard --dataloader-num-workers 8 >> $D/ft.log 2>&1
log "finetune EXIT=$?"
