#!/bin/bash
# Runs automatically after the co-training chain (run_ft_cotrain_chain_v14.sh): offline self-check of checkpoint-10000 -> start the inference service (VLA_PORT, default 5658).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
D=$OUT/ft_cotrain_1125d; VLA_PORT=${VLA_PORT:-5658}
until grep -q "finetune EXIT" $D/chain.log 2>/dev/null; do sleep 60; done
echo "=== post: $(tail -1 $D/chain.log) $(date '+%m-%d %H:%M')" >> $D/post.log
CK=$GROOT_RUNS/ft_cotrain_1125d/checkpoint-10000
[ -f $CK/adapter_model.safetensors ] || { echo "no checkpoint-10000" >> $D/post.log; exit 1; }
cd $GROOT_DIR; HF_HUB_OFFLINE=1 timeout 900 $GPY $REAL_DIR/offline_check_real.py --model $CK --data $OUT/lerobot/piper_real_1125d --trajs 0 30 60 --steps 400 2>&1 | grep -E "error" >> $D/post.log
systemctl --user stop vla_real_srv_v14 2>/dev/null; sleep 5; systemctl --user reset-failed vla_real_srv_v14 2>/dev/null
systemd-run --user --unit vla_real_srv_v14 --working-directory=$GROOT_DIR -E HF_HUB_OFFLINE=1 -p StandardOutput=append:$D/server.log -p StandardError=inherit $GPY scripts/inference_service.py --server --model_path $CK --embodiment_tag new_embodiment --data_config piper_revo2_abs6_nh --port $VLA_PORT
sleep 90; ss -ltn | grep -q ":$VLA_PORT " && echo "server up $VLA_PORT $(date '+%H:%M')" >> $D/post.log || echo "server not up" >> $D/post.log
