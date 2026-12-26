# pi0.5 as a second protected policy (openpi)

The paper checks that the shield carries over to a policy with a different backbone and action
head: pi0.5 (openpi) is fine-tuned with LoRA on the same demonstrations as GR00T N1.5, frozen,
and served behind the GR00T ZMQ protocol, so the closed-loop runner and the shield are unchanged.
We do not redistribute openpi; clone it and apply our changes:

```bash
git clone https://github.com/Physical-Intelligence/openpi.git third_party/openpi/openpi
cd third_party/openpi/openpi
git checkout 215abfb                                  # commit the patch was made against
git apply ../openpi_piper.patch                       # data config + the train configs pi05_piper_lora / pi0_piper_lora
cp ../piper_policy.py src/openpi/policies/piper_policy.py
GIT_LFS_SKIP_SMUDGE=1 uv sync                         # openpi's own install (Python 3.11, JAX)
```

| file | content |
|---|---|
| `openpi_piper.patch` | `src/openpi/training/config.py`: `LeRobotPiperDataConfig` (only the 3 position dimensions of the 15-D absolute action are converted to deltas) and the train configs `pi05_piper_lora`, `pi0_piper_lora` (action horizon 16, LoRA on both experts) |
| `piper_policy.py` | input / output transforms: 20-D state, cabinet camera + wrist camera, 15-D action |
| `openpi_zmq_bridge.py` | serves an openpi checkpoint behind the GR00T ZMQ protocol of `safehands/v4_rig.Policy`; the flow-matching noise is drawn from the request seed, so episodes are reproducible and paired across arms |
| `openloop_check.py` | open-loop comparison of predicted and demonstrated chunks on dataset frames |
| `norm_stats_pi05_piper_lora.json` | normalisation statistics used for the paper runs (see below) |

## Fine-tuning

The dataset is the LeRobot v2.1 export of script 02 (`$OUT/lerobot/piper_cavity_v7`); link it as
`$HF_LEROBOT_HOME/local/piper_cavity_v7`.

```bash
export HF_LEROBOT_HOME=<dir containing local/piper_cavity_v7> OPENPI_DATA_HOME=<cache dir>
.venv/bin/python scripts/compute_norm_stats.py --config-name pi05_piper_lora --max-frames 60000
XLA_PYTHON_CLIENT_MEM_FRACTION=0.97 .venv/bin/python scripts/train.py pi05_piper_lora --exp-name=b16_15k \
  --overwrite --no-wandb-enabled --num-train-steps 15000 --log-interval 100 --save-interval 5000 \
  --batch-size 16 --num-workers 6
```

Normalisation: action dimensions 13 and 14 and state dimension 19 are almost constant in the
demonstrations, so their quantile range is close to zero. For the paper runs the range of these
three dimensions was widened by 0.5 on each side after `compute_norm_stats.py`; the resulting file
is `norm_stats_pi05_piper_lora.json` (copy it to
`assets/pi05_piper_lora/local/piper_cavity_v7/norm_stats.json` before training to reproduce the
runs exactly). Batch 16 with LoRA needs about 23.7 GB of GPU memory; the run took about 5 s per
step on the paper machine. The paper uses the checkpoint of step 14999.

## Serving and evaluation

```bash
.venv/bin/python <repo>/third_party/openpi/openpi_zmq_bridge.py --config pi05_piper_lora \
  --dir checkpoints/pi05_piper_lora/b16_15k/14999 --port 5680 [--selftest]
```

`scripts/51_second_policy_pi05.sh` runs the whole experiment: no-shield reference, 96 no-shield
episodes on new seeds, adaptation of the readout head and the last fusion layer
(`safehands/wm_adapt_{kp,feat,train}.py`), and the shielded evaluation with the adapted readout.
The world model, the fallback ladder, the hand-back rule and the threshold 0.35 are unchanged.
