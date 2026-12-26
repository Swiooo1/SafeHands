# Isaac-GR00T modifications

The protected policy is a frozen NVIDIA GR00T N1.5 fine-tuned head served by the
upstream `scripts/inference_service.py`. We do not redistribute Isaac-GR00T; clone it
and apply our patch:

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T.git third_party/Isaac-GR00T
cd third_party/Isaac-GR00T
git checkout 4af2b62          # commit the patch was made against
git apply ../isaac_gr00t/safehands_gr00t_changes.patch
pip install -e .              # inside the GR00T conda environment
```

What the patch adds (all additive; upstream behaviour is unchanged when the new
request fields are absent):

| file | change | used by |
|---|---|---|
| `gr00t/experiment/data_config.py` | PiPER + Revo2 data configs; the paper uses `piper_revo2_abs6` (9-D absolute arm pose with 6-D rotation + 6-D hand) | fine-tuning and serving |
| `gr00t/eval/robot.py` | request fields `seed` and `noise_scale` fix the diffusion noise for reproducible, seed-paired rollouts | every closed-loop experiment |
| `gr00t/model/action_head/flow_matching_action_head.py` | global `NOISE_SCALE` multiplier on the initial noise | candidate-diversity analysis (C1-A) |
| `gr00t/model/gr00t_n1.py`, `gr00t/model/policy.py` | return the masked-mean backbone latent with the action | SAFE-style latent failure-detection baseline |

The modality file for the LeRobot dataset is `safehands/groot_config/piper_revo2_abs6__modality.json`;
copy it to `<dataset>/meta/modality.json` (scripts 01 and 02 do this after the export).

Verify the patched install before running experiments:

```bash
python -c "from gr00t.experiment.data_config import DATA_CONFIG_MAP; print('piper_revo2_abs6' in DATA_CONFIG_MAP)"
```
