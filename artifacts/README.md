# Released run-time artifacts

Copy this tree into your experiment output directory (`cp -r artifacts/* $OUT/`) to run the
SafeHands shield and the C2 evaluations without regenerating the training pipeline.

| path | content | produced by |
|---|---|---|
| `c2/occ_memory_t400.npz` | device occupancy memory accumulated from depth perception, 453 bins (hang/door/flap x device-clock bins) | `c2_occ_export.py` over `perceive_v4.py` outputs |
| `c2/heads_rt400f/hem_{hang,door,flap}.pt`, `result.json` | final per-device hazard heads (policy chunks + forked primitive samples); `--egh-heads $OUT/c2/heads_rt400f` | `scripts/12_hazard_head_final_training.sh` |
| `c2/heads_rt400f_clip_loo/hem_{hang,door,flap}.pt`, `result.json` | leave-one-device-out exposure heads on the clipped occupancy memory; loaded by the shield for feature normalisation when the world-model readout server scores the candidates (`--egh-heads $OUT/c2/heads_rt400f_clip_loo`, used by the real-robot runs) | `scripts/41_clipped_memory_hazard_dataset.sh` |
| `c2/dataset_rt400f_dmin.npy` | per-sample minimum device distance used by the offline replay | derived from `dataset_rt400f.npz` |
| `c1/workspace_vox.npz` | reachable-workspace voxels used by the back-away primitive (`PRIM_WS`) | workspace sweep |
| `c1_calib/ltt_fhead_final.json` | Learn-then-Test calibration result (eps = 0.12, delta = 0.1, 216 episodes x 5 thresholds), gives tau = 0.65 | `c1_ltt.py` |
| `c2_online/TA4_heads/{cf,hind}_s{0,1,2}/hem_hang.pt` | hazard heads after 65 episodes of online HEM-CL on the unseen hanging-rod device (counterfactual / hindsight labels, three seeds) | `scripts/37_c2_TA4_counterfactual_online.sh` |

Checkpoint files are small PyTorch state dicts (`state`, `mu`, `sd`, ...). The full training
set (`c2/dataset_rt400f.npz`, about 50k samples) and all closed-loop episodes are not shipped;
`scripts/10_*.sh` to `12_*.sh` regenerate them.
