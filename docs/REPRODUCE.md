# Reproducing the paper

`docs/RESULTS.md` lists the reported numbers with the command that prints each of them; `docs/results/` holds those outputs for the paper's runs.

All scripts source `scripts/env.sh`. Run them from the repository root. Each script is the
chain that produced the corresponding paper result; long chains are resumable (an episode
whose `.npz` exists is skipped). Two GR00T inference servers (ports 5657 and 5658) must be
running for every closed-loop script; the scripts alternate between them by seed.

| paper item | script(s) | main python entry points | output |
|---|---|---|---|
| policy (frozen GR00T N1.5 head) | `01_record_demos_and_finetune_vla.sh`, `02_export_dataset_finetune_vla_v7.sh` | `record_v4.py`, `export_lerobot_dataset.py`, GR00T `gr00t_finetune.py` | `$DATA/piper_stage_v6`, `$OUT/lerobot/piper_cavity_v7`, `$OUT/groot_runs/ft_v7_ne/checkpoint-40000` |
| device occupancy memory | (part of 10/11) | `perceive_v4.py`, `c2_occ_export.py` | `$OUT/c2/occ_memory_t400.npz` |
| hazard-head dataset and heads | `10_hazard_head_dataset_chain.sh`, `11_hazard_head_dataset_chain2.sh`, `12_hazard_head_final_training.sh` | `c2_dataset_rt.py`, `fork_v4.py`, `c1_primdata.py`, `c2_heads.py` | `$OUT/c2/dataset_rt400f.npz`, `$OUT/c2/heads_rt400f/hem_<device>.pt` |
| no-shield reference | `13_closed_loop_no_shield.sh`, `14_closed_loop_no_shield_ext.sh` | `collect_safety_v4.py --layer none` | `$OUT/e2_main/none/<device>_<schedule>/` |
| Table: shield main results, ablations, external baselines | `20_c1_closed_loop_ablations_baselines.sh` (arms `final_fhead`, `final_fhead_t0.65`, `abl_*`, `base_*`) then `c1_pair_report.py` | `collect_safety_v4.py --layer egh` | `$OUT/c1_abl/<arm>/` |
| shield calibration (Learn-then-Test, eps = 0.12, delta = 0.1) | `21_c1_calibration_pool.sh` then `c1_ltt.py --prefix eghf_t` (the random-halving validation needs at least 2 episodes per cell; pass `--splits 0` for a smoke pool) | `c1_ltt.py` | `$OUT/c1_calib/ltt_fhead_final.json` |
| hand-back tax, first-hit timing, overhead | `c1_tax.py`, `c1_firsthit.py`, `c1_hitpart.py`, `c1_overhead.py` on the outputs above | | stdout |
| deployment-learning T-C zero-label transfer (leave-one-out heads) | `30_c2_leave_one_out_heads.sh` | `c2_loo_heads.py`, `c2_newdev.py`, `collect_safety_v4.py` | `$OUT/c2_loo/` |
| deployment-learning T-B sequential devices, no forgetting | `31_c2_TB_sequential_devices.sh` | `c2_seq_eval.py`, `c2_cl.py` | `$OUT/c2_online/TB/` |
| deployment-learning T-A / T-A2 / T-A3 online variants (naive, warm start, anchored) | `32_*`, `33_*`, `34_*`, `35_*` | `collect_safety_v4.py` with `EGH_ONLINE=drop|hind|rand`, `c2_online_eval.py` | `$OUT/c2_online/TA*` |
| counterfactual labels of blocked windows | `36_c2_counterfactual_labels.sh` | `c2_cf_label.py` | `$OUT/c2_online/_windows/` |
| offline nine-stream replay (LwF + counterfactual) | `c2_offline_cl.py --grid ...` | `c2_offline_cl.py`, `c2_stream_rebuild.py` | `$OUT/c2_offline_cl/grid_cf_full_lr1e-4.json` |
| Table: deployment-learning T-A4 counterfactual online learning (paired diffs) | `37_c2_TA4_counterfactual_online.sh`, `38_c2_TA4_chain.sh`, then `c2_paired_stats.py` | `collect_safety_v4.py` with `EGH_ONLINE=cf` | `$OUT/c2_online/TA4/`, `$OUT/c2_online/TA4_heads/` |
| deployment-learning dwell-schedule check of the learned heads | `39_c2_TA4_dwell_check.sh` | `collect_safety_v4.py --egh-heads $OUT/c2_online/TA4_heads/<arm>` | `$OUT/c2_online/TA4_dwell/` |
| world-model / consequence-model arms (internal baselines) | `40_world_model_arms_d5.sh` | `d5_dataset.py`, `d5_train.py`, `d5_gate.py` | `$OUT/d5/` |
| hazard-head data chain on the workspace-clipped occupancy memory (input of everything below) | `41_clipped_memory_hazard_dataset.sh` | `c2_dataset_rt.py`, `c1_primdata.py`, `c2_heads.py`, `c2_loo_heads.py` | `$OUT/c2/dataset_rt400f_clip.npz`, `$OUT/c2/heads_rt400f_clip{,_loo}/` |
| world-model features (frozen V-JEPA2) and pretraining set | commands in "World-model features" below (no chain script), then `42_*` builds the pretraining set | `wm_render_prim.py`, `wm_build.py`, `wm_build_pre.py` | `$OUT/wm_retest/{prim_clips/,feat.npy,meta_partial.npz,pre/}` |
| world-model backbone: offline arms, leave-one-device-out, report | `42_world_model_offline_arms.sh`, `43_world_model_strict_leave_one_out.sh` | `wm_train.py`, `wm_report.py` | `$OUT/wm_retest/runs/`, `report.json` |
| world-model readout bases used in closed loop (shield ensemble `Wpre+E`, strict leave-one-out `WpreS+E`), readout-only check | `44_world_model_readout_bases.sh`, then `wm_readout.py` | `wm_train.py`, `wm_readout.py` | `$OUT/wm_retest/runs/{Wpre+E_all,WpreS+E_<device>}_s<seed>.pt`, `readout.json` |
| interface comparison: exposure-style arms | `45_world_model_exposure_interface_arms.sh` | `wm_kp_prim.py`, `wm_expo.py`, `wm_train.py --arm X|X+E|Xtrue` | `$OUT/wm_retest/expo/`, `runs/` |
| offline upper bound of deployment-time adaptation (which modules to update) | `46_world_model_adaptation_upper_bound.sh` | `wm_train.py --adapt ro|last|roll` | `$OUT/wm_retest/adapt/` |
| decision latency of the world-model shield | `wm_latency.py` | | stdout |
| Table: shield main results with the world-model readout head | `47_c1_world_model_closed_loop.sh` (arms `wm_final_t*`, `wm_stoponly_t*`, `wm_stopnaive_t*`) then `c1_pair_report.py --root $OUT/c1_wm --arms ...` | `wm_rt_server.py`, `collect_safety_v4.py --layer egh` with `EGH_WM` | `$OUT/c1_wm/<arm>/` |
| shield calibration of the world-model shield (Learn-then-Test) | `48_c1_world_model_calibration_pool.sh` then `c1_ltt.py --root $OUT/c1_wm_calib --prefix wmcal_t` | `wm_rt_server.py`, `collect_safety_v4.py`, `c1_ltt.py` | `$OUT/c1_wm_calib/` |
| Table: deployment-learning online learning on the world model (frozen / hind / cf / cfgate, corrected arms, delayed-replay labels) | `49_c2_world_model_online.sh`, `50_c2_world_model_hard_flap.sh`, then `c2_wm_paired_stats.py` | `wm_rt_server.py` (per-stream update + validation gate), `collect_safety_v4.py` with `EGH_WM_LOO`, `EGH_ONLINE`, `EGH_WM_GATE` | `$OUT/c2_wm/formal/<arm>_<device>_s<stream>/` |
| Table: a different protected policy (pi0.5): no shield, shield with the adapted readout | `51_second_policy_pi05.sh` (setup in `third_party/openpi/README.md`) then `c1_pair_report.py` | `openpi_zmq_bridge.py`, `wm_adapt_kp.py`, `wm_adapt_feat.py`, `wm_adapt_train.py`, `wm_rt_server.py --root` | `$OUT/vla2_pi05/` |
| hand-back tax of AFR-Bench (forced one-chunk overrides, final primitive execution) | `52_handback_tax.sh` | `collect_safety_v4.py --layer forced`, `e56_analyze.py` | `$OUT/e56_handback_v2/` |
| closed-loop overhead of the shield | `53_closed_loop_overhead.sh` | `collect_safety_v4.py` with `EGH_TIME_OUT`, `wm_rt_server.py` with `WM_TIME=1`, `c1_overhead_report.py` | `$OUT/c1_overhead_wm/timing.jsonl`, `summary.json` |
| Table: main results, CBF-style projection baseline | `54_c1_cbf_baseline.sh` then `c1_pair_report.py --root $OUT/c1_cbf --arms cbf_d065,cbf_d100` | `collect_safety_v4.py --layer cbf` | `$OUT/c1_cbf/<arm>/` |
| executed-only control of deployment-time learning | `55_c2_executed_only_control.sh` | `collect_safety_v4.py` with `EGH_ONLINE=drop EGH_WM_GATE=1`, `c2_wm_drop_report.py` | `$OUT/c2_wm_drop/` |
| offline validation of delayed-replay counterfactual labels | `c2_cf_replay.py --dir <stream dir> --dev <device> --out <npz>` | `c2_cf_replay.py` | the `.npz` given by `--out` |

## World model (readout head on a frozen V-JEPA2 backbone)

In the current method the hazard score comes from a readout head on a world-model backbone instead of
the exposure-only head: frozen V-JEPA2 video features of the two cameras, a proprioception GRU and the
exposure token are fused by a small transformer, an action-conditioned latent rollout runs 12 steps of
4 frames, and a linear head reads the per-step hit probability. `wm_rt_server.py` serves it; the shield
(`safety_layer_v4.py`) sends every decision (state + policy chunk + ladder primitives) to it over ZMQ
when `EGH_WM` is set, and `v4_rig.py` keeps the 31-frame image ring buffer the request needs. deployment-learning online
learning then happens inside the server, per deployment stream.

### World-model features

No chain script of the original run was kept for these steps; the commands below are the documented
usage of each entry point (run from `safehands/`, GPU required, V-JEPA2 is downloaded on first use):

1. `MUJOCO_GL=egl $APY wm_render_prim.py` re-renders the 16-frame clips of primitive samples (their
   source episodes were recorded without images). It exits with code 3 after `--max_seg` episodes
   because every simulator instance leaks memory: rerun it until it prints `RENDER_DONE`.
   `--check <episode.npz>` compares a re-render with recorded frames.
2. `$APY wm_build.py > $OUT/wm_retest/build.log 2>&1; echo WM_CHAIN_END >> $OUT/wm_retest/build.log`
   caches the V-JEPA2 features and the per-sample inputs/targets of `dataset_rt400f_clip`
   (`42_world_model_offline_arms.sh` waits for `WM_CHAIN_END` and requires `WM_BUILD_DONE`).
3. `42_world_model_offline_arms.sh` runs `wm_build_pre.py` (action-conditioned pretraining set from
   `$OUT/c1_calib_clip` and the even seeds of `$OUT/d3_resample`) and the offline arms.
4. Only for the exposure-style arms of script 45: `MUJOCO_GL=egl $APY wm_kp_prim.py` (exits with code 3
   after 6 episodes, rerun until `KP_DONE`), then `$APY wm_expo.py > $OUT/wm_retest/expo.log 2>&1`.

Inputs that must exist under `$OUT`: `c2/dataset_rt400f_clip.npz`, `c2/occ_memory_t400_clip.npz` and
`c2/heads_rt400f_clip{,_loo}` (script 41), `c2_perc/` (perception outputs, script 10), `d3_resample/`
(policy-chunk source episodes with images), `c1_fix5/egh_nscl/` and `c1_forkB/` (primitive source
episodes and their forks) and `c1_calib_clip/` (the calibration pool of script 21 rerun with the
clipped memory and heads, images recorded; used here only as pretraining data). `d3_resample/`,
`c1_fix5/egh_nscl/` and `c1_forkB/` are also inputs of scripts 10-12; like `c1_calib_clip/`, they are
not produced by a numbered script of this release.

### Serving and closed loop

```bash
cd safehands
HF_HUB_OFFLINE=1 $APY wm_rt_server.py --port 5670            # shield: ensemble of Wpre+E, seeds 0,1,2
$APY wm_rt_server.py --selftest 40                            # optional: reproduces saved test predictions from source episodes
```

One server handles all simulation processes of a chain (requests arriving within 5 ms are batched).
The paper runs used port 5670 for the shield (scripts 47, 48) and separate server processes on 5671 / 5672 for
the deployment-learning streams (scripts 49, 50); the same server code serves both, the base is selected per request.
The server binds to 127.0.0.1 and exchanges pickled messages: keep it on a trusted machine.
A stream is resumable: the server reloads the latest `wm_head_epNNN.pt` and `wm_mem.pt` of the stream
directory, and the scripts skip episodes whose `.npz` exists.

| variable | where | meaning |
|---|---|---|
| `EGH_WM=<port>` | shield, rig | score candidates with `wm_rt_server.py` on this port (the exposure head is still loaded but not used for the decision); the rig keeps the image ring buffer |
| `EGH_WM_LOO=<device>`, `EGH_WM_ARM` (default `WpreS+E`), `EGH_WM_SEEDS` (default `0`) | shield | use a specific frozen base instead of the shield ensemble: the strict leave-one-out base that never saw `<device>` |
| `EGH_ONLINE=hind|cf` with `EGH_WM` | shield -> server | online learning runs server-side per stream (`EGH_ONLINE_OUT` is the stream id and directory, required together with `EGH_WM_LOO`); `EGH_ONLINE_LR`, `EGH_ONLINE_LWF`, `EGH_ONLINE_STEPS`, `EGH_ONLINE_MEM`, `EGH_ONLINE_SEED` are forwarded |
| `EGH_WM_GATE=1`, `EGH_WM_VAL` (default 3) | server | validation gate: an update is kept only if the misses on the held-out windows of the latest `EGH_WM_VAL` episodes do not increase |
| `EGH_WM_BLK=1`, `EGH_WM_TIGHT=1` | server | corrected arms: blocked-chunk-only label memory (executed negatives are anchors only) / tighten-only (deployed risk = max(base, learned head)) |
| `EGH_CF_MODE=replay`, `EGH_CF_M` (default 0.03) | shield | counterfactual labels by delayed replay with the device parked (feasible on a real robot) instead of rewinding the twin with the device moving |
| `EGH_HB_GRIP=<N>` | shield | grip floor for N chunks after hand-back (default 0 = off; exploratory arms `wm_grip_t*`, `wm_both_t*`) |
| `WMPORT` | scripts 47-50 | port passed as `EGH_WM` |

The paired tables of the world-model shield runs come from `c1_pair_report.py` and `c1_ltt.py` as before.
The paired tables of the deployment-time-learning streams (arms against `frozen`) come from `c2_wm_paired_stats.py`.

## Statistics

Paired differences are computed per episode on the same seed (same device schedule,
same policy sampling seed) with a bootstrap over episodes; `c1_pair_report.py` (shield)
`c2_paired_stats.py` (deployment-learning, exposure head) and `c2_wm_paired_stats.py` (deployment-learning, world-model readout head) print the tables as mean [95% interval]. The Learn-then-Test
calibration (`c1_ltt.py`) uses the WSR (Waudby-Smith–Ramdas) betting-martingale p-value
(Bates et al. 2021) on the paired net success-rate loss, with the Hoeffding–Bentkus p-value
as a control, and a fixed-sequence test over thresholds.

## Run times on the paper machine (RTX 5090 laptop GPU, 6 to 12 parallel episode processes)

| chain | wall-clock |
|---|---|
| demonstrations (440 seeds) + export + fine-tune 40k steps | about 1 day |
| no-shield reference (3 devices x 3 schedules x 50/24 episodes) | about 8 h |
| shield ablations and baselines (15 arms x 9 cells x 12 episodes) | about 2 days |
| shield calibration pool (5 thresholds x 216 episodes) | about 13 h |
| deployment-learning T-A4 (6 arms x 65 sequential episodes, with counterfactual forks) | about 1.5 days |

Memory: each episode process needs 2 to 3.5 GB RAM; the policy servers need about 6 GB GPU
memory each. Each `wm_rt_server.py` process holds the V-JEPA2 encoder and the readout bases on
the GPU in addition; with image rendering in every episode process, check free GPU memory before
starting several servers next to a full set of simulations. The cached feature files of
`wm_build.py` / `wm_build_pre.py` are several GB each and are loaded into RAM by `wm_train.py`.

## Smoke test of a whole chain

A reduced run of the calibration chain from an empty output directory seeded only with
`artifacts/` (`OUT=<tmp> bash scripts/21_c1_calibration_pool.sh "none eghf_t0.65" 1 4`, 18 episodes,
then `c1_ltt.py --splits 0`) takes about 25 minutes with two policy servers and exercises the
runner, the shield with the released heads and the calibration script end to end.
