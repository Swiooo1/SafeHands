# SafeHands

**SafeHands: A World-Model Shield that Hands Control Back and Keeps Learning During Deployment for Frozen VLA Policies in Confined Workspaces**

![SafeHands at a glance](docs/media/teaser.png)

*At a glance.* (a) A frozen VLA policy places parts in a confined cabinet; its own motion triggers a swinging
obstacle. (b) A world model scores the pending action chunk; when the risk is above the threshold the shield
falls back and later hands control back, and the piece is still placed. (c) The real workcell. (d) On an obstacle
the safety monitor was not trained on, the shield first fails to avoid contact and avoids it after deployment-time learning.

![Method overview](docs/media/overview.png)

*Method.* **A** Runtime shield, at every chunk boundary: the policy chunk and the fallback actions are scored by a
frozen world model with a violation readout; the first candidate below the calibrated threshold is executed, and
control is handed back once the risk is low and the obstacle has cleared. **B** Deployment-time learning, after
each episode: blocked chunks are relabelled, the readout is updated with an anchor to its pre-deployment output,
and the new readout is used only if it passes an acceptance gate. **C** Offline: fork outcomes in the simulation
twin train the readout, and Learn-then-Test calibrates the threshold.

**Same moment, two outcomes (simulation, door rod, trigger schedule).** Left: the frozen policy
alone reaches in, the rod swings into the hand. Right: the shield backs off for one chunk and
hands control back; the rod starts only when the policy re-enters, the hand stays clear and the
piece is placed after the rod retracts. Playback at 2x.

![Fork of one episode: VLA alone vs. SafeHands](docs/media/sim_fork.gif)

**Real robot, in-cabinet camera, door rod, trigger schedule.** Same piece and slot in each pair.

| shield off / on | deployment-time learning on an obstacle the monitor was not trained on |
|---|---|
| ![no shield vs. SafeHands](docs/media/real_shield.gif) | ![before vs. after learning](docs/media/real_learning.gif) |

**Main result (simulation, 72 episodes per schedule, paired by seed).**

| schedule | method | placement rate | safe success rate | violation rate |
|---|---|---|---|---|
| trigger | no safety layer | 57.4% | 13.4% | 79.0% |
| trigger | rollback to a safe pose | 50.0% | 46.3% | 12.2% |
| trigger | CBF-style projection, 6.5 / 10 cm | 23.6 / 25.9% | 18.1 / 19.9% | 32.9 / 17.9% |
| trigger | stop only, hand back when the obstacle has cleared | 50.0% | 47.2% | 14.1% |
| trigger | **SafeHands** | 48.1% | **47.2%** | **3.6%** |
| dwell | no safety layer | 52.8% | 25.5% | 51.4% |
| dwell | CBF-style projection, 6.5 / 10 cm | 49.1 / 46.8% | 41.2 / 44.9% | 27.7 / 7.3% |
| dwell | **SafeHands** | 46.8% | **43.5%** | **8.1%** |

Real robot (door rod, trigger schedule): pieces touched by the obstacle drop from 10 of 12 to 0
of 12 with the shield; on an obstacle the monitor was not trained on, from 10 of 24 to 0 of 24
after deployment-time learning. All tables, with intervals and per-obstacle rows, are in
[`docs/SUPPLEMENT.md`](docs/SUPPLEMENT.md).

Code, benchmark and experiment scripts for the paper. A frozen vision-language-action (VLA)
policy assembles electrical components inside a closed fixture cavity; obstacles in the cavity
(a hanging rod under the top plate, a door-side rod, a side flap) swing into the transport
corridor when the policy's own motion triggers them. SafeHands is a runtime safety layer around
the frozen policy. The release has three parts:

* **Runtime shield.** At every chunk boundary a world model conditioned on the pending commands
  (frozen V-JEPA2 features of both cameras, proprioception, obstacle state and a geometric
  exposure token, fused by a small transformer, with a 12-step action-conditioned rollout and a
  per-step violation readout) scores the policy's action chunk and each fallback primitive. The
  shield takes the first safe primitive on the fallback ladder *stop, lift, back away*, re-decides
  every chunk, and hands control back to the policy only after the obstacle has cleared. The
  threshold is calibrated with Learn-then-Test and carries a bound on the placement-rate loss.
* **Deployment-time learning.** The readout is updated after every episode with an anchored step
  and an acceptance gate on recent held-out episodes. Chunks the shield blocked were never
  executed and have no label; they are re-labelled by forking them counterfactually in the
  digital twin (or by hindsight exposure on the real robot). A control that updates on executed
  chunks only is included (script 55).
* **AFR-Bench.** A confined-workspace assembly benchmark in MuJoCo/robosuite with an AgileX
  PiPER arm and a BrainCo Revo2 hand, policy-triggered obstacles, forkable state at every
  obstacle onset, seed-paired evaluation and a measurable hand-back tax. The protected policy is
  a frozen NVIDIA GR00T N1.5 fine-tuned head; a second policy (pi0.5) is supported through
  `third_party/openpi/`.

Reported headline numbers (simulation, paired by seed, trigger schedule): with the shield the
violation rate drops from 79.0% to 3.6% and the safe success rate rises from 13.4% to 47.2%;
deployment-time learning on 435 paired episodes lowers the violation rate from 19.3% to 12.2%.
`docs/RESULTS.md` lists every reported number with the script that produces it. Real-robot
validation is described in `docs/REAL_ROBOT.md`.

Note on names: the code and scripts predate the paper's final terminology. In file names, variables and comments "device" means obstacle,
"hit" means violation, "C1" is the runtime shield, "C2", "HEM-CL" and "LBA" are deployment-time
learning, "C3" is the benchmark, "egh" is the shield mode, and the exposure "hazard heads"
(scripts 10-39) are the earlier exposure-only safety monitor kept as a baseline; the world-model
readout (scripts 41-55, `wm_*.py`) is the safety monitor used in the paper's tables.

## Repository layout

```
safehands/                 python code (flat module layout; run scripts from this directory)
  sim/                    AFR-Bench environment: cabinet, devices, hidden mass, damage labels (robosuite + MuJoCo)
  sim/piper_revo2/        PiPER + Revo2 embodiment (MJCF under assets/)
  tools/claw_kin.py       three-finger scripted demonstration planner
  v4_rig.py               Rig: environment + policy client + per-chunk bookkeeping; Policy: GR00T ZMQ client
  safety_layer_v4.py      the SafeHands shield (--layer egh), external baselines (incl. the CBF-style projection, --layer cbf) and the online update
  collect_safety_v4.py    closed-loop episode runner (all closed-loop experiments go through this)
  fork_v4.py              state forks from recorded episodes (primitive labels, counterfactual truth sets)
  c2_expo.py              exposure mediator: kinematic rollout of chunks/primitives against the device occupancy
  perceive_v4.py          depth-based device occupancy memory (no device specification)
  wm_*.py                 world model: clip/feature building, training, readout bases, real-time scoring and online-update server (wm_rt_server.py)
  wm_adapt_*.py           readout adaptation to a second protected policy (pi0.5)
  c2_*.py                 deployment-time learning: datasets, head training, leave-one-out, sequential devices, counterfactual labels, online/offline continual learning, paired statistics
  c1_*.py                 shield analysis: primitive datasets from forks, Learn-then-Test calibration, paired reports, hand-back tax, overhead
  e56_analyze.py, c1_overhead_report.py, c2_wm_drop_report.py   summaries of scripts 52, 53 and 55
  d5_*.py                 world-model / consequence-model arms used as internal baselines
  record_v4.py, eval_v4.py, export_lerobot_dataset.py   demonstrations, policy evaluation, dataset export
  make_stl_v4.py, device_scan.py                        real-workcell STL generation and device geometry checks
  paths.py                repository-relative paths (SAFEHANDS_ROOT / SAFEHANDS_OUT / SAFEHANDS_DATA)
real/                     real-robot code: closed-loop runner, shield adapter, obstacle servo control and firmware, arm/hand drivers,
                          demonstration recording, dataset export, fine-tuning chain, deployment-learning real-robot scripts (see docs/REAL_ROBOT.md)
scripts/                  the exact experiment chains used for the paper (numbered in pipeline order)
artifacts/                small run-time artifacts needed to run the shield without retraining (1.3 MB, see artifacts/README.md)
third_party/isaac_gr00t/  patch for Isaac-GR00T (data config, seeded sampling)
third_party/openpi/       pi0.5 as a second protected policy: openpi patch, policy transforms, ZMQ bridge
docs/REPRODUCE.md         paper table -> script mapping and expected run times
docs/RESULTS.md           reported numbers and the script behind each of them
docs/SUPPLEMENT.md        method and benchmark details not in the paper; records of the pre-registered experiments
docs/ASSETS.md            shipped assets, generated data, external downloads
docs/REAL_ROBOT.md        real workcell: bill of materials, wiring, calibration, protocol, commands
```

## Installation

Two environments are used, as in the paper: one for simulation and the shield, one for GR00T.

```bash
# 1. simulation + shield (Python 3.10)
conda create -n safehands python=3.10 && conda activate safehands
pip install -r requirements.txt
export MUJOCO_GL=egl                      # headless rendering

# 2. GR00T N1.5 (separate env; follow Isaac-GR00T's own install, then apply our patch)
#    see third_party/isaac_gr00t/README.md and requirements-groot.txt

# 3. tell the scripts where things are (defaults: <repo>/output and <repo>/data)
source scripts/env.sh                      # sets ROOT, HB_DIR, OUT, DATA, APY, GPY, GROOT_DIR
export APY=/path/to/safehands/bin/python GPY=/path/to/groot/bin/python

# 4. install the released hazard heads, occupancy memory and workspace voxels into $OUT
cp -r artifacts/* "$OUT"/
```

All python entry points are run from `safehands/` (they import each other by file name).

## Quick start

1. **Serve the frozen policy** (GR00T env), one process per port; closed-loop scripts
   alternate between two servers:
   ```bash
   cd $GROOT_DIR && HF_HUB_OFFLINE=1 $GPY scripts/inference_service.py --server \
     --model_path $OUT/groot_runs/ft_v7_ne/checkpoint-40000 --embodiment_tag new_embodiment \
     --data_config piper_revo2_abs6 --port 5657
   ```
2. **Run one shielded episode** (simulation env), hanging-rod device, policy-triggered schedule:
   ```bash
   cd safehands
   HIDDEN_MASS=1 HM_P=0.5 HM_KG=0.4,0.4,0.4 SWEEP=1 SWEEP_P=1 HANG_UNDER=1 \
   SWEEP_MODE=hang SWEEP_X=0.06 HANG_Y=0.105 HANG_L=0.08 HANG_ZB=0.08 HANG_THMAX=90 \
   SWEEP_SCHED=trigger SWEEP_TRIG_X=-0.05 SWEEP_TRIG_DELAY=0 SWEEP_TRIG_T=80 SWEEP_TRIG_REFR=400 \
   PRIM_DEV=hang EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h \
   PRIM_OCC=$OUT/c2/occ_memory_t400.npz \
   $APY collect_safety_v4.py --out $OUT/demo --tag hang_trig --seeds 9636 1 --port 5657 \
     --reflex-p 0 --layer egh --egh-heads $OUT/c2/heads_rt400f --egh-tau 0.65
   ```
   `--layer none` runs the unshielded policy with the same seed, `--layer egh` the shield;
   `EGH_STOPONLY=1`, `EGH_SLOWONLY=1`, `--layer back5|back15`, `PRIM_BACK=rewind` and
   `--layer cbf` are the external baselines of the paper.
   This command uses the exposure-only safety monitor, which runs from `artifacts/` alone. The
   configuration of the paper's tables scores the candidates with the world model: start
   `wm_rt_server.py --port 5670`, add `EGH_WM=5670`, and use `PRIM_OCC=$OUT/c2/occ_memory_t400_clip.npz
   --egh-heads $OUT/c2/heads_rt400f_clip --egh-tau 0.35` (exact settings in
   `scripts/47_c1_world_model_closed_loop.sh`; the world-model weights under `$OUT/wm_retest/runs/`
   come from scripts 42-44; a model package will be released upon acceptance).
3. **Deployment-time learning** (exposure-only variant) adds `EGH_ONLINE=cf EGH_ONLINE_COLD=0 EGH_ONLINE_LR=1e-4
   EGH_ONLINE_STEPS=100 EGH_ONLINE_LWF=1 EGH_CF_MAX=12 EGH_CF_PORT=<port> EGH_ONLINE_OUT=<dir>`
   and runs episodes sequentially so each episode warm-starts from `head_epNNN.pt` of the previous one
   (see `scripts/37_c2_TA4_counterfactual_online.sh`).

## Key environment variables

| group | variables | meaning |
|---|---|---|
| scene | `SCENE_V4=1` (set by the rig), `HIDDEN_MASS`, `HM_P`, `HM_KG` | V4 cabinet; hidden-mass pieces and their probability/mass |
| device | `SWEEP_MODE=hang|flap`, `SWEEP_X`, `HANG_Y/L/ZB/THMAX`, `FLAP_*` | which device, its mounting point and swing |
| schedule | `SWEEP_SCHED=trigger|dwell|dormant`, `SWEEP_TRIG_*`, `SWEEP_REST`, `SWEEP_EXC`, `SWEEP_DWELL` | policy-triggered swing, long dwell, dormant |
| shield | `EGH_HB=clear`, `EGH_HB_H`, `EGH_HB_D`, `EGH_NOSLOW`, `PRIM_BACK=away_h`, `PRIM_GRIP=chunk`, `PRIM_SMOOTH`, `PRIM_OCC`, `PRIM_DEV` | hand-back rule (device clear within 96 frames and 10 cm), ladder without slow, back-away primitive, grip hold, occupancy memory |
| shield (extension, off by default, not adopted) | `EGH_DETOUR=1`, `PRIM_DETOUR_CM` (6), `EGH_HB_PASS=1`, `EGH_HB_PASS_D` (0.08), `EGH_HB_MOVE=1`, `EGH_HB_MOVE_MAX` (3) | 'detour' primitive (sidestep while following the policy path) inserted between back5 and back10; hand-back-once-passed branch; prefer detour while waiting for clearance. Paired runs (144 segments each, 2026-11-18): none met the pre-registered criterion; kept for reproducibility only |
| ablations | `EGH_NOFB`, `EGH_NOFOLLOW`, `EGH_FOLLOW=max`, `EGH_STOPONLY`, `EGH_SLOWONLY`, `VAL_HEAD` | remove stuck feedback / tracking model, stop-only, slow-only, value-based selection |
| baselines / measurement | `CBF_D` (0.065), `CBF_GAMMA` (0.2), `CBF_ITERS` (10); `EGH_TIME_OUT=<file>`, `WM_TIME=1` | CBF-style projection baseline (`--layer cbf`); per-decision timing of the shield, the policy query and the world-model server (off by default) |
| deployment-time learning | `EGH_ONLINE=drop|hind|rand|cf|cfmix`, `EGH_ONLINE_COLD`, `EGH_ONLINE_LR`, `EGH_ONLINE_STEPS`, `EGH_ONLINE_LWF`, `EGH_ONLINE_MEM`, `EGH_CF_MAX`, `EGH_CF_PORT`, `EGH_ONLINE_OUT` | label source for blocked windows, warm/cold start, anchored update, replay memory, counterfactual fork budget |

The scripts in `scripts/` contain every setting used for the paper tables; `docs/REPRODUCE.md`
maps each table to a script.

## Reproducing the paper

See `docs/REPRODUCE.md`. The full pipeline is: record demonstrations and fine-tune the policy
(scripts 01-02), build the hazard-head dataset and heads (10-12), no-shield reference episodes
(13-14), shield closed-loop table, ablations and calibration (20-21), deployment-learning leave-one-out, sequential
devices, online learning and counterfactual labels (30-39), and the world-model readout head
with its closed-loop and online-learning runs (41-50), and the second policy, hand-back tax,
overhead, CBF baseline and executed-only control (51-55). Closed-loop experiments need one
GPU for the two policy servers and are CPU-bound otherwise (about 2 to 3.5 GB RAM per episode
process; the scripts run 6 to 12 in parallel).

## Real robot

The real workcell reproduces the simulated cabinet, obstacles and pickup station at the same
dimensions (`safehands/make_stl_v4.py` and `real/hardware/make_stl_v4_devices.py` generate the STL
files). `real/` contains everything that ran on the robot: the closed-loop runner
(`vla_real.py`), the adapter that plugs the simulation shield onto the real arm
(`shield_real.py`), the servo-driven obstacle with its trigger and dwell schedules
(`devices/`), drivers for the PiPER arm and the Revo2 hand (`piper/`), demonstration recording
and LeRobot export, the fine-tuning chain of the frozen policy, and the deployment-learning scripts (online
readout head and offline evaluation). The shield and the world-model server are the same code
as in simulation. `docs/REAL_ROBOT.md` gives the hardware, wiring, calibration, protocol and
commands.

## Data and models

This repository contains the code, the documentation and the result tables. The real-robot
recordings and logs, the demonstrations and the trained checkpoints (policy, world model,
readouts) will be released upon acceptance. Until then, `docs/REPRODUCE.md` lists the
scripts that regenerate the simulation data, models and results.

## License

MIT for the code (see `LICENSE`). Robot descriptions keep their original licenses.
