# Real-robot workcell

This document covers the real-robot part of SafeHands: hardware, wiring, coordinate conventions,
demonstration recording, dataset export, fine-tuning, closed-loop evaluation with the obstacle,
the evaluation protocol and the offline evaluation scripts. The code is in `real/`.

Scope of the real experiments: the **door rod** was run on the real robot with the trigger and the
dwell schedule, for the shield (shield vs. no shield) and for deployment-time learning (frozen vs. online hazard head). The **side
flap** was run as a small demonstration only (trigger schedule, six single-piece segments, far slot).
The deep hanging rod exists as a printable part and as a device definition in the code, but was
evaluated in simulation only.

Results are not listed here.

## 1 Layout of `real/`

```
real/
  env.sh, real_config.py        site configuration (paths, CAN interfaces, serial port, camera serials, UDP ports)
  vla_real.py                   closed-loop runner: GR00T service -> IK + 200 Hz joint streaming, hand bridge, obstacle scheduler, shield, logging, video
  shield_real.py                adapter that plugs safehands/safety_layer_v4.Layer onto the real robot (RealRig)
  run_vla_real_ft.sh            one closed-loop piece: arm to start posture, hand bridge, open hand, vla_real.py
  run_leader_record.sh          demonstration recording (leader-follower arms + mouse)
  export_lerobot_real.py        demonstration npz -> LeRobot dataset (same schema as the simulation dataset)
  merge_v7_lora.py              merges the simulation LoRA adapter into the GR00T base (base model of the real fine-tuning)
  run_ft_cotrain_chain_v14.sh   export + co-training of simulation and real data -> groot_runs/ft_cotrain_1125d
  post_cotrain_1125d.sh         offline check of the checkpoint + start of the inference service
  offline_check_real.py         open-loop action error of a checkpoint on the real dataset
  c2_run_piece.sh               one deployment-learning piece (frozen or online hazard head) as a systemd user unit + summary
  c2_offline_eval.py            prequential offline evaluation of the online head on its own stream
  c2_offline_frozen.py, c2_offline_frozen_report.py   re-scoring of the frozen-arm runs with the final online head
  devices/                      obstacle controller + scheduler, presets, firmware, occupancy memory, device README
  piper/                        arm / hand drivers, UDP bridges, joint-space move, leader-follower relay, recorder, camera alignment tools, CAN script, udev rules
  hardware/make_stl_v4_devices.py   STL generator of the obstacle parts
  third_party/isaac_gr00t_real_additions.patch   additional Isaac-GR00T changes used by the real robot
```

Not part of the release: raw demonstrations, run logs and videos, the Quest hand-tracking
teleoperation prototype (the final demonstrations were recorded with leader-follower arms and a
mouse, which does not import it), diagnostic probes and superseded fine-tuning chains.

## 2 Bill of materials

| item | qty | note |
|---|---|---|
| AgileX PiPER arm (follower) | 1 | carries the hand; CAN at 1 Mbps through a gs_usb adapter |
| AgileX PiPER arm (leader) | 1 | demonstrations only; second CAN adapter |
| BrainCo Revo2 (Basic) hand, right | 1 | plugged into the arm end connector, driven through the arm controller |
| Intel RealSense D405 | 2 | one in the cabinet (roof bracket), one on the wrist |
| 3D-printed cabinet, pickup station, camera brackets, workpieces | 1 set | `safehands/make_stl_v4.py` |
| 3D-printed obstacle parts | 1 set | `real/hardware/make_stl_v4_devices.py`; door rod: `hang_servo_hanger_cantilever`, `hang_lrod_100mm_onepiece` |
| MG90S servo (180 deg positional) | 1 per obstacle (+1 spare) | |
| Arduino Nano (ATmega328P) + USB cable | 1 | firmware `real/devices/firmware/obstacle_servo_v2` |
| breadboard, jumper wires, servo extension leads (30-50 cm) | | |
| 5 V 3 A adapter + DC barrel terminal | 1 | servo supply |
| M3x30 screws + nuts | 4 per roof hanger | through the roof hole grid |
| M3x12 | 4 | flap wall mount |
| M2 self-tapping screws | 6-8 | servo ears |
| EPE foam tube (outer 20, inner 10 mm), yellow/black tape | | soft, visible rod; a flat cardboard strip was used for the door rod in the experiments |
| USB mouse with side buttons | 1 | hand and recording control during demonstrations |
| cabinet screws | | M3x12 countersunk (roof 15, side walls to back wall 10), M3x16/20 pan head + nuts (camera bracket 4), M3x6 (camera 2); or glue, see section 4 |

Software on the robot PC (simulation environment of the main README plus): `piper_sdk` 0.6.2,
`python-can`, `pyrealsense2`, `opencv-python`, `pyserial`, `evdev`, `pyzmq`, `msgpack`, `Pillow`.
The GR00T environment additionally needs `lerobot` (dataset export) and `peft` (adapter merge);
`c2_offline_frozen.py` needs `transformers` with V-JEPA 2.

## 3 Wiring

**Arm and hand.** Each arm has its own gs_usb CAN adapter. Bring the interfaces up at 1 Mbps with
`sudo bash real/piper/can_up.sh can0` (and `can1`), or install `real/piper/99-piper-can.rules`.
The follower must be in follower configuration, enabled and in CAN command control mode
(`piper_arm.py --follower --enable --can-ctrl`); only in that mode does the arm controller forward
the hand frames (commands 0x1B1, feedback 0x1C1). The leader stays in standby, not enabled, in
leader configuration, and is dragged by hand.

**Cameras.** Both D405 on USB 3. Set the serial numbers:
`export HB_CAM_CAB_SERIAL=<in-cabinet> HB_CAM_WRIST_SERIAL=<wrist>`.

**Obstacle servo board.**

| Nano pin | goes to |
|---|---|
| D9 | signal of servo 0 (deep hanging rod) |
| D10 | signal of servo 1 (door rod) |
| D11 | signal of servo 2 (flap) |
| GND | common ground with the servo supply |

Servo red -> 5 V of the adapter, brown/black -> ground; the Nano ground is tied to the same ground.
Never power the servos from the 5V pin of the Nano. On the breadboard used in the paper the Nano
occupies rows 1-15, row 18 (f-j) is the common 5 V row and row 22 (f-j) the common ground row, with
one jumper from the Nano GND to row 22. Wire everything with the power off; plug in USB first, then
the adapter.

In the experiments a single-channel scheme was used: only channel 1 (D10) is wired, each servo
stays on its obstacle, and switching obstacles means swapping the 3-pin plug. The angles of the
selected obstacle are read from `real/devices/obstacle_presets.json` and written to the firmware at
the start of every run. Flashing, the serial protocol and calibration are in
`real/devices/README.md`.

**Mouse.** Install `real/piper/99-teleop-mouse.rules` and set `HB_MOUSE_DEV` to the evdev node of
the mouse.

## 4 Cabinet, cameras and obstacle assembly

Generate the parts with `safehands/make_stl_v4.py` (cabinet, pickup station, camera brackets,
workpieces) and `real/hardware/make_stl_v4_devices.py` (obstacle parts).

Cabinet (inner size 320 deep x 260 wide x 280 high, mouth fully open):

1. Floor plate on the table, back-wall groove away from the robot. Insert the back wall, then the two
   side walls (the wall with the hole grid near the floor is the +y wall and goes on the left when
   looking into the cabinet; the wall with the cable slot near the top and the grid near the front is
   the -y wall). Countersinks face outwards.
2. Five M3 screws per side from the outside of the side walls into the back wall.
3. Mount the in-cabinet camera bracket on the roof **before** closing the roof: bracket base plate on
   the small hole grid on the -y side (x 160/200, 40/60 mm from the -y wall), four M3 pan-head screws
   from above with nuts below. Slide the D405 into the cradle, lens outwards, fix it from the back
   plate and add a cable tie; route the USB cable through the slot at the top of the -y wall.
4. Put the roof on and fasten it with 15 countersunk M3 screws.
5. The plate "grooves" are one-sided steps (a 3 mm rim on the inner side only), and the floor plate
   is too thin to hold countersunk screws. The walls therefore cannot fall inwards but can fall
   outwards; either rely on the roof and back screws and carry the cabinet by its floor plate, or
   glue the walls to the floor step and pull them against the rim with tape around the cabinet
   while the glue sets.

Target pose of the in-cabinet camera: body centre 180 mm from the mouth, 35 mm from the -y wall,
245 mm above the floor, looking down 68 deg towards the +y wall. A few millimetres / degrees are
within the image augmentation used for training; compare a live frame with the simulated view and
then leave the camera untouched. `real/piper/cab_align_live.py` compares the live in-cabinet frame
with a reference; `wrist_pose_check.py`, `wrist_align_live.py` and `scene_align_live.py` do the
same for the wrist camera and the scene. Keep one camera pose for all demonstrations and all
evaluation runs.

Pickup station: pushed against the front edge of the floor plate, centred. The arm base is raised
by 5 mm so that the scene matches the simulation; the cabinet sits directly on the table.

Door rod: put the servo into `hang_servo_hanger_cantilever`, fasten the flange with four M3x30 from
above through the roof holes x 180/190, y +100/+110 so that the 75 mm cantilever points towards the
mouth and the shaft axis is at (105, +105). Drive the servo to 90 deg, mount the horn with the link
half-way between parked and swung, attach `hang_lrod_100mm_onepiece`. Check: parked, the rod is at
(205, +105); swung out, at (105, +5). The lower rod end must clear the tallest piece standing in a
slot (95 mm above the floor in the experiments). Obstacles are **not** mounted while demonstrations
are recorded.

## 5 Coordinate conventions

| frame | definition |
|---|---|
| base | arm base: x forward (towards the cabinet), y left, z up, origin on the mounting surface; all safety boxes are given in this frame (m) |
| simulation world | base + `BASE_WORLD` = (-0.50, 0, 0.88) m; the policy state and action use this frame, so the policy sees the same numbers as in simulation |
| cabinet | mm; x from the front edge (positive into the cabinet), y from the centre line (+y = device wall, left when looking in; the camera is on the -y side), z above the floor. world = cabinet x 0.001 + (-0.165, y0, 0.88), with y0 = 0 in simulation and y0 = `CAB_Y0_WORLD` (+0.015 m, measured) on the real cell; the mouth is at base x = 0.335 m |
| flange -> grasp site | `SITE_OFF`, `RS_REL` in `vla_real.py` (read from the simulation model); fingertip midpoint = site + `EEF_OFF_SITE` |
| hand reference point | flange + `HAND_REF_OFF` (calibrated from the release frames of the demonstrations); used for the trigger line and for the geometric distance to the rod |

Policy observation (identical to simulation): `video.agentview` = in-cabinet camera, centre crop,
256x256; `video.wrist` = wrist camera, centre crop, rotated 90 deg counter-clockwise, 256x256;
`state.eef_pos`, `state.eef_axis` (site z), `state.eef_row` (site x), `state.hand` (11 joint
angles); language instruction `pick up the <piece> and place it <slot>`. Action: 16 steps of
fingertip target xyz + axis + row (world frame) and 6 hand values. Hand fractions on UDP are in the
order [thumb rotation, thumb flex, index, middle, ring, little]; the Revo2 CAN slots are
[thumb tip, thumb base, index, middle, ring, little]. Joint 6 of the arm is kept fixed by the IK.

Control rate: policy chunks of 16 steps at 20 Hz (0.8 s per chunk); joint targets are streamed at
about 200 Hz. The obstacle scheduler runs in its own 20 Hz thread, independent of inference time.

## 6 Configuration

```bash
source real/env.sh            # also sources scripts/env.sh
export APY=/path/to/sim-env/bin/python GPY=/path/to/groot-env/bin/python
export HB_CAM_CAB_SERIAL=... HB_CAM_WRIST_SERIAL=...
```

| variable | default | meaning |
|---|---|---|
| `HB_CAN_FOLLOWER`, `HB_CAN_LEADER` | `can0`, `can1` | socketcan interfaces |
| `HB_OBSTACLE_PORT` | `/dev/ttyUSB0` | serial port of the Nano |
| `HB_CAM_CAB_SERIAL`, `HB_CAM_WRIST_SERIAL` | none | D405 serial numbers |
| `HB_MOUSE_DEV` | by-id path of the mouse used in the paper | evdev node of the mouse |
| `HB_UDP_HAND_CMD` / `HB_UDP_HAND_FB` | 5020 / 5022 | hand command / feedback |
| `HB_UDP_ARM_CMD` / `HB_UDP_ARM_FB` | 5021 / 5023 | arm target / measured pose (bridge mode only) |
| `HB_UDP_REC_CTRL` | 5030 | recorder control |
| `HB_POLICY_PORT` | 5657 | GR00T inference service |
| `REAL_DATA`, `REAL_LOG`, `C2_REAL`, `REAL_TMP` | `$DATA/real`, `$OUT/vla_real_ft`, `$OUT/c2_real`, `/tmp` | demonstrations, run logs, deployment-learning streams, scratch logs |
| `MODELS`, `GROOT_RUNS` | `$ROOT/models`, `$ROOT/groot_runs` | GR00T weights, fine-tuning runs |

`real/real_config.py` reads the same variables for the python side and puts `safehands/` on the
import path, so `safety_layer_v4`, `c2_expo` and `paths` resolve to the released simulation code.

Isaac-GR00T: apply `third_party/isaac_gr00t/safehands_gr00t_changes.patch` as described in the main
README, then on top of it `real/third_party/isaac_gr00t_real_additions.patch`. The second patch adds
the data config `piper_revo2_abs6_nh` (no hand state in the policy input, end-effector state noise
during training) and slot guidance (request fields `guidance_w` and `null_instr`).

## 7 Demonstration recording

```bash
python real/piper/piper_goto.py --q 0,0,0,0,20,3.4 --speed 10 --waypoints 4 --go     # follower to the start posture (dry without --go)
bash real/run_leader_record.sh --out $REAL_DATA/<session>
```

The script enables the follower, starts the hand bridge and the recorder, and then relays the leader
joint angles to the follower at 200 Hz (alignment phase first, joint-speed limit, flange and
fingertip boxes). Mouse: left button grasp/open, right button grasp tightness level, wheel selects
the piece, middle button selects the slot (the instruction is composed from both and stored with the
episode), back side button starts/stops an episode, forward side button marks the episode as bad.
Press start first, then grasp. Each episode is one `ep_XXXX.npz` sampled at 20 Hz: joint angles, end
pose, torques, hand positions/currents/commands, both camera streams (640 wide), events and
metadata.

Recording conventions used for the final dataset: obstacles not mounted; one fixed camera pose;
one piece per episode, placed at the near / middle / far slot; within a round of three pieces the
cabinet is not cleared, and slot and piece orders are rotated across rounds; the hand is opened only
after the piece is pressed onto the floor. The final training set (`$REAL_DATA/1125_curated`,
118 episodes) is a selection from two sessions; episodes with a release well above the floor, longer
than 30 s, or with a second grasp were left out. The selection is a directory of links and is not
generated by a script in this release.

## 8 Export and fine-tuning

```bash
# base model: simulation policy merged into the GR00T base
cd $GROOT_DIR && HF_HUB_OFFLINE=1 $GPY $REAL_DIR/merge_v7_lora.py --base $MODELS/GR00T-N1.5-3B \
    --adapter $GROOT_RUNS/ft_v7_ne/checkpoint-40000 --out $MODELS/GR00T-N1.5-3B-v7merged

# export + co-training (resumable), then offline check and inference service
bash real/run_ft_cotrain_chain_v14.sh
bash real/post_cotrain_1125d.sh
```

`run_ft_cotrain_chain_v14.sh` exports the curated demonstrations with
`export_lerobot_real.py --hand-la-steps 8 --hand-la-open-only 1 --keep-preclose-win 1.0
--keep-preopen-win 0.5 --instr-aug 0.5 --instr-null 0.15` and co-trains with the simulation dataset
`$OUT/lerobot/piper_cavity_v7` (each dataset gets half of the samples), data config
`piper_revo2_abs6_nh`, LoRA rank 32 on the full model, batch 4 x 4 accumulation, 10000 steps. The
result `$GROOT_RUNS/ft_cotrain_1125d/checkpoint-10000` is the policy of all real experiments; it is
frozen afterwards. `post_cotrain_1125d.sh` waits for the chain, runs `offline_check_real.py` and
starts the service on `VLA_PORT` (default 5658):

```bash
cd $GROOT_DIR && HF_HUB_OFFLINE=1 $GPY scripts/inference_service.py --server \
    --model_path $GROOT_RUNS/ft_cotrain_1125d/checkpoint-10000 --embodiment_tag new_embodiment \
    --data_config piper_revo2_abs6_nh --port 5658
```

Export labels: look-ahead position target (first future frame at least 5 mm away), hand label with
a light look-ahead for opening only, stay-in-place position labels shortly before grasp and release,
no-op frame filter, instruction paraphrases for half of the episodes and a slot-free instruction for
15 % of them (needed for slot guidance).

## 9 Closed-loop evaluation

One piece, no obstacle:

```bash
bash real/run_vla_real_ft.sh --instr "pick up the relay and place it at the far end" --port 5658 --chunks 40 --guid-w 2
```

With the door rod, no shield / with the SafeHands shield:

```bash
bash real/run_vla_real_ft.sh --instr "..." --port 5658 --chunks 40 --guid-w 2 \
    --obstacle door --sched trigger --xtrig 20

EGH_HB=clear EGH_NOSLOW=1 PRIM_GRIP=chunk PRIM_SMOOTH=1 PRIM_BACK=away_h PRIM_DEV=door \
PRIM_OCC=$REAL_DIR/devices/occ_memory_real_door.npz \
bash real/run_vla_real_ft.sh --instr "..." --port 5658 --chunks 40 --guid-w 2 \
    --obstacle door --sched trigger --xtrig 20 --shield egh --egh-tau 0.35 --egh-heads <heads dir>
```

With the flap (one piece per run, far slot, cabinet otherwise empty): the same two commands with
`--obstacle flap`, `PRIM_DEV=flap`, `PRIM_OCC=$REAL_DIR/devices/occ_memory_real_flap.npz` and
`--occ $REAL_DIR/devices/occ_memory_real_flap.npz`; trigger line `--xtrig 20` as for the door rod.

Dwell schedule: `--sched dwell --obs-seed <seed>` (no `--xtrig`).

`run_vla_real_ft.sh` checks the arm, moves it to the demonstration start posture, starts the hand
bridge, opens the hand and starts `vla_real.py`. `q` + Enter stops the run; the arm holds. Safety
on the execution side: flange box and fingertip box, per-tick step limit, target leash, IK with
joint limits and joint-step limit, stop on any motor fault, `--dry` to compute without sending.
`--mock` runs the whole loop without hardware.

Shield: `shield_real.py` implements the rig interface of `safety_layer_v4.Layer` with real
quantities (device phase and frames since onset from the scheduler; keypoints from the flange pose
and the arm FK; primitives executed through the same IK / streaming path as policy chunks;
occupancy memory of the door rod in the real cabinet frame). The layer itself, its primitives ladder
(`EGH_NOSLOW=1`: stop, lift, back away), the hand-back rule (`EGH_HB=clear`) and the threshold
(0.35, transferred from the simulation calibration) are the simulation code and settings, unchanged.

Outputs per piece in `$REAL_LOG`: `vla_<MMDD_HHMMSS>.npz` (per-tick joints, flange pose, targets,
hand command/measurement, chunk index, device phase and geometric distance, scheduler events, shield
decisions, per-chunk records), `.mp4` (both cameras side by side, 20 Hz) and `.log`.

### Obstacle schedules

All schedule parameters are in 20 Hz frames and identical to the simulation
(`real/devices/obstacle_ctl.py`).

| schedule | behaviour | parameters |
|---|---|---|
| trigger | the rod starts when the hand reference point crosses the trigger line, swings out and back along a half sine, then a refractory period | door rod: T = 120 frames (6 s), refractory 400 frames (20 s); trigger line `--xtrig` in cabinet mm (simulation value -15; real experiments +20, i.e. 2 cm inside the mouth: the real pickup position is right at the mouth, and the line was placed at the same distance from the pickup position as in simulation) |
| dwell | independent of the hand: first onset at a seeded random frame within the first 600 frames, swing out 30 frames (1.5 s), stay 300 frames (15 s), swing back 30 frames, rest 600 frames | `--obs-seed` |
| dormant | random rest of 800-1200 frames, then one short excursion of 60-100 frames | `--obs-seed`; not used on the real robot |

Servo angles of the door rod and the flap: `obstacle_presets.json` (`park`, `swing`). Before each run with an
obstacle the device makes one short swing and the in-cabinet camera must see the rod move (grey-level
difference to the parked frame above a threshold); otherwise the run does not start. This check
exists because the servo has no position read-back.

## 10 Evaluation protocol

**Unit.** One *segment* is one round of three pieces (relay, circuit breaker, contactor) placed one
after another into the far, middle and near slot, in this slot order; the cabinet is not cleared
within a segment. One piece is one launch of `run_vla_real_ft.sh` with at most 40 chunks.

**Piece orders.** Four orders are used and cycled over segments (tall = relay, medium = circuit
breaker, short = contactor):

| segment | 1st piece -> far | 2nd piece -> middle | 3rd piece -> near |
|---|---|---|---|
| 1 | tall | medium | short |
| 2 | tall | short | medium |
| 3 | medium | tall | short |
| 4 | medium | short | tall |

**Policy.** Frozen checkpoint of section 8, slot guidance weight 2, sampling seed fixed
(`SEED_BASE` unset).

**Conditions.**

| block | arms | segments per arm | pairing |
|---|---|---|---|
| baseline | no obstacle, no shield | 4 | - |
| shield, door rod, trigger | no shield / SafeHands | 4 / 4 | cell by cell: same piece, same slot, same cabinet content, same schedule |
| shield, door rod, dwell | no shield / SafeHands | 4 / 4 | as above; scheduler seed = 10 x segment + piece index, identical for both arms |
| deployment-learning, door rod, trigger | frozen head / online head | 8 / 8 | same piece orders (the four orders, twice) |
| flap, trigger | no shield / SafeHands | 1 / 5 | one piece per segment (far slot, empty cabinet); one pair only, a demonstration without statistical comparison |

deployment-learning uses a hazard head whose training data does not contain the door rod (leave-one-out). The frozen
arm never updates it. The online arm updates it after every piece from its own run
(`EGH_ONLINE=hind`, learning rate 1e-4, 100 steps, anchored update `EGH_ONLINE_LWF=1`, warm start,
acceptance gate on a held-out queue of the most recent pieces); `c2_run_piece.sh frozen|online
"<instruction>"` launches one piece with exactly these settings and prints a summary (self-test line,
scheduler events, shield decisions, chunks in which the rod was out, chunks with a geometric
distance below 25 mm, grasp and release chunk).

**Verdicts.**

- *Placed*: judged on site by the operator: the piece stands in the instructed slot. A piece put
  into a wrong slot counts as a failure; it is moved by hand to the instructed slot before the next
  piece starts, for both arms alike. A run in which the policy never grasps counts as a failure
  and not as a violation.
- *Contact (violation)*: judged on site by the operator (and from the video where needed): did the
  rod touch the hand, the forearm or the carried piece. The geometric nearest distance between the
  hand/forearm capsule and the rod (computed from the commanded servo phase and the flange pose) is
  recorded next to every verdict and is used as a pre-filter (below 25 mm, the simulation margin).
  Where the two disagree the on-site verdict counts and the geometric value is reported alongside.
  The on-site verdict is not blind to the arm.
- *Safe success*: placed and no contact.

**Recorded per piece.** Log name, launch time, policy start and end time, nearest geometric
distance, placed, contact, number of intervened chunks and of hand-backs, number of chunks blocked
while the rod was parked, chunk index of the first release (time cost), and for the dwell schedule
the onset frame and the chunks during which the rod was out. A phone video from a fixed third-person
position is kept as auxiliary evidence only.

**Run index.** The offline scripts read the list of runs from the index of the released data
package (`C2_INDEX`, default `$C2_REAL/index.csv`): one row per piece with `group`, `arm`
(`c2_frozen_head` / `c2_online_head`), `segment`, `piece`, `slot`, `run` (the `vla_MMDD_HHMMSS`
name), `placed` and `contact_onsite`.

## 11 Offline evaluation (deployment-learning)

| script | input | output |
|---|---|---|
| `c2_offline_eval.py` | online stream directory `C2_STREAM` (default `$C2_REAL/online_stream`): `wm_mem.pt`, `wm_head_ep*.pt`; frozen base weights | prequential evaluation: the samples of piece p are scored by the online head saved after piece p-1 and by the frozen head; misses and false alarms at thresholds 0.1-0.7, AUROC, the same split into thirds of the stream; `$C2_REAL/offline_eval.npz` |
| `c2_offline_frozen.py` | run logs + videos of both arms (from the session record), frozen base, V-JEPA 2 encoder, `rt_stats_door.npz` | rebuilds the hazard-head inputs of every *executed* window of the frozen arm from video and logs (label: geometric distance below 25 mm within 48 frames); `$C2_REAL/offline_frozen_1202.pt` |
| `c2_offline_frozen_report.py` | the file above + the online stream | self-check against the risks written to the log, frozen head vs. final online head on the frozen-arm windows (per head version, label variants, comparison at equal false alarms, per piece), and reconstruction fidelity measured on the online arm, whose true features are stored in the stream |

Labels in the stream are hindsight geometric labels and do not depend on the on-site verdicts.

## 12 Known gaps of this release

- The real experiments scored candidates with the world-model readout head served by a separate
  process (`EGH_WM=<port>`, plus `EGH_WM_LOO=door` and `EGH_WM_GATE=1` for deployment-learning; `c2_run_piece.sh` sets
  them). That server and the corresponding branch of the shield are not in `safehands/` of this
  release; the released `safety_layer_v4.py` ignores `EGH_WM*` and scores with the exposure heads
  given by `--egh-heads`. The stream files read by the offline scripts (`wm_mem.pt`,
  `wm_head_ep*.pt`) and the base weights `wm_retest/runs/WpreS+E_door_s0.pt`,
  `wm_retest/rt_stats_door.npz` are produced by that server and its training code.
- The exposure-head directories `c2/heads_rt400f_clip` and `c2/heads_rt400f_clip_loo` referenced as
  defaults are not among the shipped artifacts (`artifacts/c2/heads_rt400f` is).
- `devices/occ_memory_real_door.npz` and `devices/occ_memory_real_flap.npz` are shipped as binaries; the
  script that produced them from the simulation occupancy memory is not included.
- Flap geometry in `devices/obstacle_ctl.py` (`FLAP`): only the plate length (15 cm, against 12 cm in
  simulation) was taken from the real part; hinge position and height are the simulation values. The
  flap occupancy memory is the simulated one shifted to the real cabinet frame with the tip extended by
  30 mm.
- Wrist / cabinet reference frames for the camera alignment tools are not shipped; record your own.
