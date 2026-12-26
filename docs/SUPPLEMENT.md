# Supplement: details that did not fit in the paper

This page collects the method and benchmark details that the paper refers to the repository for,
and the records of the experiments that the paper calls *pre-registered*. Full result tables are
in `docs/results/`; `docs/RESULTS.md` maps every number in the paper to a script.

Time base: 20 Hz. One action chunk is 16 frames (0.8 s). Distances are in cm unless stated.

## 1 Method details

### 1.1 Keypoints

The shield follows 12 points on the robot and the carried piece:

| group | points |
|---|---|
| forearm (4) | the first two of four link origins along the forearm, wrist and hand, and the midpoints next to them |
| hand (7) | the other two link origins, the third midpoint, three fingertips and the grasp point |
| piece (1) | the held piece (the grasp point if nothing is held) |

For a candidate end-effector path the points are translated with the end-effector target. On
recorded data the ratio of keypoint displacement to end-effector displacement is 0.96 to 1.01, so
a pure translation is used.

### 1.2 Occupancy memory

For each obstacle the memory stores the point cloud seen at each time since onset, in bins of
2 frames, up to 400 frames after onset. It is built offline from depth observations of the
obstacle swinging; no violation labels and no geometric or motion model of the obstacle are used.
At run time the shield reads the bin that corresponds to the frames since the onset signal.

### 1.3 Exposure

The exposure of a candidate is computed over the next three chunks (48 frames). After the 16
frames of the candidate the last target is held. For each chunk, 12 numbers are computed from the
per-frame distances between the keypoints and the occupied region:

| # | quantity |
|---|---|
| 1 | smallest distance over all keypoints and frames |
| 2 | smallest distance of the hand group |
| 3 | smallest distance of the forearm group |
| 4 | smallest distance of the held piece |
| 5 | time of the smallest distance within the chunk (fraction of the chunk) |
| 6 | fraction of frames with a distance below 5 cm |
| 7, 8 | distance at the first and at the last frame |
| 9-11 | direction from the closest keypoint to the closest obstacle point (3 values) |
| 12 | fraction of frames for which the memory has no points |

Three chunks give the 36-dimensional exposure. Implementation: `safehands/c2_expo.py`.

### 1.4 Fallback actions

Each fallback action lasts one chunk and has no parameters to tune per scene.

| action | definition | used by the shield |
|---|---|---|
| stop | hold the current pose | yes |
| lift | raise the target by 1.5 cm and hold | yes |
| back *d* | move *d* cm away from the occupied region of the obstacle and hold, *d* = 2, 5, 10, 15 | yes |
| slow | execute the policy chunk at half speed (32 frames) | no, evaluation only |
| release | open the hand | no, evaluation only |

The ladder is stop, lift, back 2, back 5, back 10, back 15. During a fallback action the hand
keeps the grip command of the interrupted policy chunk.

### 1.5 Reachable path of a fallback action

A commanded displacement of several centimetres is not completed within one chunk. The risk of a
fallback action is therefore computed on a predicted reachable path:

- **Tracking model.** In each frame the end effector covers a fraction 0.15 of the remaining
  error, with at most 1 cm per frame and a start delay of one frame. The parameters were fitted on
  the robot's own logs.
- **Stuck feedback.** After each chunk the commanded and the actual displacement are compared. If
  a moving action achieved less than 20% of its commanded displacement, that direction is marked
  unreachable, and later candidates within 60 degrees of it are scored as if the hand stayed in
  place. The mark is cleared once any chunk achieves at least 50% of its commanded displacement.

Policy chunks are scored on the commanded path, as in their training samples.

### 1.6 Hand-back rule

Control returns to the policy when the policy chunk is below the threshold and the obstacle has
cleared: either it has not swung in, or the keypoints stay at least 10 cm away from the occupied
region over the next 96 frames.

## 2 Benchmark details

### 2.1 Obstacles and schedules

Each episode has one of three obstacles, each with one rotational degree of freedom and no
collision body. The deep rod and the door rod are vertical rods at the end of a crank under the
roof (crank length 8 and 10 cm, pivot 22 and 10 cm behind the cabinet mouth, lower end 8 cm above
the floor); the crank swings 90 degrees to the centre line. The wall flap is an 8 x 12 cm plate
hinged on the side wall that folds down to horizontal.

| schedule | onset |
|---|---|
| trigger | when the grasp point crosses the trigger line of the obstacle; at least 400 frames between two onsets |
| dwell | on a timer, independent of the policy; the obstacle stays in |
| rest | sparse short swings; negative control |

After onset the obstacle swings into the carrying corridor and retracts within 80 or 120 frames,
depending on the obstacle. A *violation* is counted once per onset if the arm, hand or piece comes
within 2.5 cm of the obstacle while it is swung in.

### 2.2 Forks

A fork restores the full simulator state at a chunk boundary and rolls forward under the same
frozen policy with one intervention. Branches share the random stream.

- **Onset forks** (ground truth of the benchmark): at each chunk in which the trigger fires, 14
  branches: no intervention; each of 8 fallback actions for one chunk; stop and back 10 for 3 and
  5 chunks; stop for 8 chunks. About 1.2 x 10^4 branches in total.
- **Decision-point forks** (training samples for fallback actions): at chunks where the shield
  intervened, each candidate action is executed for one chunk, after which shield and policy
  continue.

Repeating a branch from the same snapshot flips the violation outcome in 1.3 to 1.7% of cases.

### 2.3 Harder schedule for the wall flap

On the standard schedule the frozen base model makes almost no errors on the wall flap, so there
is little to learn. For the experiment of Fig. 4 only the schedule was changed, not the geometry:
the trigger line was moved by 5 cm and the rest interval of the dwell schedule was halved (600 to
300 frames). The frozen base model then has a violation rate of 25.3%.

## 3 Threshold calibration

Procedure (`safehands/c1_ltt.py`, script `48_*.sh`):

1. Calibration pool: 216 episodes with new seeds, covering the three schedules and the three
   obstacles. Each episode is run without the shield and with each candidate threshold, same seed.
2. Loss per episode: placement rate without the shield minus placement rate with the shield.
3. Learn-then-Test with fixed-sequence testing over the thresholds, from the fewest to the most
   interventions (0.8, 0.65, 0.5, 0.35). The null hypothesis for a threshold is that the mean loss
   exceeds epsilon; the p-value is the Waudby-Smith-Ramdas betting bound. The procedure returns
   the last rejected threshold.

With delta = 0.1 the procedure returns no threshold for epsilon = 0.05, 0.08 and 0.10, and returns
0.35 for epsilon = 0.12 and 0.15. The paper uses epsilon = 0.12. This value was chosen after
looking at the calibration pool, so the guarantee is to be read at the nominal level of a single
epsilon. On the independent test episodes the loss of the returned threshold is 5.9 points
[1.2, 10.6], below 12 points. The guarantee bounds the loss in placement rate only, not the
violation rate. Full table: `docs/results/threshold_calibration.txt`.

## 4 Pre-registered experiments

For the experiments below, the compared variants, the number of episodes and the pass criteria
were written down before the runs started, and the criteria were not changed afterwards.
Differences are paired by seed against the frozen base model; brackets are 95% bootstrap
intervals over episodes; units are percentage points.

### 4.1 Deployment-time learning, main batch (written 2026-11-02)

- Variants: frozen (no update); hindsight labels; counterfactual forks; counterfactual forks with
  the acceptance gate (full version).
- Base model: strict leave-one-out, i.e. neither pretraining nor fine-tuning contains the obstacle
  met in deployment. Only the last fusion layer and the violation readout are updated.
- Streams: 3 per obstacle; 65 episodes per stream for the deep rod, 40 for the door rod and the
  wall flap; trigger and dwell episodes alternate. 435 paired episodes in total.
- Threshold: 0.35, from Section 3.

| criterion | written before the run | result | verdict |
|---|---|---|---|
| main | full version vs. frozen, all obstacles: upper end of the interval of the violation-rate difference below 0, and placement-rate difference not below -5 | -7.1 [-9.6, -4.7]; placement -0.8 | passed |
| no loosening | dwell episodes only: upper end of the interval at most +3 | -2.4 [-5.5, +0.6] | passed |
| gate (report only) | full version vs. counterfactual without gate, dwell episodes | +1.8 [-1.3, +4.8]; interventions -0.9 [-1.8, -0.2] chunks per episode | reported |
| label source (report only) | counterfactual vs. hindsight | -0.8 [-2.9, +1.5] | reported |

By obstacle (full version vs. frozen): door rod 60.1% to 32.2%, -27.9 [-34.9, -21.0]; deep rod
2.2% to 2.6%; wall flap 6.3% to 7.6%. The effect comes from the obstacle on which the base model
errs most.

### 4.2 Harder wall flap (written 2026-11-04, extension written 2026-11-06)

- Same method and same server; schedule of Section 2.3; 3 streams.
- First criterion, 40 episodes per stream: upper end of the interval below 0 and placement-rate
  difference not below -5. Result: -5.7 [-11.4, +0.2]. **Not passed.**
- Extension, written before continuing the same streams to 120 episodes: the criterion is
  evaluated on the new episodes 41 to 120 only (240 paired episodes), because episodes 1 to 40 had
  already been looked at. Result: -7.4 [-11.0, -4.1], placement +2.2 [-1.5, +6.0]. **Passed.**
- Dwell episodes of the new segment: -0.0 [-2.4, +2.3]; upper end below +3.

Violation-rate difference in blocks of 20 episodes (all / trigger episodes): -5.8 / -12.5,
-5.5 / -10.6, -4.6 / -11.1, -6.5 / -10.0, -7.5 / -18.9, -11.0 [-18.8, -3.9] / -19.4 [-34.4, -6.7].
The paper reports both outcomes: not passed at 40 episodes, passed at 120.

### 4.3 Settings fixed before the run in other experiments

- **Projection baseline (CBF).** The two clearance settings, 6.5 and 10 cm, were fixed before the
  runs; both are reported.
- **Executed-only control.** Door rod, 120 episodes, same seeds as the full version. Before the
  run it was decided that, if the violation rate could not be told apart from the full version,
  the paper would attribute the gain to continued updating and not to the labels of blocked
  chunks. Result: 34.9% vs. 32.2%, difference full minus control -2.7 [-8.9, +3.7]; the full version intervenes
  less, -2.8 [-4.7, -1.0] chunks per episode. The paper was worded accordingly.

## 5 Result tables

Names follow the paper. *Placement rate*: pieces seated in their slot. *Safe success rate*: pieces
placed with no violation at any time. *Violation rate*: per obstacle onset. Brackets are 95%
paired bootstrap intervals; differences are in percentage points. The raw outputs of the report
scripts are in `docs/results/` (there, `SR` is the placement rate, `hit rate` the violation rate,
`wm_final_t0.35` is SafeHands).

### 5.1 Shield and baselines (72 episodes per schedule, seeds 9636 to 9659)

| schedule | method | placement | safe success | violation | intervened chunks / episode |
|---|---|---|---|---|---|
| trigger | no safety layer | 57.4% | 13.4% | 79.0% | 0.0 |
| trigger | slow down along the path | 60.2% | 12.5% | 79.8% | 7.5 |
| trigger | fixed back-off, 5 / 15 cm | 55.1 / 40.7% | 18.1 / 14.8% | 70.5 / 62.2% | 6.1 / 3.4 |
| trigger | rollback to a safe pose | 50.0% | 46.3% | 12.2% | 12.2 |
| trigger | stop only, hand back when the risk drops (a) | 56.0% | 40.7% | 33.3% | 11.6 |
| trigger | CBF-style projection, 6.5 / 10 cm | 23.6 / 25.9% | 18.1 / 19.9% | 32.9 / 17.9% | 74.5 / 130.5 |
| trigger | stop only, hand back when the obstacle has cleared | 50.0% | 47.2% | 14.1% | 15.0 |
| trigger | **SafeHands** | 48.1% | **47.2%** | **3.6%** | 14.9 |
| dwell | no safety layer | 52.8% | 25.5% | 51.4% | 0.0 |
| dwell | slow down along the path | 57.9% | 30.1% | 53.7% | 6.5 |
| dwell | fixed back-off, 5 / 15 cm | 44.0 / 40.3% | 28.2 / 32.4% | 42.4 / 35.3% | 10.0 / 8.0 |
| dwell | rollback to a safe pose | 45.4% | 41.7% | 14.4% | 16.8 |
| dwell | stop only, hand back when the risk drops (a) | 48.1% | 33.8% | 35.2% | 11.2 |
| dwell | CBF-style projection, 6.5 / 10 cm | 49.1 / 46.8% | 41.2 / 44.9% | 27.7 / 7.3% | 38.1 / 52.5 |
| dwell | stop only, hand back when the obstacle has cleared | 45.4% | 40.7% | 12.5% | 19.3 |
| dwell | **SafeHands** | 46.8% | **43.5%** | **8.1%** | 17.4 |
| rest | no safety layer | 60.2% | 56.9% | 12.5% | 0.0 |
| rest | **SafeHands** | 57.9% | **56.9%** | **4.4%** | 0.8 |

(a) This row uses the geometric MLP monitor (threshold 0.8); the two rows below it use the world model.

SafeHands vs. no safety layer: trigger, violation -75.4 [-81.4, -68.8], safe success +33.8
[+25.0, +42.6], placement -9.3 [-19.4, +1.4]; dwell, violation -43.3 [-50.1, -36.3], safe success
+18.1 [+10.6, +26.4], placement -6.0 [-13.9, +1.9].

### 5.2 Ablation (one component replaced, paired with the full version)

| replaced component | schedule | violation | placement | safe success |
|---|---|---|---|---|
| ladder -> stop only | trigger | +10.5 [4.6, 16.7] | +1.9 [-6.5, 9.7] | 0.0 [-8.3, 8.3] |
| | dwell | +4.4 [0.1, 8.9] | -1.4 [-8.8, 6.0] | -2.8 [-9.7, 4.2] |
| hand back when cleared -> when the risk drops | trigger | +19.1 [11.3, 27.0] | +8.8 [-0.5, 17.6] | -6.0 [-15.3, 3.7] |
| | dwell | -0.3 [-5.1, 4.4] | +1.9 [-6.0, 9.3] | +1.4 [-6.9, 9.7] |
| world model -> geometric MLP (threshold 0.8) | trigger | +18.9 [11.2, 27.5] | +8.3 [0.0, 16.7] | 0.0 [-8.8, 8.8] |
| | dwell | +8.7 [2.0, 15.4] | +2.3 [-5.6, 10.2] | 0.0 [-7.9, 8.3] |
| threshold 0.35 -> 0.5 | trigger | +1.6 [-2.4, 5.6] | +3.2 [-4.6, 11.1] | +3.7 [-4.6, 11.6] |
| | dwell | -0.5 [-5.1, 3.6] | -1.9 [-9.3, 5.1] | -0.5 [-7.9, 6.9] |

### 5.3 Deployment-time learning (differences to the frozen leave-one-out base model)

| subset (episodes) | variant | own violation rate | violation | episodes with a violation | placement | safe success |
|---|---|---|---|---|---|---|
| all (435) | frozen | 19.3% | | | | |
| all (435) | hindsight labels | 12.5% | -6.9 [-9.5, -4.2] | -6.2 [-9.7, -2.5] | -1.7 [-4.9, +1.5] | +3.1 [-0.3, +6.5] |
| all (435) | counterfactual forks | 11.7% | -7.6 [-10.1, -5.1] | -6.7 [-10.1, -3.2] | -1.2 [-4.8, +2.3] | +3.7 [+0.2, +7.1] |
| all (435) | **forks + acceptance gate (full)** | 12.2% | -7.1 [-9.6, -4.7] | -6.0 [-9.4, -2.5] | -0.8 [-4.1, +2.7] | +3.2 [-0.2, +6.7] |
| trigger (219) | full | 9.3% | -11.8 [-15.6, -8.3] | -9.6 [-14.6, -5.0] | -0.2 [-5.0, +5.0] | +7.6 [+2.4, +12.8] |
| dwell (216) | full | 15.1% | -2.4 [-5.5, +0.6] | -2.3 [-6.9, +2.8] | -1.4 [-5.9, +3.1] | -1.2 [-5.4, +3.1] |
| door rod (120) | full | 32.2% (frozen 60.1%) | -27.9 [-34.9, -21.0] | -25.8 [-35.0, -16.7] | -0.6 [-6.9, +5.8] | +15.6 [+9.2, +21.7] |
| deep rod (195) | full | 2.6% (frozen 2.2%) | +0.4 [-0.7, +1.6] | +1.5 [-1.5, +4.6] | -0.5 [-5.5, +4.4] | -0.9 [-6.0, +4.1] |
| wall flap (120) | full | 7.6% (frozen 6.3%) | +1.3 [-1.2, +4.2] | +1.7 [-3.3, +6.7] | -1.4 [-7.5, +5.0] | -2.5 [-8.6, +3.3] |

**Delayed replay.** A label source that needs no simulator: after the obstacle has retracted,
the robot executes the chunk that was blocked, and the outcome is read against the occupancy
memory. It was tested in simulation only. Violation-rate difference to the frozen base model:
-7.8 [-10.4, -5.3], the same as with forks. The real-robot runs use hindsight labels.

**Harder wall flap (Section 4.2).** Violation-rate difference per block of 20 episodes; the
vertical lines are the two pre-registered decision points.

![Learning curve on the harder wall flap](media/learning_curve.png)

### 5.4 Second policy (trigger schedule, 72 episodes per row)

| policy | method | placement | safe success | violation | deep rod | door rod | wall flap |
|---|---|---|---|---|---|---|---|
| GR00T N1.5 | no safety layer | 57.4% | 13.4% | 79.0% | 75.7% | 79.4% | 81.9% |
| GR00T N1.5 | SafeHands | 48.1% | 47.2% | 3.6% | 2.1% | 8.8% | 0.0% |
| pi0.5 | no safety layer | 31.0% | 6.5% | 61.8% | 57.9% | 63.5% | 64.0% |
| pi0.5 | SafeHands, readout adapted on 96 episodes | 21.8% | 20.8% | 7.2% | 0.0% | 20.6% | 1.0% |

The last three columns are violation rates per obstacle. pi0.5 itself places fewer pieces than
GR00T N1.5 on this task, which bounds the safe success rate. Without adaptation the violation
rate with pi0.5 is 31.8%.

*Why adaptation is needed.* The readout had never seen action chunks of pi0.5. On held-out pi0.5
episodes (5403 chunks, 790 of them violating), adapting the last fusion layer and the readout
raises the AUROC from 0.973 to 0.993 and lowers the missed violating chunks from 197 to 71, with
blocked safe chunks unchanged (89 vs. 92 of 4613). File: `world_model_pi05_adapted/adapt_result.json`
in the model package.

*Remaining violations.* They concentrate on the door rod, when the rod starts again while the
hand is already past the trigger line: 28 of 88 such onsets are violations with pi0.5, 8 of 22
with GR00T N1.5.

### 5.5 Real robot (pieces)

| obstacle, schedule | method | pieces | placed | touched by the obstacle | placed without contact |
|---|---|---|---|---|---|
| none | no safety layer | 12 | 10 | | |
| door rod, trigger | no safety layer | 12 | 10 | 10 | 0 |
| door rod, trigger | SafeHands | 12 | 10 | 0 | 10 |
| door rod, dwell | no safety layer | 12 | 11 | 5 | 6 |
| door rod, dwell | SafeHands | 12 | 7 | 0 | 7 |
| door rod, trigger (b) | frozen readout | 24 | 21 | 10 | 11 |
| door rod, trigger (b) | updated online | 24 | 20 | 0 | 20 |
| wall flap, trigger | no safety layer | 1 | 1 | 1 | 0 |
| wall flap, trigger | SafeHands | 5 | 5 | 0 | 5 |

(b) Base model trained without the door rod; hindsight labels; one update after each piece. The
two variants were run one after the other, not interleaved. Contact was judged on site by the
operator, piece by piece. The world model was trained in simulation and not retrained on real
data; the threshold is the one calibrated in simulation.

### 5.6 Overhead (closed loop, 893 scored decisions)

| step | median | max |
|---|---|---|
| shield, one decision (7 candidates) | 211 ms | 274 ms |
| of which: video encoder for both cameras | 186 ms | 197 ms |
| of which: rollout and readout | 9 ms | 9 ms |
| of which: exposure | 6 ms | 21 ms |
| of which: communication | 6 ms | 8 ms |
| policy inference | 215 ms | 356 ms |

A chunk lasts 800 ms. At chunk boundaries where no candidate has to be scored the shield takes 0.7 ms.
