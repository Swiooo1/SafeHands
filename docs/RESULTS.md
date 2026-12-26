# Reported numbers and where they come from

Every number in the paper's simulation tables is printed by a script of this release from the
episode files of the corresponding chain. The text files under `docs/results/` are the outputs of
those scripts on the paper's runs, regenerated with the code of this release. Terms in the
outputs follow the code: "hit rate" is the violation rate, "SR" the placement rate, "safe SR" the
safe success rate (placed, and no violation while that piece was handled), "device" an obstacle,
"interv. chunks" the chunks executed by the safety layer. Differences are paired by seed, with a
95% bootstrap interval over episodes.

| paper item | numbers | producing chain | summary command (from `safehands/`) | output |
|---|---|---|---|---|
| main table, SafeHands and its stop-only variants | trigger: violation 79.0% -> 3.6%, safe success 13.4% -> 47.2%, placement 57.4% -> 48.1%; dwell: 51.4% -> 8.1%, 25.5% -> 43.5%; dormant: 0.8 override chunks per episode | scripts 13/14, 47 | `c1_pair_report.py --root $OUT/c1_wm --arms wm_final_t0.35,wm_stoponly_t0.35,wm_stopnaive_t0.35` (and `--scheds rest`) | `results/main_shield.txt` |
| main table, external baselines (slow along the path, fixed back-off, rewind, stop with hand-back on risk drop, geometric MLP monitor) | e.g. rewind: trigger violation 12.2%, dwell 14.4% | script 20 (arms `base_*`, `final_fhead_t0.8`, clipped occupancy memory) | `c1_pair_report.py --root $OUT/c1_abl_clip --arms base_slowonly,base_back5,base_back15,base_rewind,base_stopnaive_t0.8,final_fhead_t0.8` | `results/main_baselines.txt` |
| main table, CBF-style projection (6.5 / 10 cm) | trigger: violation 32.9% / 17.9%, placement 23.6% / 25.9%; dwell: violation 27.7% / 7.3% | script 54 | `c1_pair_report.py --root $OUT/c1_cbf --arms cbf_d065,cbf_d100` | `results/cbf_baseline.txt` |
| ablation table | differences between the rows of the two files above (ladder vs stop only, wait-for-clearance vs hand-back on risk drop, world model vs geometric MLP, threshold 0.35 vs 0.5) | scripts 47, 20 | `c1_pair_report.py` with `--none` pointing at the reference arm | `results/main_shield.txt`, `results/main_baselines.txt` |
| threshold calibration | Learn-then-Test on 216 new-seed episodes, delta = 0.1: threshold 0.35 certified at eps = 0.12; measured loss on the test seeds 5.9 points (mean of the three schedules in `main_shield.txt`) | script 48 | `c1_ltt.py --root $OUT/c1_wm_calib --prefix wmcal_t` | `results/threshold_calibration.txt` |
| overhead | shield decision: median 211 ms, max 274 ms (clip encoding 186 ms, fusion + rollout of 7 candidates 9 ms); policy query: median 215 ms | script 53 | `c1_overhead_report.py` | `results/overhead.txt` |
| hand-back tax | of 42 pieces placed without an override, 4 / 5 / 9 / 10 / 15 are lost after one forced chunk of slow / stop / back 5 / 10 / 15 cm | script 52 | `e56_analyze.py --root $OUT/e56_handback_v2` | `results/handback_tax.txt` |
| deployment-time learning | 435 paired episodes: violation 19.3% -> 12.2% (difference -7.1 [-9.8, -4.7]); door obstacle 60.1% -> 32.2% | script 49 | `c2_wm_paired_stats.py` | `results/deployment_learning.txt` |
| deployment-time learning, harder flap schedule (40 vs 120 episodes) | see the paper | script 50 | `c2_wm_paired_stats.py --root <dir> --arms frozen,cfgate --devs flaph` | stdout |
| executed-only control | door obstacle, 120 paired episodes: frozen 60.1%, executed chunks only 34.9%, full 32.2%; full vs executed-only: violation -2.7 [-8.9, +3.7], override chunks -2.8 [-4.7, -1.0] | scripts 49, 55 | `c2_wm_drop_report.py` | `results/executed_only_control.txt` |
| second protected policy (pi0.5) | trigger: violation 61.8% -> 7.2% with the adapted readout (31.8% without adaptation), safe success 6.5% -> 20.8%, placement 31.0% -> 21.8% | script 51 | `c1_pair_report.py --root $OUT/vla2_pi05/ck14999 --arms wm_final_t0.35,wm_adapt_t0.35 --none $OUT/vla2_pi05/ck14999/none --scheds trig` | `results/second_policy_pi05.txt` |
| real robot | see the paper and `docs/REAL_ROBOT.md` (violations were judged by the operator on site) | `real/` | | |

Small differences in the last digit of an interval between these files and the paper come from
the bootstrap resampling.
