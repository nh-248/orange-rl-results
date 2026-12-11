# Learned pose selectors kept for the real rig (sim-to-real)

**Why this file exists.** In simulation the learned pose selector never beat the one-line *shortest* rule:
- full knowledge: R67, R77, R101;
- camera: R140, R142, R148, R149.

So the pose level the robot uses is **shortest** in both cycles. The learned selectors are kept, unchanged and fingerprinted, so the same comparison can be repeated on the real UR5e rig. The user (2026-12-11): "keep record of the lower level learned network as well such that i can test this on the real rig, i need to see how well simulation translates to real physical testing".

All files are in this repository (`experiment_results`, backed up to GitHub nh-248/orange-rl-results). Check a model with `sha256sum <file>.zip`: the first 16 characters must match the table. Never retrain or overwrite these files; a new model gets a new name.

## The models

| role | cycle | file (`<name>.zip` + `<name>_meta.json`) | sha256 (first 16) | trained in | knowledge / objective | inputs | learned rate ρ (fruit/h) |
|---|---|---|---|---|---|---|---|
| **rig candidate 1: contact-aware, camera** | basket | `env6-R137/lowlevel_v4pt_contact_lambda0.0_seed0_final` | 596847fa54250a6b | 6-R137 | [camera], C1 (contacts priced) | 52 | 120.1 (marketable) |
| **rig candidate 1: contact-aware, camera** | fruit to fruit | `env6-R137/lowlevel_v4dpt_contact_lambda0.0_seed0_final` | 718dcd281df6b563 | 6-R137 | [camera], C1 | 52 | 155.4 (marketable) |
| camera-trained, throughput only (N5 / L1p) | basket | `env6-R137/lowlevel_v4pt_lambda0.0_seed0_final` | 121874bf930088f6 | 6-R137 | [camera], fruit/h | 52 | 143.4 |
| camera-trained, throughput only (N5 / L1p) | fruit to fruit | `env6-R137/lowlevel_v4dpt_lambda0.0_seed0_final` | 322e64c1d190dcee | 6-R137 | [camera], fruit/h | 52 | 168.3 |
| full-knowledge-trained | basket | `env6-R88/lowlevel_v4_lambda0.0_seed0_selected` | 532de010a85315d7 | 6-R88 | [full knowledge], fruit/h | 28 | 157.4 |
| full-knowledge-trained (fine-tuned) | fruit to fruit | `env6-R88/lowlevel_v4d_ft_lambda0.0_seed0_selected` | 72a2f9538d54e770 | 6-R88 | [full knowledge], fruit/h | 28 | 207.3 |

**The heuristic they are compared with:** `shortest` in `src/orange_rl/orange_rl/pose_rules.py`. It picks the legal pose whose IK goal is closest to the arm's current joints (sum of |Δq| after the full-turn normalisation). It is not a file to keep; it is code.

**Recommended for the rig: candidate 1 (contact-aware, camera)**, because it was trained in the conditions closest to deployment (camera, contacts priced). The others are references: what training under the camera adds (camera-trained) and what full knowledge misses (full-knowledge-trained).

## Simulation results to compare the rig against ([camera], 6-R137, objective C1, nearest-first order, 60 trees 9000–9059)

| cycle | pose level | fruit/h | marketable fruit/h | harvest | firm / wood / brush per 100 picks | source |
|---|---|---|---|---|---|---|
| basket | contact-aware selector | 143.0 | 122.8 | 65.3% | 36.6 / 12.9 / 61.6 | R149 |
| basket | shortest | 142.7 | 118.9 | 69.4% | 40.8 / 20.6 / 74.4 | R146 / R148 |
| basket | full-knowledge selector | 140.3 | 121.4 | 66.5% | 32.5 / 18.0 / 61.0 | R148 |
| fruit to fruit | contact-aware selector | 163.4 | 150.8 | 65.9% | 16.4 / 13.3 / 45.6 | R149 |
| fruit to fruit | shortest | 163.2 | 150.6 | 68.8% | 14.8 / 18.2 / 38.6 | R147 / R148 |
| fruit to fruit | full-knowledge selector | 155.6 | 138.8 | 68.2% | 22.6 / 19.7 / 60.3 | R148 |

The camera-trained, throughput-only selectors: R142 (no win against shortest in either cycle).

Simulation verdict: the contact-aware selector **equals** shortest (fruit to fruit +0.2, basket +3.9 marketable fruit/h, both inside the noise).
- It makes fewer wood and brush contacts in the basket.
- It harvests 3–4 points less in both cycles.
- The rig question is whether these patterns hold on hardware.

## What the rig must supply: the 52 inputs, per fruit attempt

| inputs | count | meaning | in simulation | on the rig |
|---|---|---|---|---|
| target position | 3 | the fruit's detected position (base frame) | camera model + detection noise | real camera detection + calibration (`docs/RIG_SETUP.md`) |
| arm joints | 6 | current joint angles | Gazebo | UR5e joint states |
| pose feasibility | 12 | each approach pose: IK solvable, within the workspace, corridor free | IK + MoveIt checks | the same code on the real arm's planning scene |
| nearest 2 fruit | 6 | offsets of the two nearest remaining known fruit | the fruit map | the fruit map from the real camera |
| remaining fraction | 1 | known unpicked fruit / 20 | the fruit map | the fruit map |
| joint travel | 12 | each pose's IK goal distance from the current joints / π, capped at 3 (the quantity shortest ranks by) | IK | IK (same code) |
| hidden corridor | 12 | each pose's share of its approach corridor the camera cannot see | `pose_visibility.py` on the simulated foliage | **needs the real camera's visibility map: the main sim-to-real gap** |

The action is one of the 12 poses or "skip this fruit" (index 12, always legal: `free_skip`). The full-knowledge selectors use only the first 28 inputs, with no travel or hidden inputs.

## The rig test (PROPOSED; protocol to be written with the rig-timing protocol, user's go needed)

- Same fruit layouts, each attempted with the contact-aware selector and with shortest (paired), nearest-first order.
- Measured per attempt:
  - pick yes / no;
  - firm, wood and brush contacts, using the C1 event definitions;
  - cycle time;
  - joint travel and tool path (the motion log's quantities).
- Sim-to-real reading:
  - (1) does the selector-minus-shortest difference on the rig agree with simulation's (≈ 0)?
  - (2) per-attempt calibration: does the selector's predicted value (Q / 10) rank real attempts the way it ranked simulated ones? (forecast_check.py's ranking accuracy, on real outcomes)
  - (3) contact rates per 100 picks against the simulated ones above.
- Artificial tree first (`lab_setup`); real fruit later for the contact severities.

## How to run them in simulation (reference)

```
# pose level = the selector (default), nearest-first, 60 camera trees, contact-aware objective
python3 src/orange_rl/orange_rl/run_contact_eval.py --perception [--direct] --trees 60 --arms nearest --low-level <file without .zip>
# pose level = shortest
python3 src/orange_rl/orange_rl/run_contact_eval.py --perception [--direct] --trees 60 --arms nearest --pose-rule shortest --low-level <file>
```

Code revision at the time of writing: orange_rl master 57bd6b7 (2026-12-11).
