# SLAM_Visual_PTAM

**PAI-SG Phase 11 `PTAM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| PTAM | `state_spatial.mapping_slam` | non_learning | not_applicable | pass | 0.996 | 5 / 5 |

## Method

Tracking against a fixed map in every frame, mapping with bundle adjustment only at keyframes. Reference: an estimator that never moves; minimum 0.90 (position error below 10 % of the size of the path).

Paper: Klein & Murray, Parallel tracking and mapping for small AR workspaces, ISMAR 2007

### Step by step

```text
PTAM - parallel tracking and mapping (Klein and Murray, ISMAR 2007).

Before PTAM, camera and map were estimated in one filter. PTAM splits the work:
  TRACKING (every frame, fast): the map is taken as correct, only the 6 camera numbers are estimated.
     a. Predict the pose. b. Search the patches of some large-scale points in a wide radius, solve the pose.
     c. Search many points in a small radius, solve again. Robust weights (Tukey) remove wrong matches.
  MAPPING (only at keyframes, slow): new points are triangulated by a search along the epipolar line, then all keyframes and points are
     refined together by bundle adjustment. Keyframes are added when the camera has moved far enough.
Start: the user moves the camera sideways, two views give the essential matrix and the first points (scale is arbitrary).
Both parts run one after the other here, not in two threads.
```

Read `code/slam_ptam.py` from top to bottom: the functions follow these steps. `code/slam_core.py` holds the common tools (rotations, projection, bundle adjustment, simulated room); `code/slam_run.py` only computes the score.

## Results

Data: simulated textured room (ray-cast grey images 320x240 with noise), smooth camera path with known ground truth, new room and noise for every seed.

Value: 1 - ATE / ATE of the reference; ATE = RMS position error after alignment with scale (one camera cannot observe it).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_sl_ptam` | 0.996 | 0.000 | 0.900 | - | pass |
| 778 | `cpu_sl_ptam_s778` | 0.995 | 0.000 | 0.900 | - | pass |
| 779 | `cpu_sl_ptam_s779` | 0.995 | 0.000 | 0.900 | - | pass |
| 780 | `cpu_sl_ptam_s780` | 0.995 | 0.000 | 0.900 | - | pass |
| 781 | `cpu_sl_ptam_s781` | 0.992 | 0.000 | 0.900 | - | pass |

All 5 finished seeds: mean 0.995, range 0.992 - 0.996 (failed runs included).

![true and estimated path, seed 777](trajectory.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| ate_m | 0.0037 |
| ate_reference_m | 0.8476 |
| reference | still |
| path_points | 200 |
| seconds_per_run | 17.5 |
| keyframes | 13 |
| points | 664 |
| frames_with_few_matches | 0 |
| start_frame | 39 |
| peak_vram_gb | 0.0 |

</details>

This is a compact re-implementation written to UNDERSTAND the algorithm, not the official code. It was tested only on simulated data with known ground truth; nothing here says how the official system performs on real sequences, and the speed is that of a study file in Python. The code was written and debugged with the simulated seeds 777-779, so a pass on them shows that the implementation works; seeds 780 and 781 were not used during development. Left out or simplified: the two parts run one after the other instead of in two threads; relocalisation is missing.

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python slam_run.py --model ptam --name cpu_sl_ptam
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
