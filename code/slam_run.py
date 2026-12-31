"""
Runs one SLAM study file and writes the S verdict.  python slam_run.py --model dvo --name cpu_sl_dvo
value = 1 - ATE / ATE(reference). ATE = RMS position error after alignment (with scale for monocular methods).
  reference "still"    : an estimator that never moves; pass >= 0.90 (error below 10 % of the size of the path)
  reference "odometry" : the noisy odometry that the method receives as input; pass >= 0.30
Both limits were fixed before the runs. The run is done twice and must give the same number within 0.001 (S-run rule). All input is simulated.
"""
import argparse
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"                                         # one thread: the same order of additions in every run
import importlib
import time
import cv2
import numpy as np
import p2common as P
from slam_core import align, ate, spread

cv2.setNumThreads(1)

MONO = ("monoslam", "ptam", "lsdslam", "svo", "dso")             # scale is not observable


def plot(path, est, gt, ref, imu, name):
    """Path seen from above and height over time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g, e = np.array(gt), align(est, gt, name in MONO)
    f, (x, y) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.2, 1]))
    if ref is not None:
        q = align(ref, gt)
        x.plot(q[:, 0], q[:, 1], color="#3b7dd8", lw=1.2, label="input odometry")
        y.plot(q[:, 2], color="#3b7dd8", lw=1.2)
    x.plot(g[:, 0], g[:, 1], color="#222222", lw=3, alpha=.35, label="truth")
    x.plot(e[:, 0], e[:, 1], color="#c8421f", lw=1.2, label="estimate")
    y.plot(g[:, 2], color="#222222", lw=3, alpha=.35)
    y.plot(e[:, 2], color="#c8421f", lw=1.2)
    x.set(xlabel="x (m)", ylabel="y (m)", title="path from above", aspect="equal")
    y.set(xlabel="pose number", ylabel="height (m)", title="height")
    x.legend(frameon=False, fontsize=8)
    f.tight_layout()
    f.savefig(path, dpi=110)
    plt.close(f)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--name", required=True)
    a = a.parse_args()

    def body(job):
        m = importlib.import_module("slam_" + a.model)
        t = time.time()
        r = []
        for _ in range(2):
            est, gt, info = m.run(P.SEED)
            ref = info.pop("reference", None)
            imu = info.pop("imu_only", None)                     # reported only: a raw IMU drifts by tens of metres and is too easy to beat
            if imu is not None:
                info["ate_imu_only_m"] = ate(imu, gt)
            kind, lim = ("still", .9) if ref is None else ("odometry", .3)
            e = ate(est, gt, a.model in MONO)
            b = spread(gt) if ref is None else ate(ref, gt)
            r.append(1 - e / b)
        plot(job.dir / "trajectory.png", est, gt, ref, imu, a.model)
        job.res["criteria"]["metric_min"] = lim
        job.res["baseline"] = 0.
        job.extra(ate_m=e, ate_reference_m=b, reference=kind, path_points=len(gt), seconds_per_run=round((time.time() - t) / 2, 1), light_reimplementation=True, data="simulated", seed=P.SEED, **info)
        job.finish(r[0], *(("ok", "") if abs(r[0] - r[1]) < 1e-3 else ("fail", "not_repeatable")))
    P.run_guarded(lambda: P.Job(a.name, "SLAM", "S-run", "trajectory_skill", criteria={"metric_min": .3}), body)
