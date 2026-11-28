"""Generate improved visualisations for the T-joint registration benchmark.

Usage (from the directory that contains the cad_registration package):
    python -m cad_registration.run_visuals --seed 42 --sampling-rate 0.06 --noise 0.30 --angle 35

Figures are written into cad_registration/results (or --output).
"""

import argparse
import os
import numpy as np

from .geometry import sample_cad_tjoint
from .scan import simulate_scan
from .registration import (
    run_kdtree_icp,
    run_sdf_registration,
    run_hybrid_registration,
)
from .visuals import generate_all


def _as_methods(icp, sdf, hybrid):
    """Normalise the three registration return tuples into a common shape.

    Each entry: (name, transform, rmse, aligned, history, ms, pose_histories)
    """
    icp_t, icp_rmse, icp_aligned, icp_hist, icp_ms, icp_pose_histories = icp
    sdf_t, sdf_rmse, sdf_aligned, _, sdf_hist, sdf_ms, sdf_pose_histories = sdf
    hyb_t, hyb_rmse, hyb_aligned, _, hyb_hist, _, hyb_ms = hybrid

    return [
        ("KD-Tree ICP", icp_t, icp_rmse, icp_aligned, icp_hist, icp_ms, icp_pose_histories),
        ("SDF", sdf_t, sdf_rmse, sdf_aligned, sdf_hist, sdf_ms, sdf_pose_histories),
        ("Hybrid", hyb_t, hyb_rmse, hyb_aligned, hyb_hist, hyb_ms, None),
    ]


def main():
    parser = argparse.ArgumentParser(description="Generate improved registration visualisations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-rate", type=float, default=0.06)
    parser.add_argument("--noise", type=float, default=0.30)
    parser.add_argument("--angle", type=float, default=35.0)
    parser.add_argument("--output", default=None,
                        help="output directory (default: cad_registration/results)")
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

    np.random.seed(args.seed)
    true_translation = np.array([300.0, 120.0, 50.0])
    cad_points, _ = sample_cad_tjoint(args.sampling_rate)
    visible_center = cad_points[cad_points[:, 0] < 175.0].mean(axis=0)
    scan_points, _, true_rotation = simulate_scan(
        cad_points, args.angle, true_translation, args.noise)

    icp = run_kdtree_icp(scan_points, cad_points, visible_center)
    sdf = run_sdf_registration(scan_points, visible_center)
    hybrid = run_hybrid_registration(scan_points, icp[0])
    methods = _as_methods(icp, sdf, hybrid)

    paths = generate_all(args.output, cad_points, scan_points, methods,
                         args.angle, true_translation)

    print("================ IMPROVED VISUALISATIONS ================")
    for path in paths:
        print("Saved: " + path)
    print("")
    print(f"{'Method':<14} | {'RMSE (mm)':>9} | {'Angle err (deg)':>14} | {'Trans err (mm)':>13} | {'Runtime (ms)':>11}")
    print("-" * 72)
    from .transforms import pose_metrics
    for name, transform, rmse, _, _, ms, _ in methods:
        _, angle_err, _, trans_err = pose_metrics(transform, args.angle, true_translation)
        print(f"{name:<14} | {rmse:>9.4f} | {angle_err:>14.4f} | {trans_err:>13.4f} | {ms:>11.1f}")


if __name__ == "__main__":
    main()
