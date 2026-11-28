"""Run the complete modular T-joint registration comparison."""

import argparse
import os
import numpy as np

from .geometry import sample_cad_tjoint, tjoint_sdf
from .scan import simulate_scan
from .registration import run_kdtree_icp, run_sdf_registration, run_hybrid_registration
from .transforms import pose_metrics, align_points
from .plotting import save_convergence_plot, save_alignment_plot


def main():
    parser = argparse.ArgumentParser(description="Compare KD-tree ICP, SDF and hybrid T-joint registration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-rate", type=float, default=0.06)
    parser.add_argument("--noise", type=float, default=0.30)
    parser.add_argument("--angle", type=float, default=35.0)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()

    np.random.seed(args.seed)
    true_translation = np.array([300.0, 120.0, 50.0])
    cad_points, _ = sample_cad_tjoint(args.sampling_rate)
    visible_center = cad_points[cad_points[:, 0] < 175.0].mean(axis=0)
    scan_points, _, _ = simulate_scan(cad_points, args.angle, true_translation, args.noise)

    icp_transform, icp_rmse, icp_aligned, icp_history, icp_ms, icp_pose_histories = run_kdtree_icp(scan_points, cad_points, visible_center)
    sdf_transform, sdf_rmse, sdf_aligned, _, sdf_history, sdf_ms, sdf_pose_histories = run_sdf_registration(scan_points, visible_center)
    hybrid_transform, hybrid_rmse, hybrid_aligned, _, hybrid_history, _, hybrid_ms = run_hybrid_registration(scan_points, icp_transform)

    _, icp_angle_error, _, icp_translation_error = pose_metrics(icp_transform, args.angle, true_translation)
    _, sdf_angle_error, _, sdf_translation_error = pose_metrics(sdf_transform, args.angle, true_translation)
    _, hybrid_angle_error, _, hybrid_translation_error = pose_metrics(hybrid_transform, args.angle, true_translation)

    icp_result = (icp_transform, icp_rmse, icp_aligned, icp_history, icp_ms, [icp_angle_error, icp_translation_error, icp_rmse])
    sdf_result = (sdf_transform, sdf_rmse, sdf_aligned, sdf_history, sdf_ms, [sdf_angle_error, sdf_translation_error, sdf_rmse])
    hybrid_result = (hybrid_transform, hybrid_rmse, hybrid_aligned, hybrid_history, hybrid_ms, [hybrid_angle_error, hybrid_translation_error, hybrid_rmse])

    output_dir = os.path.abspath(args.output)
    convergence_path = save_convergence_plot(output_dir, icp_result, sdf_result, hybrid_result, icp_pose_histories, sdf_pose_histories)
    alignment_path = save_alignment_plot(output_dir, cad_points, scan_points, icp_aligned, sdf_aligned, hybrid_aligned)

    torch_points = np.column_stack([
        np.linspace(0, 200, 50),
        np.full(50, 58.0),
        np.full(50, 8.0),
    ])
    torch_clearance = tjoint_sdf(torch_points).min()

    print("================ HEAD-TO-HEAD RESULTS ================")
    print(f"{'Metric':<24} | {'KD-Tree ICP':<16} | {'SDF':<16} | {'Hybrid':<16}")
    print("-" * 76)
    print(f"{'RMSE (mm)':<24} | {icp_rmse:<16.4f} | {sdf_rmse:<16.4f} | {hybrid_rmse:<16.4f}")
    print(f"{'Angle Error (deg)':<24} | {icp_angle_error:<16.3f} | {sdf_angle_error:<16.3f} | {hybrid_angle_error:<16.3f}")
    print(f"{'Translation Err (mm)':<24} | {icp_translation_error:<16.3f} | {sdf_translation_error:<16.3f} | {hybrid_translation_error:<16.3f}")
    print(f"{'Runtime (ms)':<24} | {icp_ms:<16.1f} | {sdf_ms:<16.1f} | {hybrid_ms:<16.1f}")
    print(f"{'Torch Clearance (mm)':<24} | {torch_clearance:+16.2f} | {torch_clearance:+16.2f} | {torch_clearance:+16.2f}")
    print(f"\nSaved: {convergence_path}")
    print(f"Saved: {alignment_path}")


if __name__ == "__main__":
    main()
