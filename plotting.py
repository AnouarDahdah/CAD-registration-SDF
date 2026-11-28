"""Convergence and 3D registration plots."""

import os
import matplotlib.pyplot as plt
import numpy as np


def save_convergence_plot(output_dir, icp_result, sdf_result, hybrid_result, icp_pose_histories=None, sdf_pose_histories=None):
    os.makedirs(output_dir, exist_ok=True)
    fig, (axis_convergence, axis_metrics) = plt.subplots(1, 2, figsize=(13, 5))

    axis_convergence.plot(icp_result[3], "o-", label=f"KD-Tree ICP ({icp_result[1]:.3f} mm)")
    axis_convergence.plot(sdf_result[4], "s-", label=f"SDF ({sdf_result[1]:.3f} mm)")
    axis_convergence.plot(hybrid_result[4], "d-", label=f"Hybrid ({hybrid_result[1]:.3f} mm)")
    if icp_pose_histories:
        for angle_deg, history in icp_pose_histories.items():
            if history:
                axis_convergence.plot(history, "--", alpha=0.55, label=f"ICP init {angle_deg:.0f}Â deg")
    if sdf_pose_histories:
        for angle_deg, history in sdf_pose_histories.items():
            if history:
                axis_convergence.plot(history, "--", alpha=0.55, label=f"SDF init {angle_deg:.0f}Â deg")
    axis_convergence.set_title("RMSE Convergence")
    axis_convergence.set_xlabel("Iteration")
    axis_convergence.set_ylabel("RMSE [mm]")
    axis_convergence.grid(True, alpha=0.3)
    axis_convergence.legend(fontsize=8)

    metrics_names = ["Angle Error\n(deg)", "Translation\n(mm)", "RMSE\n(mm)"]
    values_icp = icp_result[5]
    values_sdf = sdf_result[5]
    values_hybrid = hybrid_result[5]
    positions = range(len(metrics_names))
    width = 0.25
    axis_metrics.bar([p - width for p in positions], values_icp, width=width, label="KD-Tree ICP")
    axis_metrics.bar(positions, values_sdf, width=width, label="SDF")
    axis_metrics.bar([p + width for p in positions], values_hybrid, width=width, label="Hybrid")
    axis_metrics.set_xticks(list(positions), metrics_names)
    axis_metrics.set_title("Accuracy Metrics")
    axis_metrics.grid(True, axis="y", alpha=0.3)
    axis_metrics.legend(fontsize=8)

    fig.tight_layout()
    path = os.path.join(output_dir, "convergence_and_metrics.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_alignment_plot(output_dir, cad_points, initial_points, icp_points, sdf_points, hybrid_points):
    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(15, 10))
    panels = [
        ("Initial Scan", initial_points, "red"),
        ("KD-Tree ICP", icp_points, "blue"),
        ("SDF Registration", sdf_points, "orange"),
        ("Hybrid ICP + SDF", hybrid_points, "green"),
    ]

    all_points = np.vstack([cad_points, initial_points, icp_points, sdf_points, hybrid_points])
    mins = all_points.min(axis=0)
    maxs = all_points.max(axis=0)
    centers = (mins + maxs) / 2.0
    max_range = (maxs - mins).max() / 2.0

    for index, (title, points, color) in enumerate(panels, start=1):
        axis = fig.add_subplot(2, 2, index, projection="3d")
        axis.scatter(cad_points[::15, 0], cad_points[::15, 1], cad_points[::15, 2], s=2, c="0.65", alpha=0.22, label="CAD")
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=4, c=color, alpha=0.72, label=title)
        axis.set_title(title)
        axis.set_xlabel("X [mm]")
        axis.set_ylabel("Y [mm]")
        axis.set_zlabel("Z [mm]")
        axis.set_xlim(centers[0] - max_range, centers[0] + max_range)
        axis.set_ylim(centers[1] - max_range, centers[1] + max_range)
        axis.set_zlim(centers[2] - max_range, centers[2] + max_range)
        axis.view_init(elev=24, azim=38)
        axis.legend(fontsize=7)

    fig.tight_layout()
    path = os.path.join(output_dir, "3d_alignment.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path

