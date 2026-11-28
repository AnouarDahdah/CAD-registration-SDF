"""Convergence and 3D registration plots."""

import os
import matplotlib.pyplot as plt


def save_convergence_plot(output_dir, icp_result, sdf_result, hybrid_result):
    os.makedirs(output_dir, exist_ok=True)
    fig, (axis_convergence, axis_metrics) = plt.subplots(1, 2, figsize=(13, 5))

    axis_convergence.plot(icp_result[3], "o-", label=f"KD-Tree ICP ({icp_result[1]:.3f} mm)")
    axis_convergence.plot(sdf_result[4], "s-", label=f"SDF ({sdf_result[1]:.3f} mm)")
    axis_convergence.plot(hybrid_result[4], "d-", label=f"Hybrid ({hybrid_result[1]:.3f} mm)")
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
    fig = plt.figure(figsize=(12, 6))
    axis = fig.add_subplot(111, projection="3d")
    axis.scatter(cad_points[::20, 0], cad_points[::20, 1], cad_points[::20, 2], s=2, c="0.75", alpha=0.35, label="CAD")
    axis.scatter(initial_points[:, 0], initial_points[:, 1], initial_points[:, 2], s=3, c="red", alpha=0.45, label="Initial scan")
    axis.scatter(icp_points[:, 0], icp_points[:, 1], icp_points[:, 2], s=3, c="blue", alpha=0.55, label="KD-Tree ICP")
    axis.scatter(sdf_points[:, 0], sdf_points[:, 1], sdf_points[:, 2], s=3, c="orange", alpha=0.55, label="SDF")
    axis.scatter(hybrid_points[:, 0], hybrid_points[:, 1], hybrid_points[:, 2], s=3, c="green", alpha=0.65, label="Hybrid")
    axis.set_title("3D Registration Alignment")
    axis.set_xlabel("X [mm]")
    axis.set_ylabel("Y [mm]")
    axis.set_zlabel("Z [mm]")
    axis.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir, "3d_alignment.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
