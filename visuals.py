"""Improved publication-quality visualisations for the T-joint benchmark.

Replaces the basic convergence/alignment/residual figures with:
* log-scale convergence with gate-change annotations,
* per-method 3D alignment coloured by point-to-surface residual,
* orthographic residual/deviation maps with quiver vectors,
* overlaid residual histograms and a metrics summary.

All figures are saved as PNG via matplotlib only (no extra dependencies).
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.spatial import cKDTree

from .geometry import tjoint_sdf
from .parts import PART_COLORS

METHOD_COLORS = {
    "KD-Tree ICP": "#4C78A8",
    "SDF": "#E45756",
    "Hybrid": "#54A24B",
}
RESIDUAL_CMAP = "Reds"

FIG_DPI = 200


def _residuals(points):
    """Signed-distance residual |phi| for points against the T-joint SDF."""
    phi = tjoint_sdf(np.asarray(points, dtype=float))
    return phi, np.abs(phi)


def _global_residual_vmax(methods, percentile=99.0):
    """Shared residual colour scale across methods for fair comparison."""
    values = []
    for _, _, _, aligned, _, _, _ in methods:
        _, abs_phi = _residuals(aligned)
        values.append(abs_phi)
    if not values:
        return 1.0
    stacked = np.concatenate(values)
    vmax = float(np.percentile(stacked, percentile))
    return max(vmax, 1e-3)


def _style_3d(axis, limits, title=None, elev=24, azim=38):
    axis.set_box_aspect((1.0, 1.0, 1.0))
    (x0, x1), (y0, y1), (z0, z1) = limits
    axis.set_xlim(x0, x1)
    axis.set_ylim(y0, y1)
    axis.set_zlim(z0, z1)
    axis.set_xlabel("X [mm]", fontsize=8)
    axis.set_ylabel("Y [mm]", fontsize=8)
    axis.set_zlabel("Z [mm]", fontsize=8)
    axis.tick_params(labelsize=7)
    axis.view_init(elev=elev, azim=azim)
    if title:
        axis.set_title(title, fontsize=9)
    for pane in (axis.xaxis.pane, axis.yaxis.pane, axis.zaxis.pane):
        pane.set_edgecolor("#cccccc")
        pane.set_alpha(0.25)
    axis.grid(True, alpha=0.25)


def _save(fig, output_dir, filename):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def save_convergence_detail(output_dir, methods):
    """RMSE convergence (log scale) with gate changes and final values."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_rmse, ax_inliers = axes

    for name, _, rmse, _, history, ms, pose_histories in methods:
        color = METHOD_COLORS[name]
        iters = np.arange(1, len(history) + 1)
        ax_rmse.plot(iters, history, "o-", color=color, label=name, ms=3, lw=1.6, alpha=0.9)
        ax_rmse.axhline(rmse, color=color, linestyle=":", alpha=0.5)
        ax_rmse.annotate(
            f"{rmse:.3f} mm",
            xy=(len(history), history[-1]), xytext=(6, -8),
            textcoords="offset points", fontsize=7, color=color,
        )
        # faint per-initialisation histories
        if pose_histories:
            for hist in pose_histories.values():
                if hist and len(hist) > 1:
                    ax_rmse.plot(np.arange(1, len(hist) + 1), hist,
                                 color=color, lw=0.7, alpha=0.18)

    ax_rmse.set_yscale("log")
    ax_rmse.set_xlabel("Iteration")
    ax_rmse.set_ylabel("RMSE [mm] (log)")
    ax_rmse.set_title("RMSE convergence per method")
    ax_rmse.grid(True, alpha=0.3, which="both")
    ax_rmse.legend(fontsize=8, loc="best")

    # Gate-change annotations (SDF/Hybrid gate schedule)
    gate_x = [10, 30]
    gate_labels = ["gate 30 mm", "gate 15/8 mm"]
    for ax in axes:
        for x, lab in zip(gate_x, gate_labels):
            ax.axvline(x, color="#999999", linestyle="--", lw=0.8, alpha=0.6)
    ax_rmse.text(10.5, ax_rmse.get_ylim()[1], "gate 30 mm", fontsize=6, color="#666666")

    fig.tight_layout()
    return _save(fig, output_dir, "convergence_detail.png")


def save_metrics_summary(output_dir, methods, true_angle, true_translation):
    """RMSE bar chart plus an annotated metrics table inset."""
    from .transforms import pose_metrics

    names = [m[0] for m in methods]
    rmses = [m[2] for m in methods]
    times = [m[5] for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})

    ax_bar = axes[0]
    colors = [METHOD_COLORS[n] for n in names]
    bars = ax_bar.bar(names, rmses, width=0.55, color=colors, alpha=0.88, edgecolor="k", lw=0.5)
    ax_bar.set_ylabel("Final RMSE [mm]")
    ax_bar.set_title("Final registration RMSE")
    ax_bar.grid(True, axis="y", alpha=0.3)
    for bar, value in zip(bars, rmses):
        ax_bar.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                    f"{value:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_bar.tick_params(axis="x", labelsize=8)

    ax_tab = axes[1]
    ax_tab.axis("off")
    rows = []
    for i, (name, transform, _, _, _, ms, _) in enumerate(methods):
        _, angle_err, _, trans_err = pose_metrics(transform, true_angle, np.asarray(true_translation))
        rows.append((name, f"{angle_err:.3f}", f"{trans_err:.3f}", f"{rmses[i]:.3f}", f"{ms:.0f}"))
    col_labels = ["Method", "Angle err\n(deg)", "Translation err\n(mm)", "RMSE\n(mm)", "Runtime\n(ms)"]
    table = ax_tab.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.75)
    for (i, name) in enumerate(names):
        cell = table[(i + 1, 0)]
        cell.set_text_props(color=METHOD_COLORS[name], fontweight="bold")
    ax_tab.set_title("Accuracy & runtime summary")

    fig.tight_layout()
    return _save(fig, output_dir, "metrics_summary.png")


def save_alignment_3d(output_dir, cad_points, scan_points, methods):
    """One 3D panel per method: CAD truth + registered cloud coloured by residual."""
    cam_views = {
        "KD-Tree ICP": (24, 38),
        "SDF": (28, 110),
        "Hybrid": (20, -60),
    }
    vmax = _global_residual_vmax(methods)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap(RESIDUAL_CMAP)

    # common limits around the CAD + registered clouds
    all_pts = np.vstack([cad_points] + [m[3] for m in methods])
    mins = all_pts.min(axis=0); maxs = all_pts.max(axis=0)
    pad = 0.08 * (maxs - mins).max()
    limits = ((mins[0] - pad, maxs[0] + pad),
              (mins[1] - pad, maxs[1] + pad),
              (mins[2] - pad, maxs[2] + pad))

    fig = plt.figure(figsize=(14, 3.4))
    for index, (name, transform, rmse, aligned, history, ms, _) in enumerate(methods, start=1):
        ax = fig.add_subplot(1, len(methods), index, projection="3d")
        elev, azim = cam_views[name]
        phi, abs_phi = _residuals(aligned)
        colors = cmap(norm(abs_phi))

        ax.scatter(cad_points[::12, 0], cad_points[::12, 1], cad_points[::12, 2],
                   s=1.2, c="#999999", alpha=0.18, depthshade=False, label="CAD truth")
        ax.scatter(aligned[:, 0], aligned[:, 1], aligned[:, 2],
                   s=6, c=colors, alpha=0.85, depthshade=False,
                   label=f"{name} ({len(aligned)} pts)")
        _style_3d(ax, limits,
                  title=f"{name}\nRMSE {rmse:.3f} mm  |  {ms:.0f} ms",
                  elev=elev, azim=azim)
        ax.legend(fontsize=6, loc="upper left", markerscale=1.2)

    # shared residual colourbar
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar_ax = fig.add_axes([0.945, 0.12, 0.016, 0.76])
    cbar = fig.colorbar(mappable, cax=cbar_ax)
    cbar.set_label("|SDF| residual [mm]", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.suptitle("Registered scan vs CAD truth (coloured by |SDF| residual)", fontsize=11)
    fig.subplots_adjust(left=0.04, right=0.93, top=0.90, bottom=0.07, wspace=0.14)
    return _save(fig, output_dir, "alignment_3d.png")


def save_residual_maps(output_dir, cad_points, methods, n_arrows=400):
    """Orthographic plan (X-Y) and side (X-Z) deviation maps per method.

    Each panel: CAD outline (grey), registered points coloured by residual,
    and downsampled deviation vectors (registered -> nearest CAD point).
    """
    tree = cKDTree(cad_points)
    vmax = _global_residual_vmax(methods)
    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = plt.get_cmap(RESIDUAL_CMAP)

    fig, axes = plt.subplots(len(methods), 2, figsize=(11, 3.2 * len(methods)),
                             sharex=False, sharey=False)
    if len(methods) == 1:
        axes = np.expand_dims(axes, 0)

    views = [("Plan (X-Y)", 0, 1), ("Side (X-Z)", 0, 2)]

    for row, (name, transform, rmse, aligned, history, ms, _) in enumerate(methods):
        phi, abs_phi = _residuals(aligned)
        distances, indices = tree.query(aligned)
        vectors = cad_points[indices] - aligned

        # downsample arrows
        n = min(n_arrows, aligned.shape[0])
        sel = np.random.choice(aligned.shape[0], size=n, replace=False)

        for col, (title, xd, yd) in enumerate(views):
            ax = axes[row, col]
            ax.scatter(cad_points[:, xd], cad_points[:, yd], s=0.8, c="#bbbbbb",
                       alpha=0.35, label="CAD", edgecolors="none")
            sc = ax.scatter(aligned[:, xd], aligned[:, yd], s=14, c=abs_phi,
                            cmap=cmap, norm=norm, alpha=0.9, edgecolors="k",
                            linewidths=0.3, label="registered scan")
            ax.quiver(aligned[sel, xd], aligned[sel, yd],
                      vectors[sel, xd], vectors[sel, yd],
                      angles="xy", scale_units="xy", scale=1.0,
                      width=0.0035, headwidth=3, headlength=4,
                      color="#333333", alpha=0.75, label="deviation")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(("X", "Y", "Z")[xd] + " [mm]", fontsize=8)
            ax.set_ylabel(("X", "Y", "Z")[yd] + " [mm]", fontsize=8)
            ax.set_title(f"{name} – {title}", fontsize=8.5)
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=6, loc="upper right", markerscale=1.0, framealpha=0.9)

            # mean residual annotation
            ax.text(0.02, 0.98, f"mean |SDF| {np.mean(abs_phi):.3f} mm",
                    transform=ax.transAxes, fontsize=7,
                    verticalalignment="top", bbox=dict(boxstyle="round,pad=0.25",
                    fc="white", ec="#cccccc", alpha=0.85))

    cbar_ax = fig.add_axes([0.922, 0.11, 0.017, 0.78])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                 cax=cbar_ax, label="|SDF| residual [mm]")
    fig.suptitle("Orthographic residual & deviation maps per method", fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.91, top=0.92, bottom=0.08, wspace=0.22, hspace=0.42)
    path = _save(fig, output_dir, "residual_maps.png")
    return path


def save_residual_histogram(output_dir, methods):
    """Overlaid histograms of |SDF| residual per method."""
    fig, ax = plt.subplots(figsize=(9, 4.0))
    bins = np.linspace(0.0, _global_residual_vmax(methods, percentile=100.0), 40)

    for name, _, _, aligned, _, _, _ in methods:
        _, abs_phi = _residuals(aligned)
        ax.hist(abs_phi, bins=bins, color=METHOD_COLORS[name], alpha=0.62,
                label=f"{name}  (mean {np.mean(abs_phi):.3f} mm)",
                density=True, edgecolor="k", linewidth=0.4)
        ax.axvline(np.mean(abs_phi), color=METHOD_COLORS[name], linestyle="--", lw=1.1)

    ax.set_xlabel("|SDF| residual [mm]")
    ax.set_ylabel("Density")
    ax.set_title("Point-to-surface residual distribution")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, output_dir, "residual_histogram.png")


def _draw_part_surfaces(axis, sampling_rate=0.06, alpha=0.25, point_size=1.2):
    from .parts import PARTS, sample_part_surface
    for name in ("base plate", "web"):
        cloud = sample_part_surface(name, sampling_rate=sampling_rate)
        axis.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2],
                     s=point_size, c=PART_COLORS[name], alpha=alpha,
                     depthshade=False, label=name)


def save_parts_overview_enhanced(output_dir, sampling_rate=0.06):
    """T-joint assembly in isometric, front, plan and right views."""
    from .parts import PARTS, HOLE, PART_COLORS
    from matplotlib.lines import Line2D

    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(15, 10))

    views = [
        ("Isometric", (24, 38)),
        ("Front (X-Z)", (0, -90)),
        ("Plan (X-Y)", (89, -90)),
        ("Right (Y-Z)", (0, 0)),
    ]

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=PART_COLORS["base plate"],
               label="base plate 200 x 100 x 4 mm"),
        Line2D([0], [0], marker="o", linestyle="", color=PART_COLORS["web"],
               label="web 200 x 4 x 80 mm"),
        Line2D([0], [0], color=PART_COLORS["hole"], label="dia 24 mm hole"),
    ]

    for index, (title, (elev, azim)) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, index, projection="3d")
        _draw_part_surfaces(ax, sampling_rate=sampling_rate, alpha=0.4, point_size=1.4)
        ax.set_box_aspect((200, 100, 84))
        ax.set_title(title, fontsize=10)
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(labelsize=7)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_edgecolor("#cccccc"); pane.set_alpha(0.25)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("X [mm]", fontsize=8)
        ax.set_ylabel("Y [mm]", fontsize=8)
        ax.set_zlabel("Z [mm]", fontsize=8)

    # legend only on the isometric panel
    fig.axes[0].legend(handles=handles, fontsize=8, loc="upper left", framealpha=0.95)
    fig.suptitle("T-joint assembly - mechanical solids (multi-view)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(output_dir, "parts_overview_enhanced.png")
    fig.savefig(path, dpi=FIG_DPI, facecolor="white")
    plt.close(fig)
    return path


def save_parts_separated_enhanced(output_dir, sampling_rate=0.06):
    """Each solid isolated with its SDBox mid-plane contour field."""
    from .parts import PARTS, PART_COLORS, part_sdf, sample_part_surface

    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(12, 5.2))

    for index, name in enumerate(("base plate", "web"), start=1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        cloud = sample_part_surface(name, sampling_rate=max(sampling_rate, 0.10))
        ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2],
                   s=3, c=PART_COLORS[name], alpha=0.8, depthshade=False)

        box = PARTS[name]
        centre_z = 0.5 * (box["min"][2] + box["max"][2])
        grid_x, grid_y = np.meshgrid(
            np.linspace(-30, 230, 160), np.linspace(-40, 140, 160))
        probe = np.column_stack(
            [grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, centre_z)])
        field = part_sdf(probe, name).reshape(grid_x.shape)
        plane_z = box["min"][2] - 20.0
        ax.contourf(grid_x, grid_y, field, levels=14, offset=plane_z,
                    cmap="Blues_r", alpha=0.5)
        ax.contour(grid_x, grid_y, field, levels=[0.0], offset=plane_z,
                   colors="k", linewidths=1.1)

        size = np.asarray(box["max"]) - np.asarray(box["min"])
        ax.set_title(f"{name} – {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm", fontsize=9)
        ax.set_box_aspect((200, 100, 84))
        ax.view_init(elev=26, azim=40)
        ax.tick_params(labelsize=7)

    fig.suptitle("Solids shown separately – SDBox mid-plane contour slice", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(output_dir, "parts_separated_enhanced.png")
    fig.savefig(path, dpi=FIG_DPI, facecolor="white")
    plt.close(fig)
    return path


def generate_all(output_dir, cad_points, scan_points, methods, true_angle, true_translation):
    """Run every improved visualisation and return the saved paths."""
    paths = []
    paths.append(save_convergence_detail(output_dir, methods))
    paths.append(save_metrics_summary(output_dir, methods, true_angle, true_translation))
    paths.append(save_alignment_3d(output_dir, cad_points, scan_points, methods))
    paths.append(save_residual_maps(output_dir, cad_points, methods))
    paths.append(save_residual_histogram(output_dir, methods))
    paths.append(save_parts_overview_enhanced(output_dir))
    paths.append(save_parts_separated_enhanced(output_dir))
    return paths
