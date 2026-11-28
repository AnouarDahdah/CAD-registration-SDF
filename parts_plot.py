"""Per-part (per-solid) visualisation of the T-joint assembly."""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .parts import (
    HOLE,
    PARTS,
    PART_COLORS,
    PART_ORDER,
    hole_distance,
    part_clouds,
    part_sdf,
    part_volumes,
    sample_part_surface,
)


def _draw_parts(axis, sampling_rate=0.06, point_size=1.0, alpha=0.55, annotate=False):
    """Scatter every solid in its own colour on a 3D axis."""
    for name in ("base plate", "web"):
        cloud = sample_part_surface(name, sampling_rate=sampling_rate)
        axis.scatter(
            cloud[:, 0], cloud[:, 1], cloud[:, 2],
            s=point_size, c=PART_COLORS[name], alpha=alpha,
            depthshade=False, label=name,
        )

    _draw_hole(axis)
    _seam_line(axis)

    if annotate:
        base = PARTS["base plate"]
        web = PARTS["web"]
        axis.text(100.0, 50.0, base["min"][2] - 14.0, "base plate", ha="center", fontsize=8)
        axis.text(100.0, web["min"][1] - 16.0, 78.0, "web", ha="center", fontsize=8)
        axis.text(HOLE["center"][0], HOLE["center"][1], 6.0, "dia 24 hole",
                  ha="center", fontsize=7)

    axis.set_xlabel("X [mm]")
    axis.set_ylabel("Y [mm]")
    axis.set_zlabel("Z [mm]")


def _draw_hole(axis, color=None):
    """Draw the drilled hole as a ring of points on the top faces."""
    color = color or PART_COLORS["hole"]
    theta = np.linspace(0.0, 2.0 * np.pi, 160)
    radius = 0.5 * HOLE["diameter"]
    cx, cy = HOLE["center"]
    for z in (PARTS["base plate"]["max"][2], PARTS["web"]["max"][2]):
        axis.plot(
            cx + radius * np.cos(theta),
            cy + radius * np.sin(theta),
            np.full(theta.shape, z),
            color=color, linewidth=1.1, alpha=0.9,
        )


def _seam_line(axis, color=None):
    """Draw the weld seam where the web meets the base plate."""
    color = color or PART_COLORS["seam"]
    y = 0.5 * (PARTS["web"]["min"][1] + PARTS["web"]["max"][1])
    axis.plot(
        [0.0, 200.0], [y, y], [PARTS["base plate"]["max"][2]] * 2,
        color=color, linewidth=2.0, alpha=0.95,
    )


def save_parts_overview(output_dir, sampling_rate=0.06):
    """One PNG with isometric, front, plan and right views."""
    os.makedirs(output_dir, exist_ok=True)
    figure = plt.figure(figsize=(15, 11))

    views = [
        ("Isometric - all solids", (24, 38), True),
        ("Front (X-Z)", (0, -90), False),
        ("Plan (X-Y)", (89, -90), False),
        ("Right (Y-Z)", (0, 0), False),
    ]

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=PART_COLORS["base plate"],
               label="base plate 200 x 100 x 4"),
        Line2D([0], [0], marker="o", linestyle="", color=PART_COLORS["web"],
               label="web 200 x 4 x 80"),
        Line2D([0], [0], color=PART_COLORS["hole"], label="dia 24 hole"),
        Line2D([0], [0], color=PART_COLORS["seam"], label="weld seam"),
    ]

    for index, (title, (elev, azim), annotate) in enumerate(views, start=1):
        axis = figure.add_subplot(2, 2, index, projection="3d")
        _draw_parts(axis, sampling_rate=sampling_rate, point_size=1.2, alpha=0.5,
                    annotate=annotate)
        axis.set_title(title)
        axis.view_init(elev=elev, azim=azim)
        axis.set_box_aspect((200, 100, 84))
        axis.legend(handles=handles, fontsize=7, loc="upper left")

    figure.suptitle("T-joint assembly - mechanical solids", fontsize=13)
    figure.tight_layout()
    path = os.path.join(output_dir, "parts_overview.png")
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_parts_separated(output_dir, sampling_rate=0.06):
    """Each solid isolated in its own panel with its own SDBox field slice."""
    os.makedirs(output_dir, exist_ok=True)
    figure = plt.figure(figsize=(13, 5.5))

    for index, name in enumerate(("base plate", "web"), start=1):
        axis = figure.add_subplot(1, 2, index, projection="3d")
        cloud = sample_part_surface(name, sampling_rate=max(sampling_rate, 0.12))
        axis.scatter(
            cloud[:, 0], cloud[:, 1], cloud[:, 2],
            s=3, c=PART_COLORS[name], alpha=0.75, depthshade=False,
        )

        box = PARTS[name]
        centre_z = 0.5 * (box["min"][2] + box["max"][2])
        grid_x, grid_y = np.meshgrid(
            np.linspace(-30, 230, 140), np.linspace(-40, 140, 140)
        )
        probe = np.column_stack(
            [grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, centre_z)]
        )
        field = part_sdf(probe, name).reshape(grid_x.shape)
        plane_z = box["min"][2] - 18.0
        axis.contourf(grid_x, grid_y, field, levels=12, offset=plane_z,
                      cmap="Blues_r", alpha=0.45)
        axis.contour(grid_x, grid_y, field, levels=[0.0], offset=plane_z,
                     colors="k", linewidths=1.0)

        size = np.asarray(box["max"]) - np.asarray(box["min"])
        axis.set_title(f"{name} - {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm")
        axis.set_xlabel("X [mm]")
        axis.set_ylabel("Y [mm]")
        axis.set_zlabel("Z [mm]")
        axis.set_box_aspect((200, 100, 84))
        axis.view_init(elev=26, azim=40)

    figure.suptitle("Solids shown separately - own SDBox field (mid-plane slice)",
                    fontsize=12)
    figure.tight_layout()
    path = os.path.join(output_dir, "parts_separated.png")
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_parts_residuals(output_dir, registered_points, title_suffix=""):
    """Colour a registered scan by which solid it lands on, plus per-solid residual."""
    os.makedirs(output_dir, exist_ok=True)
    registered_points = np.asarray(registered_points, dtype=float)
    radial = hole_distance(registered_points)
    on_hole = np.abs(radial) < 1.5

    figure = plt.figure(figsize=(14, 6))

    axis = figure.add_subplot(1, 2, 1, projection="3d")
    _draw_parts(axis, sampling_rate=0.05, point_size=0.8, alpha=0.18)
    off_hole = ~on_hole
    axis.scatter(
        registered_points[off_hole, 0], registered_points[off_hole, 1],
        registered_points[off_hole, 2],
        s=4, c="#222222", alpha=0.6, depthshade=False, label="registered scan",
    )
    axis.scatter(
        registered_points[on_hole, 0], registered_points[on_hole, 1],
        registered_points[on_hole, 2],
        s=10, c=PART_COLORS["hole"], alpha=0.95, depthshade=False,
        label="points on hole wall",
    )
    axis.set_title(f"Registered scan on the solids {title_suffix}".strip())
    axis.set_xlabel("X [mm]")
    axis.set_ylabel("Y [mm]")
    axis.set_zlabel("Z [mm]")
    axis.set_box_aspect((200, 100, 84))
    axis.view_init(elev=24, azim=38)
    axis.legend(fontsize=8)

    axis_two = figure.add_subplot(1, 2, 2)
    base_field = np.abs(part_sdf(registered_points, "base plate"))
    web_field = np.abs(part_sdf(registered_points, "web"))
    owns_base = base_field <= web_field
    distances = [base_field[owns_base], web_field[~owns_base]]
    counts = [int(np.count_nonzero(owns_base)), int(np.count_nonzero(~owns_base))]
    means = [float(np.mean(d)) if d.size else 0.0 for d in distances]

    bars = axis_two.bar(
        ["base plate", "web"], means,
        color=[PART_COLORS["base plate"], PART_COLORS["web"]],
    )
    for bar, count, mean_value in zip(bars, counts, means):
        axis_two.text(
            bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
            f"{mean_value:.2f} mm\n({count} pts)",
            ha="center", va="bottom", fontsize=8,
        )
    axis_two.set_ylabel("mean |SDF| to owning solid [mm]")
    axis_two.set_title("Residual per solid")
    axis_two.grid(True, axis="y", alpha=0.3)

    figure.tight_layout()
    suffix = "_" + title_suffix.strip().replace(" ", "_").lower() if title_suffix.strip() else ""
    path = os.path.join(output_dir, f"parts_residuals{suffix}.png")
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_part_registrations(output_dir, registered_points, title_suffix="kd-tree icp"):
    """Save a registration view for each solid, with orthographic projections."""
    os.makedirs(output_dir, exist_ok=True)
    registered_by_part = part_clouds(registered_points)
    output_paths = []

    for name in ("base plate", "web"):
        points = registered_by_part[name]
        if not points.size:
            raise ValueError(f"No registered scan points assigned to {name}")

        surface = sample_part_surface(name, sampling_rate=0.08)
        residual = float(np.mean(np.abs(part_sdf(points, name))))
        bounds = PARTS[name]
        lower = np.asarray(bounds["min"], dtype=float)
        upper = np.asarray(bounds["max"], dtype=float)
        padding = max(float(np.max(upper - lower)) * 0.05, 2.0)
        size = upper - lower

        figure = plt.figure(figsize=(15, 5))
        axis_3d = figure.add_subplot(1, 3, 1, projection="3d")
        axis_3d.scatter(
            surface[:, 0], surface[:, 1], surface[:, 2],
            s=1.5, c=PART_COLORS[name], alpha=0.22, depthshade=False,
            label=f"{name} CAD",
        )
        axis_3d.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            s=5, c="#222222", alpha=0.75, depthshade=False,
            label="registered scan",
        )
        axis_3d.set_title("3D alignment")
        axis_3d.set_xlabel("X [mm]")
        axis_3d.set_ylabel("Y [mm]")
        axis_3d.set_zlabel("Z [mm]")
        axis_3d.set_xlim(lower[0] - padding, upper[0] + padding)
        axis_3d.set_ylim(lower[1] - padding, upper[1] + padding)
        axis_3d.set_zlim(lower[2] - padding, upper[2] + padding)
        axis_3d.set_box_aspect(np.maximum(size, np.max(size) * 0.08))
        axis_3d.view_init(elev=24, azim=38)
        axis_3d.legend(fontsize=8)

        projections = (
            ("Plan (X-Y)", (0, 1)),
            ("Side (X-Z)", (0, 2)),
        ) if name == "base plate" else (
            ("Front (X-Z)", (0, 2)),
            ("Side (Y-Z)", (1, 2)),
        )
        for index, (title, dimensions) in enumerate(projections, start=2):
            axis = figure.add_subplot(1, 3, index)
            x_dim, y_dim = dimensions
            axis.scatter(
                surface[:, x_dim], surface[:, y_dim],
                s=1.5, c=PART_COLORS[name], alpha=0.22, label="CAD",
            )
            axis.scatter(
                points[:, x_dim], points[:, y_dim],
                s=5, c="#222222", alpha=0.75, label="registered scan",
            )
            axis.set_title(title)
            axis.set_xlabel(("X", "Y", "Z")[x_dim] + " [mm]")
            axis.set_ylabel(("X", "Y", "Z")[y_dim] + " [mm]")
            axis.set_xlim(lower[x_dim] - padding, upper[x_dim] + padding)
            axis.set_ylim(lower[y_dim] - padding, upper[y_dim] + padding)
            axis.set_aspect("equal", adjustable="box")
            axis.grid(True, alpha=0.25)
            axis.legend(fontsize=8)

        figure.suptitle(
            f"{name.title()} - {title_suffix} | {len(points)} scan points | "
            f"mean |SDF| {residual:.2f} mm"
        )
        figure.tight_layout()
        filename = name.replace(" ", "_")
        path = os.path.join(output_dir, f"registration_{filename}.png")
        figure.savefig(path, dpi=160)
        plt.close(figure)
        output_paths.append(path)

    return output_paths


def parts_summary():
    """Human-readable table of the solids, their boxes and volumes."""
    volumes = part_volumes()
    lines = [f"{'Solid':<14}{'X [mm]':<16}{'Y [mm]':<16}{'Z [mm]':<16}{'Volume [mm^3]':>14}"]
    lines.append("-" * 76)
    for name in ("base plate", "web"):
        lower = PARTS[name]["min"]
        upper = PARTS[name]["max"]
        extent = [f"{lower[i]:.0f}..{upper[i]:.0f}" for i in range(3)]
        lines.append(
            f"{name:<14}{extent[0]:<16}{extent[1]:<16}{extent[2]:<16}{volumes[name]:>14.1f}"
        )
    return "\n".join(lines)
