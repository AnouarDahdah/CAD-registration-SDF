"""Decomposition of the T-joint into its individual mechanical solids.

The benchmark builds the T-joint from two signed boxes plus a drilled hole.
This module exposes those pieces separately so they can be coloured, measured
and visualised on their own instead of being merged into a single SDF union.
"""

import numpy as np

# Named mechanical pieces. Every entry is a solid box given by its min/max
# corner in the CAD frame (millimetres).
PARTS = {
    "base plate": {"min": [0.0, 0.0, -2.0], "max": [200.0, 100.0, 2.0]},
    "web": {"min": [0.0, 48.0, 0.0], "max": [200.0, 52.0, 80.0]},
}

# Hole drilled through the base plate and the web.
HOLE = {"center": [150.0, 25.0], "diameter": 24.0}

# Display colours (hex) and a stable draw order.
PART_COLORS = {
    "base plate": "#4C78A8",
    "web": "#F58518",
    "hole": "#E45756",
    "seam": "#54A24B",
}

PART_ORDER = ["base plate", "web", "hole", "seam"]


def part_sdf(points, part_name):
    """Signed distance to a single named part (no union with its neighbours)."""
    from .geometry import sd_box_3d

    box = PARTS[part_name]
    return sd_box_3d(points, box["min"], box["max"])


def hole_distance(points):
    """Unsigned radial distance to the hole wall, in the XY plane.

    Negative inside the drill, positive in the material.
    """
    points = np.asarray(points, dtype=float)
    cx, cy = HOLE["center"]
    radius = 0.5 * HOLE["diameter"]
    radial = np.hypot(points[:, 0] - cx, points[:, 1] - cy) - radius
    return radial


def label_points(points, tolerance=1.0):
    """Assign every point to the part it sits on.

    Returns an integer array of indices into PART_ORDER. Points closer than
    ``tolerance`` to more than one solid are assigned to the earlier part in
    ``PART_ORDER``, so the result is deterministic.
    """
    points = np.asarray(points, dtype=float)
    distances = np.stack(
        [np.abs(part_sdf(points, name)) for name in PARTS],
        axis=1,
    )
    labels = np.argmin(distances, axis=1)

    radial = hole_distance(points)
    in_hole = (np.abs(radial) < tolerance) & (points[:, 2] < PARTS["web"]["max"][2])
    labels = np.where(in_hole, PART_ORDER.index("hole"), labels)
    return labels


def part_clouds(points, tolerance=1.0):
    """Split a point cloud into ``{part_name: points}``."""
    points = np.asarray(points, dtype=float)
    labels = label_points(points, tolerance=tolerance)
    return {
        name: points[labels == index]
        for index, name in enumerate(PARTS)
    }


def sample_part_surface(part_name, sampling_rate=0.06, include_hole=True):
    """Densely sample the surface of a single part as a display mesh grid.

    Unlike :func:`cad_registration.geometry.sample_cad_tjoint` this keeps all
    six faces of the box, which is what you want when rendering a solid.
    """
    part = PARTS[part_name]
    lower = np.asarray(part["min"], dtype=float)
    upper = np.asarray(part["max"], dtype=float)
    size = upper - lower
    density = max(sampling_rate, 1e-3)

    faces = []
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        n_u = max(int(size[other[0]] * density), 2)
        n_v = max(int(size[other[1]] * density), 2)
        u = np.linspace(lower[other[0]], upper[other[0]], n_u)
        v = np.linspace(lower[other[1]], upper[other[1]], n_v)
        grid_u, grid_v = np.meshgrid(u, v)
        for face_axis_value in (lower[axis], upper[axis]):
            pts = np.empty((grid_u.size, 3))
            pts[:, axis] = face_axis_value
            pts[:, other[0]] = grid_u.ravel()
            pts[:, other[1]] = grid_v.ravel()
            faces.append(pts)

    cloud = np.vstack(faces)
    if include_hole:
        radial = hole_distance(cloud)
        # Remove points whose XY lies inside the drill, but only where the
        # hole actually passes through (base plate and web, below the top).
        inside_drill = radial < 0.0
        through = cloud[:, 2] <= PARTS["web"]["max"][2]
        cloud = cloud[~(inside_drill & through)]
    return cloud


def part_volumes():
    """Analytic volume of each solid in mm^3, with the hole removed."""
    import math

    volume = {}
    for name, box in PARTS.items():
        lower = np.asarray(box["min"], dtype=float)
        upper = np.asarray(box["max"], dtype=float)
        volume[name] = float(np.prod(upper - lower))

    hole_area = math.pi * (0.5 * HOLE["diameter"]) ** 2
    base_height = PARTS["base plate"]["max"][2] - PARTS["base plate"]["min"][2]
    web_height = PARTS["web"]["max"][2] - PARTS["web"]["min"][2]
    volume["base plate"] -= hole_area * base_height
    volume["web"] -= hole_area * web_height
    return volume


def part_bounding_boxes():
    """Per-part bounding boxes as ``{name: (min, max)}`` for annotation."""
    return {
        name: (
            np.asarray(box["min"], dtype=float),
            np.asarray(box["max"], dtype=float),
        )
        for name, box in PARTS.items()
    }
