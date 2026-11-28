"""Synthetic T-joint geometry and exact signed-distance functions."""

import numpy as np


def sample_cad_tjoint(sampling_rate=0.06):
    n1 = int(200.0 * 100.0 * sampling_rate)
    pts_s1 = []
    while len(pts_s1) < n1:
        u, v = np.random.rand(), np.random.rand()
        x, y, z = u * 200.0, v * 100.0, 2.0
        if (x - 150.0) ** 2 + (y - 25.0) ** 2 < 12.0 ** 2:
            continue
        pts_s1.append([x, y, z])

    n2 = int(200.0 * 78.0 * sampling_rate)
    pts_s2 = [[np.random.rand() * 200.0, 52.0, 2.0 + np.random.rand() * 78.0] for _ in range(n2)]
    cad_cloud = np.vstack([pts_s1, pts_s2])
    seam_cad = np.array([[0.0, 52.0, 2.0], [200.0, 52.0, 2.0]])
    return cad_cloud, seam_cad


def sd_box_3d(points, box_min, box_max):
    points = np.asarray(points, dtype=float)
    box_min = np.asarray(box_min, dtype=float)
    box_max = np.asarray(box_max, dtype=float)
    center = 0.5 * (box_min + box_max)
    half_extents = 0.5 * (box_max - box_min)
    q = np.abs(points - center) - half_extents
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)


def tjoint_sdf(points):
    base = sd_box_3d(points, [0.0, 0.0, -2.0], [200.0, 100.0, 2.0])
    web = sd_box_3d(points, [0.0, 48.0, 0.0], [200.0, 52.0, 80.0])
    return np.minimum(base, web)


def tjoint_sdf_grad(points, eps=1e-3):
    points = np.asarray(points, dtype=float)
    gradient = np.zeros_like(points)
    for axis in range(3):
        delta = np.zeros(3)
        delta[axis] = eps
        gradient[:, axis] = (
            tjoint_sdf(points + delta) - tjoint_sdf(points - delta)
        ) / (2.0 * eps)
    return gradient
