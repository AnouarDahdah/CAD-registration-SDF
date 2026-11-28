"""Synthetic workshop scan generation."""

import numpy as np


def simulate_scan(cad_cloud, angle_deg=35.0, translation=(300.0, 120.0, 50.0), noise_std=0.30):
    visible = cad_cloud[cad_cloud[:, 0] < 175.0].copy()
    angle = np.deg2rad(angle_deg)
    true_rotation = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    true_translation = np.asarray(translation, dtype=float)
    scan_points = (
        visible @ true_rotation.T
        + true_translation
        + np.random.normal(0.0, noise_std, size=visible.shape)
    )
    return scan_points, true_rotation, true_translation
