"""Rigid-transform and pose-metric helpers."""

import numpy as np


def kabsch_svd(source_points, target_points):
    source_center = source_points.mean(axis=0)
    target_center = target_points.mean(axis=0)
    covariance = (source_points - source_center).T @ (target_points - target_center)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0]) @ u.T
    translation = target_center - rotation @ source_center
    return rotation, translation


def align_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def transform_from_pose(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def pose_metrics(transform_scan_to_cad, true_angle_deg, true_translation):
    transform_cad_to_scan = np.linalg.inv(transform_scan_to_cad)
    estimated_rotation = transform_cad_to_scan[:3, :3]
    estimated_translation = transform_cad_to_scan[:3, 3]
    estimated_angle = float(np.rad2deg(np.arctan2(estimated_rotation[1, 0], estimated_rotation[0, 0])))
    angle_error = abs(estimated_angle - true_angle_deg)
    translation_error = float(np.linalg.norm(estimated_translation - true_translation))
    return estimated_angle, angle_error, estimated_translation, translation_error
