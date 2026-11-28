"""KD-tree ICP, SDF projection and hybrid ICP/SDF registration."""

import time
import numpy as np
from scipy.spatial import cKDTree

from .geometry import tjoint_sdf, tjoint_sdf_grad
from .transforms import kabsch_svd, transform_from_pose


def run_kdtree_icp(scan_points, cad_points, cad_visible_center, angles=(0.0, 30.0, 180.0, 210.0), max_iterations=35):
    started = time.perf_counter()
    tree = cKDTree(cad_points)
    scan_center = scan_points.mean(axis=0)
    best_rmse = np.inf
    best_transform = np.eye(4)
    best_history = []
    pose_histories = {}

    for angle_deg in angles:
        angle = np.deg2rad(angle_deg)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        translation = cad_visible_center - rotation @ scan_center
        current_transform = transform_from_pose(rotation, translation)
        aligned = scan_points @ rotation.T + translation
        history = []

        for _ in range(max_iterations):
            distances, indices = tree.query(aligned)
            inliers = distances < 15.0
            if np.count_nonzero(inliers) < 20:
                break
            rmse = float(np.sqrt(np.mean(distances[inliers] ** 2)))
            history.append(rmse)

            step_rotation, step_translation = kabsch_svd(aligned[inliers], cad_points[indices[inliers]])
            aligned = aligned @ step_rotation.T + step_translation
            step_transform = transform_from_pose(step_rotation, step_translation)
            current_transform = step_transform @ current_transform

            if len(history) > 1 and abs(history[-2] - history[-1]) < 1e-6:
                break

        pose_histories[angle_deg] = history
        if history and history[-1] < best_rmse:
            best_rmse = history[-1]
            best_transform = current_transform
            best_history = history

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    aligned = scan_points @ best_transform[:3, :3].T + best_transform[:3, 3]
    return best_transform, best_rmse, aligned, best_history, elapsed_ms, pose_histories


def run_sdf_registration(scan_points, cad_visible_center, angles=(0.0, 30.0, 180.0, 210.0), max_iterations=100):
    started = time.perf_counter()
    scan_center = scan_points.mean(axis=0)
    best_rmse = np.inf
    best_transform = np.eye(4)
    best_history = []
    pose_histories = {}

    for angle_deg in angles:
        angle = np.deg2rad(angle_deg)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
        translation = cad_visible_center - rotation @ scan_center
        current_transform = transform_from_pose(rotation, translation)
        aligned = scan_points @ rotation.T + translation
        history = []

        for iteration in range(max_iterations):
            phi = tjoint_sdf(aligned)
            gate = 30.0 if iteration < 10 else 8.0
            inliers = np.abs(phi) < gate
            if np.count_nonzero(inliers) < 20:
                break

            rmse = float(np.sqrt(np.mean(phi[inliers] ** 2)))
            history.append(rmse)

            source = aligned[inliers]
            phi_in = phi[inliers]
            gradients = tjoint_sdf_grad(source)
            normals = gradients / (np.linalg.norm(gradients, axis=1, keepdims=True) + 1e-12)
            projected = source - phi_in[:, None] * normals

            step_rotation, step_translation = kabsch_svd(source, projected)
            aligned = aligned @ step_rotation.T + step_translation
            step_transform = transform_from_pose(step_rotation, step_translation)
            current_transform = step_transform @ current_transform

            if len(history) > 1 and abs(history[-2] - history[-1]) < 1e-6:
                break

        pose_histories[angle_deg] = history
        if history and history[-1] < best_rmse:
            best_rmse = history[-1]
            best_transform = current_transform
            best_history = history

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    aligned = scan_points @ best_transform[:3, :3].T + best_transform[:3, 3]
    phi_aligned = tjoint_sdf(aligned)
    return best_transform, best_rmse, aligned, phi_aligned, best_history, elapsed_ms, pose_histories


def run_hybrid_registration(scan_points, initial_transform, max_iterations=100):
    """Use KD/ICP pose as initialization, then refine with SDF projection."""
    started = time.perf_counter()
    current_transform = initial_transform.copy()
    aligned = scan_points @ current_transform[:3, :3].T + current_transform[:3, 3]
    best_transform = current_transform.copy()
    best_rmse = float("inf")
    history = []
    pose_history = [aligned.copy()]

    for iteration in range(max_iterations):
        phi = tjoint_sdf(aligned)
        gate = 30.0 if iteration < 10 else (15.0 if iteration < 30 else 8.0)
        inliers = np.abs(phi) < gate
        if np.count_nonzero(inliers) < 20:
            break

        rmse = float(np.sqrt(np.mean(phi[inliers] ** 2)))
        history.append(rmse)

        source = aligned[inliers]
        gradients = tjoint_sdf_grad(source)
        normals = gradients / (np.linalg.norm(gradients, axis=1, keepdims=True) + 1e-12)
        projected = source - phi[inliers, None] * normals

        step_rotation, step_translation = kabsch_svd(source, projected)
        aligned = aligned @ step_rotation.T + step_translation
        step_transform = transform_from_pose(step_rotation, step_translation)
        current_transform = step_transform @ current_transform

        candidate_aligned = scan_points @ current_transform[:3, :3].T + current_transform[:3, 3]
        candidate_phi = tjoint_sdf(candidate_aligned)
        candidate_mask = np.abs(candidate_phi) < 8.0
        if np.count_nonzero(candidate_mask) >= 20:
            candidate_rmse = float(np.sqrt(np.mean(candidate_phi[candidate_mask] ** 2)))
            if candidate_rmse < best_rmse:
                best_rmse = candidate_rmse
                best_transform = current_transform.copy()

        pose_history.append(candidate_aligned.copy())
        if len(history) > 1 and abs(history[-2] - history[-1]) < 1e-6:
            break

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    aligned = scan_points @ best_transform[:3, :3].T + best_transform[:3, 3]
    phi_aligned = tjoint_sdf(aligned)
    return best_transform, best_rmse, aligned, phi_aligned, history, pose_history, elapsed_ms
