"""Render the T-joint solids individually.

Usage:
    cd C:\\Users\\anoue\\Downloads
    python -m cad_registration.visualize_parts --output results
"""

import argparse
import os

import numpy as np

from .geometry import sample_cad_tjoint
from .parts_plot import (
    parts_summary,
    save_parts_overview,
    save_part_registrations,
    save_parts_residuals,
    save_parts_separated,
)
from .registration import run_kdtree_icp
from .scan import simulate_scan


def main():
    parser = argparse.ArgumentParser(description="Visualise the T-joint mechanical solids")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-rate", type=float, default=0.06)
    parser.add_argument("--noise", type=float, default=0.30)
    parser.add_argument("--angle", type=float, default=35.0)
    parser.add_argument("--output", default="results")
    parser.add_argument("--skip-residuals", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    true_translation = np.array([300.0, 120.0, 50.0])
    cad_points, _ = sample_cad_tjoint(args.sampling_rate)
    visible_center = cad_points[cad_points[:, 0] < 175.0].mean(axis=0)

    print(parts_summary())

    output_dir = os.path.abspath(args.output)
    overview_path = save_parts_overview(output_dir, sampling_rate=args.sampling_rate)
    separated_path = save_parts_separated(output_dir, sampling_rate=args.sampling_rate)
    print("")
    print("Saved: " + overview_path)
    print("Saved: " + separated_path)

    if not args.skip_residuals:
        scan_points, _, _ = simulate_scan(
            cad_points, args.angle, true_translation, args.noise
        )
        _, _, aligned, _, _, _ = run_kdtree_icp(scan_points, cad_points, visible_center)
        registration_paths = save_part_registrations(output_dir, aligned)
        residuals_path = save_parts_residuals(
            output_dir, aligned, title_suffix="kd-tree icp"
        )
        for path in registration_paths:
            print("Saved: " + path)
        print("Saved: " + residuals_path)


if __name__ == "__main__":
    main()
