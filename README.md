# CAD Registration: KD-Tree ICP, SDF and Hybrid

A modular synthetic T-joint registration benchmark comparing:

- KD-tree point-to-point ICP with multi-initialization
- Exact signed-distance-function (SDF) gradient projection
- Hybrid registration: KD-tree ICP initialization followed by SDF refinement

## Structure

```text
cad_registration/
├── geometry.py       Synthetic T-joint and exact SDF definitions
├── scan.py           Workshop scan simulation
├── transforms.py     Kabsch SVD and pose metrics
├── registration.py   ICP, SDF and hybrid registration algorithms
├── plotting.py       RMSE curves and 3D alignment plots
├── run.py            Complete command-line benchmark
└── __init__.py
```

## Install

```powershell
pip install numpy scipy matplotlib
```

Optional visualization package: `pip install open3d`.

## Run

From the parent directory:

```powershell
python -m cad_registration.run --seed 42 --sampling-rate 0.06 --noise 0.30 --angle 35 --output results
```

## Output

The runner prints a four-metric comparison and writes:

- `results/convergence_and_metrics.png`
- `results/3d_alignment.png`

## Metrics

- Residual RMSE in millimetres
- Rotation angle error in degrees
- Translation error in millimetres
- Runtime in milliseconds
- SDF torch clearance in millimetres

## Coordinate units

The synthetic T-joint dimensions and transform errors use millimetres.
