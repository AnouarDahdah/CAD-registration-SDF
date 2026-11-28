# CAD Registration: KD-Tree ICP, SDF and Hybrid

A modular synthetic T-joint registration benchmark comparing three 3D pose-estimation strategies:

- KD-tree point-to-point iterative closest point (ICP)
- Exact signed-distance-function (SDF) gradient projection
- Hybrid registration: KD-tree ICP initialization followed by SDF refinement

The synthetic scan is a rigidly transformed and noisy partial observation of a T-joint CAD cloud. Registration estimates the scan-to-CAD rigid transform.

## Registration problem

A homogeneous pose is

$$
T=\begin{bmatrix}R&t\\0&1\end{bmatrix},\qquad R\in SO(3),\ t\in\mathbb R^3.
$$

Given scan point $p_i$ and CAD point $q_i$, ICP minimizes correspondences:

$$
J(R,t)=\sum_{i\in I}\left\|Rp_i+t-q_i\right\|^2.
$$

The Kabsch/Procrustes solution removes point centroids, forms

$$
H=(P-P_c)^T(Q-Q_c),
$$

uses $H=U\Sigma V^T$, and constructs

$$
R=V D U^T,\qquad t=Q_c-RP_c,
$$

where $D$ is chosen to enforce $\det(R)=+1$.

## KD-tree ICP

For each of four initial angles, `run_kdtree_icp()` performs:

1. Initialize $R$ and $t$ using the visible-CAD center and scan-center separation.
2. Find nearest CAD neighbors with `cKDTree`.
3. Keep correspondences with $d_i<15$ mm.
4. Solve Kabsch alignment for the inliers.
5. Update the accumulated transform.
6. Stop on an RMSE change below $10^{-6}$ or after 35 iterations.

The point-to-point residual is

$$
\operatorname{RMSE}_{ICP}=\sqrt{\frac{1}{|I|}\sum_{i\in I}d_i^2},
$$

where $d_i$ is the KD-tree neighbor distance.

## Exact T-joint SDF

The base and web are represented by signed box distances:

$$
\operatorname{SDBox}(p,b_{min},b_{max})=
\left\|\max(|p-c|-h,0)\right\|+
\min(\max_j q_j,0),
$$

with

$$
c=(b_{min}+b_{max})/2,\qquad h=(b_{max}-b_{min})/2,
$$

and

$$
q=|p-c|-h.
$$

The T-joint field is the exact box-distance union approximation:

$$
\phi(p)=\min(\operatorname{SDBox}_{base}(p),\operatorname{SDBox}_{web}(p)).
$$

The sign convention is:

- $\phi(p)<0$: point inside the T-joint
- $\phi(p)>0$: point outside the T-joint
- $\phi(p)=0$: point on the surface

The surface normal estimate is

$$
\hat n(p)=\frac{\nabla\phi(p)}{\|\nabla\phi(p)+\epsilon\|}.
$$

Each point is projected toward the surface according to

$$
p_i^{projected}=p_i-\phi(p_i)\hat n(p_i).
$$

The SDF step uses Kabsch alignment between $p_i$ and $p_i^{projected}$.

SDF gates are:

$$
G_t=\begin{cases}
30\text{ mm},&t<10\\
8\text{ mm},&t\geq10.
\end{cases}
$$

The SDF residual is

$$
\operatorname{RMSE}_{SDF}=\sqrt{\frac{1}{|I|}\sum_{i\in I}\phi(p_i)^2}.
$$

## Hybrid ICP/SDF registration

The hybrid method uses the best KD-tree ICP transform as the initial pose:

$$
T_0=T_{ICP}^{best}.
$$

It then applies SDF gradient projection for up to 100 iterations with gates:

$$
30\text{ mm}\rightarrow15\text{ mm}\rightarrow8\text{ mm}.
$$

The candidate pose is accepted only when it improves 8-mm SDF RMSE. This combination uses ICP for global basin selection and SDF for surface-aware local refinement.

## Pose metrics

For estimated scan-to-CAD transform $T$, the code inverts it to obtain the CAD-to-scan estimate:

$$
T_{CAD\leftarrow scan}=T^{-1}.
$$

The planar angle error is

$$
e_{angle}=\left|\operatorname{atan2}(R_{10},R_{00})-\theta_{true}\right|.
$$

The translation error is

$$
e_t=\|t_{estimated}-t_{true}\|_2.
$$

## Torch clearance

The sampled torch-line points have $y=58$ and $z=8$. The clearance reported by the runner is

$$
C=\min_i\phi(p_i^{torch}).
$$

A positive value indicates sampled torch points lie outside the T-joint volume; a negative value indicates penetration.

## Project structure

```text
cad_registration/
├── geometry.py       T-joint geometry and exact SDF
├── scan.py           Synthetic transform and noise
├── transforms.py     Kabsch SVD and pose metrics
├── registration.py   ICP, SDF and hybrid algorithms
├── plotting.py       Convergence and alignment plots
├── run.py            CLI runner
└── __init__.py
```

## Run

```powershell
pip install numpy scipy matplotlib
python -m cad_registration.run --seed 42 --sampling-rate 0.06 --noise 0.30 --angle 35 --output results
```

## Generated files

- `results/convergence_and_metrics.png`: convergence curves and accuracy bars
- `results/3d_alignment.png`: CAD, initial scan and registered point clouds

## Results for seed 42

```text
Metric             KD-Tree ICP   SDF          Hybrid
RMSE [mm]          0.5232        0.7319       0.3618
Angle error [deg]  0.005         1.890        0.003
Translation [mm]   0.013         6.634        0.025
Runtime [ms]       794.6         1271.8       41.2
Torch clearance    +6.00 mm      +6.00 mm     +6.00 mm
```

These values are from synthetic data and illustrate the relative behavior of the three algorithms. Real scan accuracy depends on sampling density, noise, visibility, and CAD fidelity.
