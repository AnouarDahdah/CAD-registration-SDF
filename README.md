# CAD Registration: KD-Tree ICP, SDF and Hybrid

A modular synthetic **T-joint registration benchmark** that compares three 3D pose-estimation strategies:

| Method | Idea |
|---|---|
| **KD-tree ICP** | Point-to-point iterative closest point with nearest neighbours from a KD-tree |
| **SDF** | Projection of scan points onto the surface of an exact signed distance function |
| **Hybrid** | KD-tree ICP for the global basin, then SDF refinement for the surface-aware local fit |

The synthetic scan is a rigidly transformed, noisy, partial observation of a T-joint CAD point cloud.
Each method estimates the **scan-to-CAD rigid transform**.

**Contents:** [Quick start](#quick-start) · [Results](#results-seed-42) · [Registration problem](#registration-problem) · [KD-tree ICP](#kd-tree-icp) · [T-joint SDF](#t-joint-sdf) · [SDF registration](#sdf-registration) · [Hybrid](#hybrid-icpsdf-registration) · [Metrics](#evaluation-metrics) · [Structure](#project-structure) · [Notes](#notes-and-limitations)

---

## Quick start

Run from the directory that contains the `cad_registration/` folder (works in PowerShell, bash and zsh):

```bash
pip install numpy scipy matplotlib
python -m cad_registration.run --seed 42 --sampling-rate 0.06 --noise 0.30 --angle 35 --output results
```

| Flag | Value used | Meaning |
|---|---|---|
| `--seed` | `42` | Random seed for sampling and noise |
| `--sampling-rate` | `0.06` | Sampling density of the CAD cloud |
| `--noise` | `0.30` | Scan noise level |
| `--angle` | `35` | In-plane rotation applied to create the scan (degrees) |
| `--output` | `results` | Output directory |

Generated files:

- `results/convergence_and_metrics.png`: convergence curves and accuracy bars
- `results/3d_alignment.png`: CAD, initial scan and registered point clouds

---

## Results (seed 42)

| Metric | KD-Tree ICP | SDF | Hybrid |
|---|---:|---:|---:|
| RMSE (mm) ¹ | 0.5232 | 0.7319 | 0.3618 |
| Angle error (°) | 0.005 | 1.890 | **0.003** |
| Translation error (mm) | **0.013** | 6.634 | 0.025 |
| Runtime (ms) ² | 794.6 | 1271.8 | 41.2 |
| Torch clearance (mm) ³ | +6.00 | +6.00 | +6.00 |

Bold marks the best pose error against ground truth.

¹ The ICP RMSE is a point-to-point nearest-neighbour distance. The SDF and hybrid RMSE values are distances to the T-joint surface. They are different residuals, so rank methods by the pose errors, not by this row.
² The hybrid runtime is lower than the KD-tree ICP runtime it builds on, so it most likely excludes the ICP initialization. Add the two for an end-to-end cost.
³ Identical for all methods, see [Torch clearance](#torch-clearance).

![Convergence curves and accuracy metrics](results/convergence_and_metrics.png)

![CAD, initial scan and registered point clouds in 3D](results/3d_alignment.png)

These values come from synthetic data from a single seed. They illustrate the relative behaviour of the three algorithms. Real scan accuracy depends on sampling density, noise, visibility and CAD fidelity.

---

## Registration problem

A homogeneous pose is

$$
T=\begin{bmatrix}R&t\\0&1\end{bmatrix},\qquad R\in SO(3),\quad t\in\mathbb{R}^3 .
$$

Given scan points $`p_i`$ and their corresponding CAD points $`q_i`$ (the nearest CAD neighbour of $`p_i`$ in ICP), the cost is

$$
J(R,t)=\sum_{i\in I}\left\|Rp_i+t-q_i\right\|^2 ,
$$

where $`I`$ is the set of accepted correspondences.

**Kabsch / Procrustes solution.** Remove the centroids $`P_c`$ and $`Q_c`$, then form

$$
H=(P-P_c)^{T}(Q-Q_c),\qquad H=U\Sigma V^{T}.
$$

The optimal rotation and translation are

$$
R=V D U^{T},\qquad t=Q_c-RP_c,\qquad D=\mathrm{diag}\big(1,\,1,\,\det(VU^{T})\big).
$$

The matrix $`D`$ enforces $`\det(R)=+1`$, so the result is a proper rotation and never a reflection.

---

## KD-tree ICP

`run_kdtree_icp()` runs one registration for each of four initial angles and keeps the best result. Each run does the following:

1. Initialize $`R`$ and $`t`$ from the visible-CAD centre and the scan-centre separation.
2. Find the nearest CAD neighbour of every scan point with `scipy.spatial.cKDTree`.
3. Keep correspondences with distance $`d_i < 15\ \mathrm{mm}`$.
4. Solve the Kabsch alignment for the kept correspondences.
5. Update the accumulated transform.
6. Stop when $`\left|\mathrm{RMSE}_k-\mathrm{RMSE}_{k-1}\right| < 10^{-6}`$ or after 35 iterations.

The point-to-point residual is

$$
\mathrm{RMSE}_{\mathrm{ICP}}=\sqrt{\frac{1}{|I|}\sum_{i\in I}d_i^{2}},
$$

where $`d_i`$ is the KD-tree neighbour distance.

---

## T-joint SDF

The base and the web are axis-aligned boxes with corners $`b_{\min}`$ and $`b_{\max}`$. For a point $`p`$, define the box centre, half-size and offset (absolute value taken per component):

$$
c=\frac{b_{\min}+b_{\max}}{2},\qquad h=\frac{b_{\max}-b_{\min}}{2},\qquad q=\left|p-c\right|-h .
$$

The signed distance to one box is

$$
\mathrm{SDBox}(p)=\left\|\max(q,\,0)\right\|+\min\!\big(\max(q_x,q_y,q_z),\,0\big),
$$

with the component-wise $`\max(q,0)`$. The T-joint field is the minimum over the two boxes:

$$
\phi(p)=\min\big(\mathrm{SDBox}_{\mathrm{base}}(p),\ \mathrm{SDBox}_{\mathrm{web}}(p)\big).
$$

Sign convention:

- $`\phi(p)<0`$: inside the T-joint
- $`\phi(p)=0`$: on the surface
- $`\phi(p)>0`$: outside the T-joint

> The minimum of two box distances is the exact distance to their union for points outside and its zero level set is exactly the T-joint surface. Inside the solid it only underestimates the depth, which does not matter for registration because only points near the surface are used.

The surface normal estimate is

$$
\hat n(p)=\frac{\nabla\phi(p)}{\left\|\nabla\phi(p)\right\|+\epsilon},
$$

where $`\epsilon`$ is a small constant that avoids division by zero.

---

## SDF registration

Each scan point is projected onto the surface:

$$
p_i^{\mathrm{proj}}=p_i-\phi(p_i)\,\hat n(p_i).
$$

The pose step is the Kabsch alignment between $`p_i`$ and $`p_i^{\mathrm{proj}}`$. Only points with $`|\phi(p_i)|`$ below the current gate $`G_k`$ take part, where $`k`$ is the iteration index:

$$
G_k=\begin{cases}
30\ \mathrm{mm}, & k<10,\\[2pt]
8\ \mathrm{mm}, & k\ge 10 .
\end{cases}
$$

The SDF residual over the accepted set $`I`$ is

$$
\mathrm{RMSE}_{\mathrm{SDF}}=\sqrt{\frac{1}{|I|}\sum_{i\in I}\phi(p_i)^{2}} .
$$

---

## Hybrid ICP/SDF registration

The hybrid method starts from the best KD-tree ICP transform:

$$
T_0=T_{\mathrm{ICP}}^{\mathrm{best}} .
$$

It then runs SDF gradient projection for up to 100 iterations with a decreasing gate schedule:

$$
30\ \mathrm{mm}\ \rightarrow\ 15\ \mathrm{mm}\ \rightarrow\ 8\ \mathrm{mm}.
$$

The refined pose is accepted only if it improves the 8 mm SDF RMSE. KD-tree ICP selects the global basin and SDF refinement provides the surface-aware local fit.

---

## Evaluation metrics

### Pose error

For the estimated scan-to-CAD transform $`T`$, the code inverts it to obtain the CAD-to-scan estimate that is compared with the ground truth:

$$
T_{\mathrm{CAD}\to\mathrm{scan}}=T^{-1}.
$$

The planar angle error uses the wrapped angle difference:

$$
e_{\mathrm{angle}}=\left|\mathrm{wrap}\big(\mathrm{atan2}(R_{10},R_{00})-\theta_{\mathrm{true}}\big)\right|,
$$

where $`\mathrm{wrap}`$ maps an angle into $`(-\pi,\pi]`$. The translation error is

$$
e_t=\left\|t_{\mathrm{estimated}}-t_{\mathrm{true}}\right\|_2 .
$$

### Torch clearance

The sampled torch-line points lie on $`y=58`$ and $`z=8`$. The runner reports

$$
C=\min_i\ \phi\big(p_i^{\mathrm{torch}}\big).
$$

A positive $`C`$ means all sampled torch points lie outside the T-joint volume. A negative $`C`$ means penetration.

---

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

---

## Notes and limitations

- **Single seed.** The table shows one run. Repeat over several seeds and report mean and spread before drawing conclusions.
- **Different residuals.** The RMSE row mixes a point-to-point and a point-to-surface residual. Compare methods with the pose errors.
- **Torch clearance does not rank methods.** The value is identical for all three. Unless the torch points are transformed by each estimated pose before evaluation, it measures the CAD geometry only.
- **Synthetic data.** The scan is generated from the same CAD model that is used for registration. Real scans add CAD mismatch, occlusion and outliers.
