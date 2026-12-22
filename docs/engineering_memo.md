# Engineering Memo: FNO Surrogates for 2D Shallow Water Channel Flow (TELEMAC-2D)

**Summary Metrics:** 37,446 converged runs (12,482 per bed morphology) | 0.3–3 ms GPU inference vs. 1–5 min CPU TELEMAC-2D ($10^4\text{–}10^6\times$ speedup) | Inverse bed (`ID`) $R^2 \ge 0.990$, $H$ $R^2 = 1.000$, $n$ $R^2 \ge 0.987$ | Physics-informed loss wins: 0 / 12 (data-driven Huber won all Optuna sweeps)

---

## 1. Executive Summary

This memo evaluates Fourier Neural Operator (FNO) surrogates trained to replace TELEMAC-2D for steady-state 2D shallow water channel flow across both direct prediction ($H, U, V$) and inverse reconstruction of bed bathymetry ($z_b$, denoted $B$), Manning's roughness ($n$), inflow ($Q_0$), and turbulent viscosity ($\nu_t$). Across 37,446 converged simulations spanning three bed morphologies (`SLOPE`, `NOISE`, `BARS`), dimensional inverse FNOs achieved $R^2 \ge 0.990$ on $B$, $R^2 = 1.000$ on $H$, and $R^2 \ge 0.987$ on $n$ on isolated test sets. Trained models infer in $0.3$–$3\text{ ms}$ on an NVIDIA RTX 4090 GPU versus $1$–$5\text{ min}$ per TELEMAC-2D run on a 4-core CPU ($10^4\text{–}10^6\times$ speedup). In this data-rich regime, purely data-driven Huber loss outperformed physics-informed PDE residual regularization across all 12 Optuna-tuned configurations.

---

## 2. Solver & Data Verification (V&V)

Benchmarks were generated with TELEMAC-2D (v8p4) solving the conservative 2D Saint-Venant finite-volume equations (`SAINT-VENANT FV`, `TREATMENT OF THE LINEAR SYSTEM = 2`, Method of Characteristics advection `SCHEME = 1`, `SOLVER ACCURACY = 1.E-8`, Manning friction `LAW = 4`, and constant eddy viscosity `TURBULENCE MODEL = 1`). The domain models a $12\text{ m} \times 0.3\text{ m}$ laboratory channel on a $4,411$-node triangular mesh aligned to a $401 \times 11$ grid ($\Delta x \approx 3\text{ cm}$), verified via mesh-independence checks. Adaptive time-stepping enforced $\text{CFL} \le 0.9$ up to $30.0\text{ s}$ with `STOP CRITERIA = 1e-5; 1e-5; 1e-5`.

To guarantee balanced hydraulic coverage without solver instability, the data pipeline enforces three verification gates:

* **LHS Regime Sampling:** Latin Hypercube Sampling (14,161 initial points) spans dimensionless parameters ($Fr, H_r, Re_t, M, Ar$), inverted to dimensional inputs and classified by normal ($y_n$) versus critical ($y_c$) depth. Stratified subsampling yields 12,482 balanced subcritical ($y_n > y_c$) and supercritical ($y_n \le y_c$) runs per morphology (80% development with 5-fold cross-validation; 20% isolated test set).
* **Regime-Matched Boundary Conditions:** Subcritical runs prescribe inflow $Q_0$ upstream and depth $H_0$ downstream; supercritical runs prescribe both $Q_0$ and $H_0$ upstream with a free outlet.
* **Flux-Balance Rejection:** External steady-state verification enforces global mass conservation $|Q_{\text{in}} - Q_{\text{out}}| < 1 \times 10^{-3}\text{ m}^3\text{s}^{-1}$. Unbalanced runs or logs lacking converged flux values are rejected and re-queued before HDF5 consolidation.

---

## 3. Quantitative Results & Physics-Loss Findings

Table 1 summarizes isolated test-set accuracy across all three geometries for Direct Dimensional (`DD`), Direct Dimensionless (`DA`), Inverse Dimensional (`ID`), and Inverse Dimensionless (`IA`) formulations, alongside `BARS` RMSE and SMAPE from diagnostic scatter evaluations. Outside the table, `ID` also recovered $\nu_t$ at $R^2 = 0.984$–$0.999$, whereas `DA` velocities degraded ($U^*$ $R^2 = 0.196$–$0.622$; $V^*$ $R^2 = 0.002$–$0.684$).

| Formulation & Var | SLOPE (MAE / $R^2$) | NOISE (MAE / $R^2$) | BARS (MAE / $R^2$) | BARS (RMSE / SMAPE) |
| :--- | :--- | :--- | :--- | :--- |
| **DD:** $H$ [m] | 0.0284 / 0.971 | 0.0334 / 0.967 | 0.0252 / 0.975 | 0.0447 / 8.38% |
| **DD:** $U$ [m/s] | 0.0595 / 0.863 | 0.0538 / 0.844 | 0.0431 / 0.916 | 0.2025 / 6.59% |
| **DD:** $V$ [m/s] | 0.0052 / -23.21* | 0.0242 / 0.007 | 0.0222 / 0.184 | 0.0494 / 160.83% |
| **DA:** $H^*$ [-] | 0.1658 / 0.982 | 0.3744 / 0.961 | 0.3361 / 0.967 | 0.5106 / 10.10% |
| **ID:** $B$ [m] | 0.0101 / 0.994 | 0.0293 / 0.990 | 0.0214 / 0.993 | 0.0495 / 6.79% |
| **ID:** $H$ [m] | 0.0080 / 1.000 | 0.0184 / 1.000 | 0.0106 / 1.000 | 0.0213 / 4.54% |
| **ID:** $n$ [$\text{s}\cdot\text{m}^{-1/3}$] | 0.0069 / 1.000 | 0.0102 / 0.987 | 0.0040 / 0.996 | 0.0123 / 2.86% |
| **ID:** $Q_0$ [$m^3$/s] | 0.0065 / 0.999 | 0.0189 / 0.979 | 0.0080 / 0.991 | 0.0369 / 4.98% |
| **IA:** $B^*$ [-] | 0.0049 / 0.998 | 0.0656 / 0.229 | 0.0447 / 0.800 | N/A (degraded) |

*\*Note on `SLOPE` `DD` $V$:* Planar beds have $V \approx 0$ everywhere, so near-zero variance makes $R^2$ ill-conditioned ($-23.21$) despite tiny absolute error ($\text{MAE} = 0.0052\text{ m/s}$).

After a one-time $4$–$6\text{ hr}$ Optuna/training cost, FNO inference runs in $0.3$–$3\text{ ms}$ (RTX 4090) versus $1$–$5\text{ min}$ for TELEMAC-2D (4-core CPU; $10^4\text{–}10^6\times$ speedup). Although dynamic **ReLoBRaLo** weighting ($\alpha = 0.999$, $T = 0.1$, $\rho = 0.99$) was implemented for Saint-Venant PDE residuals, Optuna TPE sweeps (100–200 trials/scenario) rejected `use_physics_loss: true` in all 12 scenarios due to momentum-residual gradient instability; purely data-driven Huber loss consistently won.

---

## 4. Validity Envelope & Operational Fallback Criteria

Surrogate predictions are strictly valid inside the sampled dimensionless envelope: $Fr \in [0.001, 10]$, $H_r \in [0.001, 30]$, $Re_t \in [100, 75{,}000]$, $M \in [0.001, 500]$, and $Ar \in [1, 40]$, on a $12\text{ m} \times 0.3\text{ m}$ rectangular channel ($401 \times 11$ grid) with bed perturbations within $\pm 0.1\text{ m}$ of the mean slope. Because inverse shallow-water reconstruction from surface velocities $(U, V)$ is mathematically ill-posed, the FNO resolves it only by learning a data-driven prior over the three trained morphology families (`SLOPE`, Gaussian-smoothed `NOISE` $\sigma = 0.95$, and sinusoidal alternating `BARS`). Transfer learning experiments (72 runs) confirmed negative transfer from simple (`SLOPE`) to complex (`BARS`/`NOISE`) beds, proving the prior does not extrapolate to unseen topologies.

Engineers must bypass the FNO and fall back to TELEMAC-2D (or a 3D solver) whenever any of the following conditions hold:

* **Out-of-Envelope Inputs or Geometries:** Any case outside the sampled parameter envelope above, or channels with meanders, confluences, abrupt steps, or non-rectangular cross-sections.
* **Secondary Flow & Transverse Accuracy:** Any direct-problem task requiring accurate transverse velocity $V$ on non-planar beds (`BARS`/`NOISE` $R^2 \le 0.184$; 11-node transverse grid limits resolution).
* **Dimensionless Inversion on Complex Beds:** Any inverse bathymetry task using dimensionless $B^*$ on `NOISE` or `BARS` (degraded/unstable $R^2$); always use the dimensional `ID` formulation.
* **Unmodeled Physics:** Transient flood waves, significant vertical accelerations or stratification, sidewall friction effects, or field measurements with uncharacterized sensor noise.

**Deployment Rule:** Use dimensional `ID` FNOs for sub-millisecond inverse screening inside the trained parameter and morphology envelope; trigger automatic TELEMAC-2D (or 3D solver) fallback whenever inputs, geometry, or required transverse-flow fidelity fall outside these bounds.
