# SRRL-CGSMC-FxDO-SO3-Quadrotor

Fault-tolerant **path-invariance control** on $\mathrm{SO}(3)$ for a quadrotor UAV experiencing complete single-rotor failure, featuring:

- **Coupled Geometric Sliding Mode Control (CG-SMC)** on $\mathrm{SO}(3)$ with globally invertible coupling matrices $B_k \in \mathbb{R}^{3\times 3}$ for Rotors 1–4.
- **Bi-Limit Actuator-Aware Fixed-Time Disturbance Observer (FxDO)** accounting for first-order motor lag ($\tau_m = 15\,\text{ms}$).
- **Adaptive Active FDI** using angular-rate-adaptive torque-residual thresholding ($\gamma_{\text{FDI}}(\Omega_m) = 0.55 + 0.08\|\Omega_m\|$) with 8 ms persistence.
- **Dynamic Thrust-Aware Speed Scaling**, feasible 3-rotor acceleration envelope, and back-calculation **anti-windup** on auxiliary velocity state `v_aux`.
- **Safe Residual RL (TD3)** supervisory layer (50 Hz) with vanishing residual gate $\rho(s_t)$ and $C_4$ rotational symmetry mapping for zero-shot generalization.
- **Analytical Lie-Derivative QSF Baseline** (`controller_qsf_baseline.m`) and **RK4 integration on $\mathrm{SO}(3)$** with realistic attitude noise (`sigma_R = 0.005 rad`).

## Quick Start (MATLAB)

```matlab
clear functions;
main_run_all_q1
```

To export simulation data for figures (`d:/research/figures/figures_data.mat`):

```matlab
generate_figures_q1
```

## Key Files

| File | Description |
| :--- | :--- |
| `main_run_all_q1.m` | 7-scenario 50 s benchmark suite (incl. 100-run Monte Carlo) |
| `run_single_simulation.m` | RK4 on $\mathrm{SO}(3)$ simulator with sensor/attitude noise & metrics |
| `controller_srrl_cgsmc.m` | CG-SMC + Dynamic Speed Scaling + Anti-Windup + SRRL |
| `controller_qsf_baseline.m` | Analytical Lie-derivative QSF baseline |
| `fxdo_observer.m` | Bi-Limit Actuator-Aware FxDO |
| `fdi_active_detector.m` | Adaptive angular-rate Active FDI (Rotors 1–4) |
| `motor_allocation.m` | Unidirectional thrust allocation ($0 \le T_i \le 25\,\text{N}$) |
| `path_geometry.m` | 3D tilted circle & unseen 3D elliptical saddle path geometry |
| `rl_actor_infer.m`, `rl_actor_weights.m` | Safe Residual RL (TD3) actor inference & pre-trained weights |
| `train_srrl_td3.py` | PyTorch TD3 training script |
| `generate_figures_q1.m` | Export simulation trajectories & FDI residuals to `.mat` |
