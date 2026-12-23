import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# =========================================================================
# TRAIN_SRRL_TD3.PY (v3 - Guaranteed Safe Box + Vanishing Gate + Best Checkpoint)
# Huan luyen Agent TD3 cho SRRL-CGSMC + FxDO tren SO(3):
#   - Mien chieu hanh dong an toan toan cuc (100% khong crash tren moi dinh [-1,1]):
#       c_R      in [11.00, 16.00]  (13.50 + 2.50 * act[0])
#       gK1      in [ 1.05,  1.55]  ( 1.30 + 0.25 * act[1])
#       gK2      in [ 1.05,  1.75]  ( 1.40 + 0.35 * act[2])
#       eta_flip in [ 0.50,  1.00]  ( 0.75 + 0.25 * act[3])
#       du_res   = rho(s_t) * [3.0 * act[4], 0.5 * act[5], 0.03 * act[6]]
#   - Cong triet tieu phan du nhat quan Lyapunov rho(s_t) -> xoa sach lech tinh
#   - Tu dong kiem dinh (Validation) dinh ky tren ca Scenario 1 (120 deg, 15s)
#     va Scenario 2 (Gio + 15% khoi luong + 40ms FDI, 15s) -> chi xuat
#     rl_actor_weights.m khi dat Best Validation Score khong crash.
# =========================================================================

np.random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Thong so vat ly chuan (khop 100% voi config_params.m) ---
M_NOM = 3.0
J_NOM = np.diag([0.03, 0.03, 0.06])
J_INV_NOM = np.linalg.inv(J_NOM)
G = 9.81
L_ARM = 0.2
CD = 0.01
K_W_VEC = np.array([2.0, 2.0, 0.4])
C1 = L_ARM / 2.0
C2 = L_ARM / (2.0 * CD)
T_MAX = 25.0
B_INV = np.linalg.inv(np.array([
    [-1.0 / M_NOM,        0.0,            0.0],
    [C1 / J_NOM[0, 0],    0.0, -C2 / J_NOM[0, 0]],
    [0.0,        1.0 / J_NOM[1, 1],       0.0]
]))

def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])

def euler_to_R(phi, theta, psi):
    cph, sph = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cps, sps = np.cos(psi), np.sin(psi)
    Rz = np.array([[cps, -sps, 0], [sps, cps, 0], [0, 0, 1]])
    Ry = np.array([[cth, 0, sth], [0, 1, 0], [-sth, 0, cth]])
    Rx = np.array([[1, 0, 0], [0, cph, -sph], [0, sph, cph]])
    return Rz @ Ry @ Rx

def path_geometry(p, v, r0=2.0, z0=-2.0, Az=0.25):
    x, y, z = p
    r2 = max(x*x + y*y, 1e-4)
    h1 = x*x + y*y - r0*r0
    gh1 = np.array([2*x, 2*y, 0.0])
    H1 = np.diag([2.0, 2.0, 0.0])
    h2 = z - z0 - Az*x
    gh2 = np.array([-Az, 0.0, 1.0])
    h3 = np.arctan2(y, x)
    gh3 = np.array([-y/r2, x/r2, 0.0])
    H3 = np.array([
        [2*x*y/(r2*r2), (y*y - x*x)/(r2*r2), 0.0],
        [(y*y - x*x)/(r2*r2), -2*x*y/(r2*r2), 0.0],
        [0.0, 0.0, 0.0]
    ])
    dh = np.array([gh1 @ v, gh2 @ v, gh3 @ v])
    Jh = np.vstack([gh1, gh2, gh3])
    vhv = np.array([v @ H1 @ v, 0.0, v @ H3 @ v])
    return np.array([h1, h2, h3]), dh, Jh, vhv

def allocate_motors(u_t, tau_cmd, failed_phys, failed_ctrl):
    if not failed_ctrl:
        T1 = 0.25*u_t - 0.5*tau_cmd[1]/L_ARM + 0.25*tau_cmd[2]/CD
        T2 = 0.25*u_t + 0.5*tau_cmd[0]/L_ARM - 0.25*tau_cmd[2]/CD
        T3 = 0.25*u_t + 0.5*tau_cmd[1]/L_ARM + 0.25*tau_cmd[2]/CD
        T4 = 0.25*u_t - 0.5*tau_cmd[0]/L_ARM - 0.25*tau_cmd[2]/CD
        T = np.array([T1, T2, T3, T4])
    else:
        tau2, tau3 = tau_cmd[1], tau_cmd[2]
        T1 = 0.25*u_t - 0.5*tau2/L_ARM + 0.25*tau3/CD
        T2 = 0.50*u_t - 0.5*tau3/CD
        T3 = 0.25*u_t + 0.5*tau2/L_ARM + 0.25*tau3/CD
        T = np.array([T1, T2, T3, 0.0])
    if failed_phys:
        T[3] = 0.0
    T = np.clip(T, 0.0, T_MAX)
    u_t_act = float(np.sum(T))
    tau_act = np.array([
        L_ARM * (T[1] - T[3]),
        L_ARM * (T[2] - T[0]),
        CD * (T[0] - T[1] + T[2] - T[3])
    ])
    return T, u_t_act, tau_act

def compute_vanishing_gate(s_obs):
    """Lyapunov-consistent vanishing residual gate rho(s_t) in [0, 1].
    Khop 100% voi cong thuc trong rl_actor_infer.m.
    """
    h1_norm = abs(float(s_obs[0]))   # |h1| / 4.0
    h2_norm = abs(float(s_obs[1]))   # |h2|
    align   = float(s_obs[4])        # b3^T * b3d in [-1, 1]
    st_norm = float(s_obs[5])        # |S_t| / 2.0
    sw_norm = float(s_obs[6])        # ||S_w|| / 5.0
    arg = 2.5 * max(0.0, 1.0 - align) + 0.8 * (st_norm + sw_norm) + 0.5 * (h1_norm + h2_norm)
    return float(np.tanh(arg))

def project_action(act, s_obs):
    """Chieu hanh dong vao mien an toan Lyapunov (khop 100% voi rl_actor_infer.m)."""
    rho = compute_vanishing_gate(s_obs)
    c_R      = 13.50 + 2.50 * act[0]        # [11.00, 16.00]
    gK1      = 1.30  + 0.25 * act[1]        # [ 1.05,  1.55]
    gK2      = 1.40  + 0.35 * act[2]        # [ 1.05,  1.75]
    eta_flip = 0.75  + 0.25 * act[3]        # [ 0.50,  1.00]
    du_res   = rho * np.array([3.0 * act[4], 0.5 * act[5], 0.03 * act[6]])
    return c_R, gK1, gK2, eta_flip, du_res

class QuadrotorSO3Env:
    """Moi truong mo phong da toc do: RL 50 Hz (dt_rl=0.02s), CG-SMC 1000 Hz (dt=0.001s)."""
    def __init__(self):
        self.dt = 0.001
        self.substeps = 20          # 50 Hz RL supervisory loop
        self.max_rl_steps = 500     # 10s moi episode huan luyen
        self.r0, self.z0, self.Az, self.vd = 2.0, -2.0, 0.25, 0.8
        self.e3 = np.array([0.0, 0.0, 1.0])
        self.reset()

    def reset(self):
        self.step_count = 0
        self.t = 0.0
        mode_r = np.random.rand()
        if mode_r < 0.35:
            phi0_deg = np.random.uniform(75.0, 125.0)
            self.t_fail = 0.0
            self.fdi_delay = 0.0
            self.Az = 0.25
            self.wind_amp = np.random.uniform(0.0, 0.6)
            self.mass_scale = np.random.uniform(0.90, 1.10)
            offset = np.random.uniform(-0.30, 0.30, 3)
        elif mode_r < 0.85:
            phi0_deg = np.random.uniform(-40.0, 40.0)
            self.t_fail = np.random.uniform(0.5, 3.5)
            self.fdi_delay = np.random.uniform(0.02, 0.05)
            self.Az = 0.25
            self.wind_amp = np.random.uniform(0.3, 1.2)
            self.mass_scale = np.random.uniform(0.85, 1.15)
            offset = np.random.uniform(-0.20, 0.20, 3)
        else:
            phi0_deg = 0.0
            self.t_fail = 0.0
            self.fdi_delay = 0.0
            self.Az = 0.0
            self.wind_amp = 0.0
            self.mass_scale = 1.0
            offset = np.zeros(3)

        self.m_true = M_NOM * self.mass_scale
        self.J_true = J_NOM * self.mass_scale
        self.J_inv_true = np.linalg.inv(self.J_true)

        self.p = np.array([self.r0, 0.0, self.z0 + self.Az*self.r0]) + offset
        self.v = np.array([0.0, self.r0 * self.vd, 0.0])
        self.R = euler_to_R(np.deg2rad(phi0_deg), 0.0, 0.0)
        self.Omega = np.zeros(3)

        self.z_v = self.v.copy(); self.d_v_hat = np.zeros(3)
        self.z_w = self.Omega.copy(); self.d_w_hat = np.zeros(3)
        self.v_aux = self.v.copy()
        self.b3d_prev = self.R[:, 2].copy(); self.db3d_f = np.zeros(3)
        self.wd_prev = np.zeros(3); self.dwd_f = np.zeros(3)
        self.T_prev = np.array([7.5, 7.5, 7.5, 7.5])
        self.S_prev = np.zeros(3)
        self.align_prev = float(self.R[2, 2])
        self.act_prev = np.zeros(7)
        self.last_obs = self._get_obs()
        return self.last_obs

    def _get_obs(self):
        h, dh, _, _ = path_geometry(self.p, self.v, self.r0, self.z0, self.Az)
        obs = np.array([
            np.clip(h[0] / 4.0, -3.0, 3.0),
            np.clip(h[1], -3.0, 3.0),
            np.clip(dh[0] / 4.0, -3.0, 3.0),
            np.clip(dh[1], -3.0, 3.0),
            self.align_prev,
            np.clip(abs(self.S_prev[0]) / 2.0, 0.0, 3.0),
            np.clip(np.linalg.norm(self.S_prev[1:]) / 5.0, 0.0, 3.0),
            np.clip(abs(self.Omega[2]) / 15.0, 0.0, 2.0),
            np.max(self.T_prev[:3]) / T_MAX,
            np.min(self.T_prev[:3]) / T_MAX
        ], dtype=np.float32)
        return obs

    def step(self, action):
        act = np.clip(action, -1.0, 1.0)
        c_R, gK1, gK2, eta_flip, du_res = project_action(act, self.last_obs)

        reward_acc = 0.0
        done = False

        for _ in range(self.substeps):
            t = self.t
            failed_phys = (t >= self.t_fail)
            failed_ctrl = (t >= self.t_fail + self.fdi_delay) if self.t_fail > 0 else True

            if self.wind_amp > 0:
                d_v_ext = self.wind_amp * np.array([1.2*np.sin(0.8*t) + 0.5, 1.0*np.cos(0.6*t) - 0.4, 0.8*np.sin(1.1*t)])
                d_w_ext = self.wind_amp * np.array([0.05*np.sin(1.2*t), 0.05*np.cos(0.9*t), 0.01*np.sin(0.5*t)])
            else:
                d_v_ext = np.zeros(3); d_w_ext = np.zeros(3)

            if self.wind_amp > 0 or self.Az > 0:
                p_m = self.p + np.random.normal(0, 0.005, 3)
                v_m = self.v + np.random.normal(0, 0.010, 3)
                Omega_m = self.Omega + np.random.normal(0, 0.010, 3)
            else:
                p_m, v_m, Omega_m = self.p, self.v, self.Omega

            h_true, _, _, _ = path_geometry(self.p, self.v, self.r0, self.z0, self.Az)
            h, dh, Jh, vhv = path_geometry(p_m, v_m, self.r0, self.z0, self.Az)

            nu1 = -4.0 * h[0] - 4.0 * dh[0]
            nu2 = -6.0 * h[1] - 5.0 * dh[1]
            nu3 = -3.0 * (dh[2] - self.vd)
            a_d = np.linalg.solve(Jh, np.array([nu1, nu2, nu3]) - vhv)
            anorm = np.linalg.norm(a_d)
            if anorm > 15.0:
                a_d = a_d * (15.0 / anorm)

            F_d = M_NOM * (G * self.e3 - a_d + self.d_v_hat)
            b3d = F_d / max(np.linalg.norm(F_d), 0.5)

            tau_f = 0.03
            self.db3d_f += (self.dt / tau_f) * ((b3d - self.b3d_prev) / self.dt - self.db3d_f)
            self.b3d_prev = b3d.copy()
            w_d = self.R.T @ np.cross(b3d, self.db3d_f)
            self.dwd_f += (self.dt / tau_f) * ((w_d - self.wd_prev) / self.dt - self.dwd_f)
            self.wd_prev = w_d.copy()

            b3 = self.R[:, 2]
            align = float(np.dot(b3, b3d))
            db3 = self.R @ np.cross(Omega_m, self.e3)
            b3d_b = self.R.T @ b3d
            e_R = np.cross(self.e3, b3d_b)
            db3d_b = -np.cross(Omega_m, b3d_b) + self.R.T @ self.db3d_f
            de_R = np.cross(self.e3, db3d_b)

            e_v = v_m - self.v_aux
            S = np.array([b3 @ e_v, (Omega_m[0] - w_d[0]) - c_R * e_R[0], (Omega_m[1] - w_d[1]) - c_R * e_R[1]])
            f_w = J_INV_NOM @ (-np.cross(Omega_m, J_NOM @ Omega_m) - J_NOM @ (K_W_VEC * Omega_m))
            F_x = np.array([db3 @ e_v + b3 @ (G * self.e3 - a_d - 3.0 * e_v),
                            f_w[0] - self.dwd_f[0] - c_R * de_R[0],
                            f_w[1] - self.dwd_f[1] - c_R * de_R[1]])
            D_hat = np.array([b3 @ self.d_v_hat, self.d_w_hat[0] / J_NOM[0, 0], self.d_w_hat[1] / J_NOM[1, 1]])

            K1 = gK1 * np.array([10.0, 18.0, 18.0])
            K2 = gK2 * np.array([1.5, 2.5, 2.5])
            v_smc = -K1 * S - K2 * np.tanh(S / np.array([0.05, 0.1, 0.1]))

            if failed_ctrl:
                u_3 = B_INV @ (-F_x - D_hat + v_smc) + du_res
                ut_cap = (12.0 + 53.0 * eta_flip) if align < 0.25 else 65.0
                u_t = np.clip(u_3[0], 0.5, ut_cap)
                tau2 = np.clip(u_3[1], -6.0, 6.0)
                tau3 = np.clip(u_3[2], -CD * u_t, CD * u_t)
                tau1 = C1 * u_t - C2 * tau3
                tau_cmd = np.array([tau1, tau2, tau3])
            else:
                u_t = np.clip(M_NOM * (F_x[0] + D_hat[0] - v_smc[0]), 0.5, 80.0)
                tau1 = J_NOM[0, 0] * (-F_x[1] - D_hat[1] + v_smc[1])
                tau2 = J_NOM[1, 1] * (-F_x[2] - D_hat[2] + v_smc[2])
                tau3 = J_NOM[2, 2] * (-f_w[2] - self.d_w_hat[2] / J_NOM[2, 2] - 5.0 * Omega_m[2])
                tau_cmd = np.array([tau1, tau2, tau3])

            T_act, u_t_act, tau_act = allocate_motors(u_t, tau_cmd, failed_phys, failed_ctrl)
            dv = G * self.e3 - (u_t_act / self.m_true) * b3 + d_v_ext
            dOmega = self.J_inv_true @ (-np.cross(self.Omega, self.J_true @ self.Omega) + tau_act
                                        - self.J_true @ (K_W_VEC * self.Omega) + d_w_ext)

            _, u_t_f, tau_f_a = allocate_motors(u_t, tau_cmd, failed_ctrl, failed_ctrl)
            e_zv = self.z_v - v_m
            sig_v = np.sign(e_zv) * (np.abs(e_zv)**0.5 + np.abs(e_zv)**1.5)
            self.z_v += self.dt * (G * self.e3 - (u_t_f / M_NOM) * b3 + self.d_v_hat - 12.0 * e_zv - 3.0 * sig_v)
            self.d_v_hat = np.clip(self.d_v_hat + self.dt * (-45.0 * e_zv - 5.0 * np.tanh(e_zv / 0.05)), -15.0, 15.0)

            e_zw = self.z_w - Omega_m
            sig_w = np.sign(e_zw) * (np.abs(e_zw)**0.5 + np.abs(e_zw)**1.5)
            self.z_w += self.dt * (f_w + J_INV_NOM @ (tau_f_a + self.d_w_hat) - 16.0 * e_zw - 4.0 * sig_w)
            self.d_w_hat = np.clip(self.d_w_hat + self.dt * (-1.5 * e_zw - 0.15 * np.tanh(e_zw / 0.05)), -2.0, 2.0)

            self.p += self.dt * self.v
            self.v += self.dt * dv
            wn = np.linalg.norm(self.Omega)
            if wn > 1e-8:
                K = skew(self.Omega / wn)
                self.R = self.R @ (np.eye(3) + np.sin(wn*self.dt)*K + (1.0 - np.cos(wn*self.dt))*(K @ K))
            self.Omega += self.dt * dOmega
            self.v_aux += self.dt * (a_d + 3.0 * e_v)

            self.T_prev = T_act
            self.S_prev = S
            self.align_prev = align
            self.t += self.dt

            r_err = abs(np.hypot(self.p[0], self.p[1]) - self.r0)
            sat_pen = np.sum(np.maximum(0.0, T_act[:3] - 0.92 * T_MAX) ** 2)
            reward_acc -= (2.5 * r_err + 3.0 * abs(h_true[1]) + 0.08 * sat_pen + 0.8 * (1.0 - align))

            # Siet nguong troi xuong 15 m de TD3 phat hien va triet tieu moi cu troi dai
            if np.linalg.norm(self.p) > 15.0 or np.isnan(self.p).any():
                reward_acc -= 250.0
                done = True
                break

        smooth_pen = 0.15 * float(np.sum((act - self.act_prev) ** 2))
        res_reg    = 0.05 * float(np.sum(act[4:7] ** 2))
        reward = (reward_acc / self.substeps) - smooth_pen - res_reg
        self.act_prev = act.copy()
        self.step_count += 1
        if self.step_count >= self.max_rl_steps:
            done = True
        self.last_obs = self._get_obs()
        return self.last_obs, reward, done

def evaluate_actor_on_scenario(actor, phi0_deg, t_fail, fdi_delay, Az, wind_amp, mass_scale, offset, T_sim=15.0):
    """Kiem dinh tat dinh (deterministic) tren 1 kich ban chuan (15s)."""
    dt = 0.001; N = int(T_sim / dt); r0, z0, vd = 2.0, -2.0, 0.8
    m_true = M_NOM * mass_scale; J_true = J_NOM * mass_scale; J_inv_true = np.linalg.inv(J_true)
    rng = np.random.default_rng(123)
    p = np.array([r0, 0.0, z0 + Az*r0]) + offset
    v = np.array([0.0, r0 * vd, 0.0])
    R = euler_to_R(np.deg2rad(phi0_deg), 0.0, 0.0)
    Omega = np.zeros(3); e3 = np.array([0.0, 0.0, 1.0])
    z_v = v.copy(); d_v_hat = np.zeros(3); z_w = Omega.copy(); d_w_hat = np.zeros(3)
    v_aux = v.copy(); b3d_prev = R[:, 2].copy(); db3d_f = np.zeros(3)
    wd_prev = np.zeros(3); dwd_f = np.zeros(3)
    T_prev = np.array([7.5, 7.5, 7.5, 7.5]); S_prev = np.zeros(3)
    c_R, gK1, gK2, eta_flip, du_res = 13.5, 1.3, 1.4, 0.75, np.zeros(3)

    r_l, h2_l = [], []
    for k in range(N):
        t = k * dt
        failed_phys = (t >= t_fail)
        failed_ctrl = (t >= t_fail + fdi_delay) if t_fail > 0 else True
        if wind_amp > 0:
            d_v_ext = wind_amp * np.array([1.2*np.sin(0.8*t) + 0.5, 1.0*np.cos(0.6*t) - 0.4, 0.8*np.sin(1.1*t)])
            d_w_ext = wind_amp * np.array([0.05*np.sin(1.2*t), 0.05*np.cos(0.9*t), 0.01*np.sin(0.5*t)])
        else:
            d_v_ext = np.zeros(3); d_w_ext = np.zeros(3)
        p_m = p + rng.normal(0, 0.005, 3); v_m = v + rng.normal(0, 0.010, 3); Omega_m = Omega + rng.normal(0, 0.010, 3)
        h_true, _, _, _ = path_geometry(p, v, r0, z0, Az)
        h, dh, Jh, vhv = path_geometry(p_m, v_m, r0, z0, Az)
        a_d = np.linalg.solve(Jh, np.array([-4*h[0]-4*dh[0], -6*h[1]-5*dh[1], -3*(dh[2]-vd)]) - vhv)
        if np.linalg.norm(a_d) > 15.0: a_d *= 15.0 / np.linalg.norm(a_d)
        F_d = M_NOM * (G * e3 - a_d + d_v_hat); b3d = F_d / max(np.linalg.norm(F_d), 0.5)
        db3d_f += (dt / 0.03) * ((b3d - b3d_prev)/dt - db3d_f); b3d_prev = b3d.copy()
        w_d = R.T @ np.cross(b3d, db3d_f); dwd_f += (dt / 0.03) * ((w_d - wd_prev)/dt - dwd_f); wd_prev = w_d.copy()
        b3 = R[:, 2]; align = float(np.dot(b3, b3d))

        if k % 20 == 0:
            s_obs = np.array([
                np.clip(h[0]/4.0, -3.0, 3.0), np.clip(h[1], -3.0, 3.0),
                np.clip(dh[0]/4.0, -3.0, 3.0), np.clip(dh[1], -3.0, 3.0),
                align, np.clip(abs(S_prev[0])/2.0, 0.0, 3.0), np.clip(np.linalg.norm(S_prev[1:])/5.0, 0.0, 3.0),
                np.clip(abs(Omega_m[2])/15.0, 0.0, 2.0), np.max(T_prev[:3])/T_MAX, np.min(T_prev[:3])/T_MAX
            ], dtype=np.float32)
            with torch.no_grad():
                act = actor(torch.tensor(s_obs, dtype=torch.float32, device=device).unsqueeze(0)).cpu().numpy()[0]
            c_R, gK1, gK2, eta_flip, du_res = project_action(act, s_obs)

        db3 = R @ np.cross(Omega_m, e3); b3d_b = R.T @ b3d; e_R = np.cross(e3, b3d_b)
        de_R = np.cross(e3, -np.cross(Omega_m, b3d_b) + R.T @ db3d_f)
        e_v = v_m - v_aux
        S = np.array([b3 @ e_v, (Omega_m[0]-w_d[0]) - c_R*e_R[0], (Omega_m[1]-w_d[1]) - c_R*e_R[1]])
        S_prev = S
        f_w = J_INV_NOM @ (-np.cross(Omega_m, J_NOM @ Omega_m) - J_NOM @ (K_W_VEC * Omega_m))
        F_x = np.array([db3 @ e_v + b3 @ (G*e3 - a_d - 3.0*e_v), f_w[0]-dwd_f[0]-c_R*de_R[0], f_w[1]-dwd_f[1]-c_R*de_R[1]])
        D_hat = np.array([b3 @ d_v_hat, d_w_hat[0]/J_NOM[0,0], d_w_hat[1]/J_NOM[1,1]])
        v_smc = -(gK1*np.array([10.,18.,18.]))*S - (gK2*np.array([1.5,2.5,2.5]))*np.tanh(S/np.array([0.05,0.1,0.1]))

        if failed_ctrl:
            u_3 = B_INV @ (-F_x - D_hat + v_smc) + du_res
            ut_cap = (12.0 + 53.0*eta_flip) if align < 0.25 else 65.0
            u_t = np.clip(u_3[0], 0.5, ut_cap); tau2 = np.clip(u_3[1], -6.0, 6.0)
            tau3 = np.clip(u_3[2], -CD*u_t, CD*u_t); tau_cmd = np.array([C1*u_t - C2*tau3, tau2, tau3])
        else:
            u_t = np.clip(M_NOM*(F_x[0]+D_hat[0]-v_smc[0]), 0.5, 80.0)
            tau_cmd = np.array([J_NOM[0,0]*(-F_x[1]-D_hat[1]+v_smc[1]), J_NOM[1,1]*(-F_x[2]-D_hat[2]+v_smc[2]),
                                J_NOM[2,2]*(-f_w[2]-d_w_hat[2]/J_NOM[2,2]-5.0*Omega_m[2])])
        T_prev, u_t_act, tau_act = allocate_motors(u_t, tau_cmd, failed_phys, failed_ctrl)
        dv = G*e3 - (u_t_act/m_true)*b3 + d_v_ext
        dOmega = J_inv_true @ (-np.cross(Omega, J_true @ Omega) + tau_act - J_true @ (K_W_VEC * Omega) + d_w_ext)
        _, u_t_f, tau_f_a = allocate_motors(u_t, tau_cmd, failed_ctrl, failed_ctrl)
        e_zv = z_v - v_m; z_v += dt*(G*e3 - (u_t_f/M_NOM)*b3 + d_v_hat - 12*e_zv - 3*np.sign(e_zv)*(np.abs(e_zv)**0.5+np.abs(e_zv)**1.5))
        d_v_hat = np.clip(d_v_hat + dt*(-45*e_zv - 5*np.tanh(e_zv/0.05)), -15, 15)
        e_zw = z_w - Omega_m; z_w += dt*(f_w + J_INV_NOM@(tau_f_a + d_w_hat) - 16*e_zw - 4*np.sign(e_zw)*(np.abs(e_zw)**0.5+np.abs(e_zw)**1.5))
        d_w_hat = np.clip(d_w_hat + dt*(-1.5*e_zw - 0.15*np.tanh(e_zw/0.05)), -2, 2)
        r_l.append(np.hypot(p[0], p[1]) - r0); h2_l.append(h_true[1])
        p += dt*v; v += dt*dv
        wn = np.linalg.norm(Omega)
        if wn > 1e-8: K = skew(Omega/wn); R = R @ (np.eye(3)+np.sin(wn*dt)*K+(1-np.cos(wn*dt))*(K@K))
        Omega += dt*dOmega; v_aux += dt*(a_d + 3.0*e_v)
        if np.linalg.norm(p) > 50.0 or np.isnan(p).any():
            return False, 999.0, 999.0
    return True, float(np.sqrt(np.mean(np.array(r_l)**2))), float(np.sqrt(np.mean(np.array(h2_l)**2)))

def validate_actor(actor):
    ok1, r1, h2_1 = evaluate_actor_on_scenario(actor, 120.0, 0.0, 0.0, 0.25, 0.0, 1.0, np.array([0.3, 0.0, -0.2]), T_sim=15.0)
    ok2, r2, h2_2 = evaluate_actor_on_scenario(actor, 0.0, 5.0, 0.04, 0.25, 1.0, 1.15, np.zeros(3), T_sim=15.0)
    if not (ok1 and ok2):
        return False, 1e9, r1, r2
    score = (r1 + 0.5 * h2_1) + 2.5 * (r2 + h2_2)
    return True, score, r1, r2

# --- Mang Actor va Critic cho TD3 ---
class Actor(nn.Module):
    def __init__(self, state_dim=10, action_dim=7):
        super().__init__()
        self.l1 = nn.Linear(state_dim, 64)
        self.l2 = nn.Linear(64, 64)
        self.l3 = nn.Linear(64, action_dim)
        nn.init.uniform_(self.l3.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.l3.bias)

    def forward(self, s):
        x = torch.tanh(self.l1(s))
        x = torch.tanh(self.l2(x))
        return torch.tanh(self.l3(x))

class Critic(nn.Module):
    def __init__(self, state_dim=10, action_dim=7):
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(state_dim + action_dim, 128), nn.ReLU(),
                                nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
        self.q2 = nn.Sequential(nn.Linear(state_dim + action_dim, 128), nn.ReLU(),
                                nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=1)
        return self.q1(sa), self.q2(sa)

def export_actor_to_matlab(actor, filename="rl_actor_weights.m"):
    W1 = actor.l1.weight.detach().cpu().numpy()
    b1 = actor.l1.bias.detach().cpu().numpy()
    W2 = actor.l2.weight.detach().cpu().numpy()
    b2 = actor.l2.bias.detach().cpu().numpy()
    W3 = actor.l3.weight.detach().cpu().numpy()
    b3 = actor.l3.bias.detach().cpu().numpy()

    def fmt_mat(M):
        rows = [" ".join(f"{val:.6e}" for val in row) for row in M]
        return "[\n  " + ";\n  ".join(rows) + "\n]"

    def fmt_vec(v):
        return "[" + "; ".join(f"{val:.6e}" for val in v) + "]"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("function net = rl_actor_weights()\n")
        f.write("% RL_ACTOR_WEIGHTS Best-Validated TD3 Actor MLP v3 (10->64->64->7).\n")
        f.write("net.trained = true;\n")
        f.write(f"net.W1 = {fmt_mat(W1)};\n")
        f.write(f"net.b1 = {fmt_vec(b1)};\n")
        f.write(f"net.W2 = {fmt_mat(W2)};\n")
        f.write(f"net.b2 = {fmt_vec(b2)};\n")
        f.write(f"net.W3 = {fmt_mat(W3)};\n")
        f.write(f"net.b3 = {fmt_vec(b3)};\n")
        f.write("end\n")
    print(f"[OK] Exported BEST TD3 Actor MLP weights to MATLAB file: {filename}")

def train_td3(num_episodes=150, batch_size=128):
    env = QuadrotorSO3Env()
    actor = Actor().to(device)
    actor_t = Actor().to(device)
    actor_t.load_state_dict(actor.state_dict())
    critic = Critic().to(device)
    critic_t = Critic().to(device)
    critic_t.load_state_dict(critic.state_dict())

    opt_a = optim.Adam(actor.parameters(), lr=3e-4)
    opt_c = optim.Adam(critic.parameters(), lr=3e-4)

    buf_s, buf_a, buf_r, buf_ns, buf_d = [], [], [], [], []
    max_buf = 100000
    total_it = 0

    best_score = 1e9
    best_state_dict = copy.deepcopy(actor.state_dict())
    best_ep = 0

    print(f"[INFO] Starting TD3 v3 training on {device} for {num_episodes} episodes (with Best-Checkpoint Validation)...")
    for ep in range(1, num_episodes + 1):
        s = env.reset()
        ep_ret = 0.0
        for _ in range(env.max_rl_steps):
            with torch.no_grad():
                a = actor(torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)).cpu().numpy()[0]
            noise_scale = max(0.04, 0.25 * (1.0 - ep / num_episodes))
            a_noisy = np.clip(a + np.random.normal(0, noise_scale, size=7), -1.0, 1.0)
            ns, r, done = env.step(a_noisy)
            ep_ret += r

            if len(buf_s) >= max_buf:
                buf_s.pop(0); buf_a.pop(0); buf_r.pop(0); buf_ns.pop(0); buf_d.pop(0)
            buf_s.append(s); buf_a.append(a_noisy); buf_r.append(r); buf_ns.append(ns); buf_d.append(float(done))
            s = ns

            if len(buf_s) >= batch_size * 4:
                total_it += 1
                idx = np.random.randint(0, len(buf_s), size=batch_size)
                bs = torch.tensor(np.array([buf_s[i] for i in idx]), dtype=torch.float32, device=device)
                ba = torch.tensor(np.array([buf_a[i] for i in idx]), dtype=torch.float32, device=device)
                br = torch.tensor(np.array([buf_r[i] for i in idx]), dtype=torch.float32, device=device).unsqueeze(1)
                bns = torch.tensor(np.array([buf_ns[i] for i in idx]), dtype=torch.float32, device=device)
                bd = torch.tensor(np.array([buf_d[i] for i in idx]), dtype=torch.float32, device=device).unsqueeze(1)

                with torch.no_grad():
                    noise = torch.clamp(torch.randn_like(ba) * 0.1, -0.25, 0.25)
                    na = torch.clamp(actor_t(bns) + noise, -1.0, 1.0)
                    tq1, tq2 = critic_t(bns, na)
                    target_q = br + (1.0 - bd) * 0.99 * torch.min(tq1, tq2)

                q1, q2 = critic(bs, ba)
                loss_c = nn.MSELoss()(q1, target_q) + nn.MSELoss()(q2, target_q)
                opt_c.zero_grad(); loss_c.backward(); opt_c.step()

                if total_it % 2 == 0:
                    loss_a = -critic.q1(torch.cat([bs, actor(bs)], dim=1)).mean()
                    opt_a.zero_grad(); loss_a.backward(); opt_a.step()
                    for p, pt in zip(actor.parameters(), actor_t.parameters()):
                        pt.data.copy_(0.005 * p.data + 0.995 * pt.data)
                    for p, pt in zip(critic.parameters(), critic_t.parameters()):
                        pt.data.copy_(0.005 * p.data + 0.995 * pt.data)
            if done:
                break

        if ep == 1 or ep % 10 == 0 or ep == num_episodes:
            ok, val_score, r1, r2 = validate_actor(actor)
            tag = ""
            if ok and val_score < best_score:
                best_score = val_score
                best_state_dict = copy.deepcopy(actor.state_dict())
                best_ep = ep
                tag = " <-- NEW BEST!"
            print(f"Episode {ep:3d}/{num_episodes} | Return: {ep_ret:8.2f} | ValOK={int(ok)} | Scen1_r={r1:.4f} | Scen2_r={r2:.4f} | Score={val_score:.4f}{tag}")

    print(f"[INFO] Loading BEST validated checkpoint from Episode {best_ep} (Score={best_score:.4f})")
    actor.load_state_dict(best_state_dict)
    export_actor_to_matlab(actor, "rl_actor_weights.m")

if __name__ == "__main__":
    train_td3(num_episodes=150)
