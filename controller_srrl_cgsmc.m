function [u_t, tau_cmd, state_ctrl] = controller_srrl_cgsmc(p_m, v_m, R, Omega_m, obs, state_ctrl, ...
                                                            fault_ctrl, use_fxdo, use_rl, rl_net, k_step, cfg, dt)
% CONTROLLER_SRRL_CGSMC (v4.1 - Q1 Patched)
% Nang cap:
%   1) Feasible 3-Rotor Acceleration Envelope (chong khoa bao hoa cap dong co doi dien)
%   2) C4-Symmetry Residual Mapping cho du_res tren ca 4 canh quat (Rotor 1..4)
%   3) Tuong thich 100% voi trong so TD3 da train tu v3 (khong can train lai)

e3 = [0; 0; 1];
[h, dh, Jh, vhv] = path_geometry(p_m, v_m, cfg);

% Buoc 1: Dynamic Thrust-Aware Speed Scaling + Gia toc mong muon bat bien duong dan
T_active_ss = state_ctrl.T_prev;
if fault_ctrl > 0
    T_active_ss(fault_ctrl) = [];
end
sat_ratio_now = max(T_active_ss) / cfg.T_max;

if isfield(cfg, 'use_speed_scaling') && cfg.use_speed_scaling && fault_ctrl > 0
    path_err_norm = hypot(h(1) / 4.0, h(2));
    scale_h   = 1.0 / (1.0 + cfg.ss_h_gain * path_err_norm);
    sat_exc   = max(0.0, sat_ratio_now - cfg.ss_sat_start) / max(1.0 - cfg.ss_sat_start, 1e-3);
    scale_sat = max(cfg.vd_scale_min, 1.0 - 0.65 * sat_exc);
    vd_eff    = cfg.vd * max(cfg.vd_scale_min, min(scale_h, scale_sat));
else
    vd_eff = cfg.vd;
end

nu1 = -cfg.kp1 * h(1) - cfg.kd1 * dh(1);
nu2 = -cfg.kp2 * h(2) - cfg.kd2 * dh(2);
nu3 = -cfg.kd3 * (dh(3) - vd_eff);

a_d = Jh \ ([nu1; nu2; nu3] - vhv);

% Kep bao gia toc kha thi cho che do 3 canh quat (tranh khoa bao hoa T_pair = [25, 25] N)
if fault_ctrl > 0
    a_xy_max = 6.0;
    a_z_max  = 4.0;
    ah = hypot(a_d(1), a_d(2));
    if ah > a_xy_max
        a_d(1:2) = a_d(1:2) * (a_xy_max / ah);
    end
    a_d(3) = max(min(a_d(3), a_z_max), -a_z_max);
else
    anorm = norm(a_d);
    if anorm > cfg.a_d_max
        a_d = a_d * (cfg.a_d_max / anorm);
    end
end

if use_fxdo
    dv_comp = obs.d_v_hat;
    dw_comp = obs.d_w_hat;
    K2_base = cfg.K2_fxdo;
else
    dv_comp = zeros(3, 1);
    dw_comp = zeros(3, 1);
    K2_base = cfg.K2_nofxdo;
end

F_d = cfg.m * (cfg.g * e3 - a_d + dv_comp);
b3d = F_d / max(norm(F_d), 0.5);

if state_ctrl.first_step
    state_ctrl.b3d_prev = b3d;
    state_ctrl.db3d_f   = zeros(3, 1);
    state_ctrl.wd_prev  = zeros(3, 1);
    state_ctrl.dwd_f    = zeros(3, 1);
    state_ctrl.first_step = false;
end

db3d_raw = (b3d - state_ctrl.b3d_prev) / dt;
state_ctrl.db3d_f = state_ctrl.db3d_f + (dt / cfg.tau_f) * (db3d_raw - state_ctrl.db3d_f);
state_ctrl.b3d_prev = b3d;

w_d = R' * cross(b3d, state_ctrl.db3d_f);
dwd_raw = (w_d - state_ctrl.wd_prev) / dt;
state_ctrl.dwd_f = state_ctrl.dwd_f + (dt / cfg.tau_f) * (dwd_raw - state_ctrl.dwd_f);
state_ctrl.wd_prev = w_d;

b3 = R(:, 3);
align = b3' * b3d;

% Buoc 2: Lop dieu phoi Safe Residual RL o tan so 50 Hz (moi 20 buoc)
if use_rl
    if mod(k_step - 1, cfg.rl_substeps) == 0
        T_active = state_ctrl.T_prev;
        if fault_ctrl > 0
            T_active(fault_ctrl) = [];
        else
            T_active = T_active(1:3);
        end
        s_obs = [ max(min(h(1)/4.0, 3.0), -3.0);
                  max(min(h(2), 3.0), -3.0);
                  max(min(dh(1)/4.0, 3.0), -3.0);
                  max(min(dh(2), 3.0), -3.0);
                  align;
                  min(abs(state_ctrl.S_prev(1))/2.0, 3.0);
                  min(norm(state_ctrl.S_prev(2:3))/5.0, 3.0);
                  min(abs(Omega_m(3))/15.0, 2.0);
                  max(T_active) / cfg.T_max;
                  min(T_active) / cfg.T_max ];
        state_ctrl.rl_out = rl_actor_infer(s_obs, rl_net);
    end
    c_R      = state_ctrl.rl_out.c_R;
    K1       = state_ctrl.rl_out.gK1 * cfg.K1;
    K2       = state_ctrl.rl_out.gK2 * K2_base;
    eta_flip = state_ctrl.rl_out.eta_flip;
    du_res   = state_ctrl.rl_out.du_res;
else
    c_R      = cfg.c_R;
    K1       = cfg.K1;
    K2       = K2_base;
    eta_flip = 1.0;
    du_res   = zeros(3, 1);
end

% Buoc 3: Sai so tu the rut gon tren S^2 va Mat truot khop noi 3 chieu S
db3   = R * cross(Omega_m, e3);
b3d_b = R' * b3d;
e_R   = cross(e3, b3d_b);
db3d_b = -cross(Omega_m, b3d_b) + R' * state_ctrl.db3d_f;
de_R  = cross(e3, db3d_b);

e_v = v_m - state_ctrl.v_aux;
S = [ b3' * e_v;
      (Omega_m(1) - w_d(1)) - c_R * e_R(1);
      (Omega_m(2) - w_d(2)) - c_R * e_R(2) ];
state_ctrl.S_prev = S;

f_w = cfg.J_inv * (-cross(Omega_m, cfg.J * Omega_m) - cfg.J * (cfg.k_Omega .* Omega_m));
F_x = [ db3' * e_v + b3' * (cfg.g * e3 - a_d - cfg.alpha_v * e_v);
        f_w(1) - state_ctrl.dwd_f(1) - c_R * de_R(1);
        f_w(2) - state_ctrl.dwd_f(2) - c_R * de_R(2) ];

D_hat = [ b3' * dv_comp;
          dw_comp(1) / cfg.J(1,1);
          dw_comp(2) / cfg.J(2,2) ];

v_smc = -K1 .* S - K2 .* tanh(S ./ cfg.eps_s);

% Buoc 4: Giai dong thoi 3x3 qua B_inv_all{fault_ctrl} + phan du AI anh xa doi xung C4
if fault_ctrl > 0
    switch fault_ctrl
        case 4
            du_res_map = du_res;
        case 2
            du_res_map = [du_res(1); -du_res(2);  du_res(3)];
        case 1
            du_res_map = [du_res(1);  du_res(2); -du_res(3)];
        case 3
            du_res_map = [du_res(1); -du_res(2); -du_res(3)];
    end

    B_inv_f = cfg.B_inv_all{fault_ctrl};
    u_3 = B_inv_f * (-F_x - D_hat + v_smc) + du_res_map;
    if use_rl && align < 0.25
        ut_cap = 12.0 + 53.0 * eta_flip;
    else
        ut_cap = cfg.ut_max;
    end
    u_t  = max(min(u_3(1), ut_cap), cfg.ut_min);
    tau3_lim = cfg.cd * u_t;
    tau3 = max(min(u_3(3), tau3_lim), -tau3_lim);

    switch fault_ctrl
        case 4
            tau2 = max(min(u_3(2), cfg.tau2_max), -cfg.tau2_max);
            tau1 = cfg.c1 * u_t - cfg.c2 * tau3;
        case 2
            tau2 = max(min(u_3(2), cfg.tau2_max), -cfg.tau2_max);
            tau1 = -cfg.c1 * u_t + cfg.c2 * tau3;
        case 1
            tau1 = max(min(u_3(2), cfg.tau2_max), -cfg.tau2_max);
            tau2 = cfg.c1 * u_t + cfg.c2 * tau3;
        case 3
            tau1 = max(min(u_3(2), cfg.tau2_max), -cfg.tau2_max);
            tau2 = -cfg.c1 * u_t - cfg.c2 * tau3;
    end
    tau_cmd = [tau1; tau2; tau3];
else
    u_t  = max(min(cfg.m * (F_x(1) + D_hat(1) - v_smc(1)), 80.0), cfg.ut_min);
    tau1 = cfg.J(1,1) * (-F_x(2) - D_hat(2) + v_smc(2));
    tau2 = cfg.J(2,2) * (-F_x(3) - D_hat(3) + v_smc(3));
    tau3 = cfg.J(3,3) * (-f_w(3) - dw_comp(3)/cfg.J(3,3) - 5.0 * Omega_m(3));
    tau_cmd = [tau1; tau2; tau3];
end

% Anti-windup back-calculation cho bien phu v_aux khi luc day bi bao hoa
if isfield(state_ctrl, 'ut_deficit_prev') && isfield(cfg, 'aw_v_gain')
    aw_term = cfg.aw_v_gain * (state_ctrl.ut_deficit_prev / cfg.m) * b3;
else
    aw_term = zeros(3, 1);
end
state_ctrl.v_aux = state_ctrl.v_aux + dt * (a_d + cfg.alpha_v * e_v - aw_term);
state_ctrl.u_t_raw_last = u_t;
end