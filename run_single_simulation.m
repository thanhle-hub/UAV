function res = run_single_simulation(method, scen, cfg, rl_net)
% RUN_SINGLE_SIMULATION (v4 - Q1)
% Ho tro:
%   - Active FDI tu FxDO (tu phat hien & dinh vi Rotor 1..4)
%   - Quan tinh dong co bac 1: tau_m * dT/dt + T = T_cmd
%   - Loi kep (Compound Fault): hong 100% 1 canh + suy giam 20% hieu suat canh thu hai
%   - Duong dan 3D Zero-Shot (3D Elliptical Saddle)

dt = cfg.dt;
N = round(scen.T_sim / dt);

% Override path & speed parameters
cfg.path_type = scen.path_type;
cfg.Az        = scen.Az;
cfg.vd        = scen.vd;

m_true = cfg.m * scen.mass_scale;
J_true = cfg.J * scen.mass_scale;
J_inv_true = inv(J_true);
e3 = [0; 0; 1];

% Initial position & velocity matching path_type
if strcmp(cfg.path_type, 'saddle_ellipse')
    p = [cfg.ell_a; 0.0; cfg.z0 + cfg.ell_As] + scen.pos_offset;
    v = [0.0; cfg.ell_b * cfg.vd; 0.0];
else
    p = [cfg.r0; 0.0; cfg.z0 + cfg.Az * cfg.r0] + scen.pos_offset;
    v = [0.0; cfg.r0 * cfg.vd; 0.0];
end
R = euler_to_R(deg2rad(scen.phi0_deg), 0.0, 0.0);
Omega = zeros(3, 1);

% Actuator state (first-order motor lag) + controller nominal actuator model
T_init = (cfg.m * cfg.g / 4.0) * ones(4, 1);
if scen.t_fail == 0 && scen.fault_rotor > 0
    T_init = (cfg.m * cfg.g / 3.0) * ones(4, 1);
    T_init(scen.fault_rotor) = 0.0;
end
T_motor = T_init;
T_hat   = T_init;

% Observer & Active FDI state
obs.z_v = v;       obs.d_v_hat = zeros(3, 1);
obs.z_w = Omega;   obs.d_w_hat = zeros(3, 1);

fdi.detected_id = 0;
fdi.t_detect    = -1.0;
fdi.counters    = zeros(4, 1);
if scen.t_fail == 0 && scen.fault_rotor > 0
    fdi.detected_id = scen.fault_rotor;
    fdi.t_detect    = 0.0;
end
fdi_false_alarm = false;

state_ctrl.v_aux = v;
state_ctrl.first_step = true;
state_ctrl.b3d_prev = R(:, 3);
state_ctrl.db3d_f   = zeros(3, 1);
state_ctrl.wd_prev  = zeros(3, 1);
state_ctrl.dwd_f    = zeros(3, 1);
state_ctrl.S_prev   = zeros(3, 1);
state_ctrl.T_prev   = T_init;
state_ctrl.ut_deficit_prev = 0.0;
state_ctrl.u_t_raw_last = cfg.m * cfg.g;
state_ctrl.rl_out   = struct('c_R', cfg.c_R, 'gK1', 1.0, 'gK2', 1.0, 'eta_flip', 1.0, 'du_res', zeros(3,1));

h2_log = zeros(N, 1);
r_log  = zeros(N, 1);
w3_log = zeros(N, 1);
T_min_seen = inf;
T_max_seen = -inf;
sat_count  = 0;
T_sq_sum   = 0.0;

fail_flag = false;
fail_reason = 'None';
t_crash = scen.T_sim;
ctrl_time_total = 0.0;
steps_run = 0;

use_fxdo_method = strcmp(method, 'CG_SMC_FXDO') || strcmp(method, 'SRRL_CGSMC_FXDO');

for k = 1:N
    t = (k - 1) * dt;

    % Physical motor effectiveness vector (100% loss + optional compound LOE)
    eff = ones(4, 1);
    if scen.fault_rotor > 0 && t >= scen.t_fail
        eff(scen.fault_rotor) = 0.0;
    end
    if scen.loe_rotor > 0 && t >= scen.t_loe
        eff(scen.loe_rotor) = scen.loe_eff;
    end

    % External 3D wind gusts & torques
    wa = scen.wind_amp;
    if wa > 0
        d_v_ext = wa * [1.2*sin(0.8*t) + 0.5; 1.0*cos(0.6*t) - 0.4; 0.8*sin(1.1*t)];
        d_w_ext = wa * [0.05*sin(1.2*t); 0.05*cos(0.9*t); 0.01*sin(0.5*t)];
    else
        d_v_ext = zeros(3, 1);
        d_w_ext = zeros(3, 1);
    end

    % Realistic Gaussian sensor noise (bao gom nhieu uoc luong tu the R tren SO(3))
    if scen.noise_on
        p_m = p + cfg.sigma_p * randn(3, 1);
        v_m = v + cfg.sigma_v * randn(3, 1);
        Omega_m = Omega + cfg.sigma_w * randn(3, 1);
        if isfield(cfg, 'sigma_R') && cfg.sigma_R > 0
            R_m = exp_so3(R, cfg.sigma_R * randn(3, 1), 1.0);
        else
            R_m = R;
        end
    else
        p_m = p; v_m = v; Omega_m = Omega; R_m = R;
    end

    % Active FDI (using FxDO) vs Fixed-delay FDI (for non-FxDO baselines)
    if scen.active_fdi && use_fxdo_method
        fdi = fdi_active_detector(fdi, obs, Omega_m, t, cfg);
        if fdi.detected_id > 0 && t < scen.t_fail
            fdi_false_alarm = true;
        end
        fault_ctrl = fdi.detected_id;
    else
        if scen.t_fail == 0
            fault_ctrl = scen.fault_rotor;
        elseif t >= scen.t_fail + scen.fdi_delay
            fault_ctrl = scen.fault_rotor;
        else
            fault_ctrl = 0;
        end
    end

    [h_true, ~, ~, ~, ~, ~, ~, r_err_m] = path_geometry(p, v, cfg);

    % Compute control command
    t_start = tic;
    switch method
        case 'QSF'
            [u_t, tau_cmd, fail_flag, fail_reason] = controller_qsf_baseline(p_m, v_m, R_m, Omega_m, cfg);
        case 'CG_SMC_NO_FXDO'
            [u_t, tau_cmd, state_ctrl] = controller_srrl_cgsmc(p_m, v_m, R_m, Omega_m, obs, state_ctrl, fault_ctrl, false, false, rl_net, k, cfg, dt);
        case 'CG_SMC_FXDO'
            [u_t, tau_cmd, state_ctrl] = controller_srrl_cgsmc(p_m, v_m, R_m, Omega_m, obs, state_ctrl, fault_ctrl, true,  false, rl_net, k, cfg, dt);
        case 'SRRL_CGSMC_FXDO'
            [u_t, tau_cmd, state_ctrl] = controller_srrl_cgsmc(p_m, v_m, R_m, Omega_m, obs, state_ctrl, fault_ctrl, true,  true,  rl_net, k, cfg, dt);
        otherwise
            error('Unknown method: %s', method);
    end
    ctrl_time_total = ctrl_time_total + toc(t_start);

    if fail_flag
        t_crash = t; break;
    end

    % Unidirectional motor allocation + anti-windup deficit + First-order motor lag
    [T_cmd, u_t_cmd_feas, ~] = motor_allocation(u_t, tau_cmd, fault_ctrl, cfg);
    state_ctrl.ut_deficit_prev = u_t_cmd_feas - u_t;
    if scen.tau_m > 1e-5
        T_motor = T_motor + (dt / scen.tau_m) * (T_cmd - T_motor);
        T_hat   = T_hat   + (dt / scen.tau_m) * (T_cmd - T_hat);
    else
        T_motor = T_cmd;
        T_hat   = T_cmd;
    end
    T_act = max(min(T_motor .* eff, cfg.T_max), cfg.T_min);
    state_ctrl.T_prev = T_act;
    T_min_seen = min(T_min_seen, min(T_act));
    T_max_seen = max(T_max_seen, max(T_act));

    % Thong ke bao hoa dong co va nang luong luc day
    T_act_chk = T_act;
    if fault_ctrl > 0
        T_act_chk(fault_ctrl) = [];
    end
    if any(T_act_chk <= cfg.T_min + 0.05) || any(T_act_chk >= cfg.T_max - 0.05)
        sat_count = sat_count + 1;
    end
    T_sq_sum = T_sq_sum + sum(T_act.^2);

    u_t_act = sum(T_act);
    tau_act = [ cfg.l  * (T_act(2) - T_act(4));
                cfg.l  * (T_act(3) - T_act(1));
                cfg.cd * (T_act(1) - T_act(2) + T_act(3) - T_act(4)) ];

    % Actuator-aware FxDO update (uses nominal estimated motor state T_hat with isolated rotor zeroed)
    if use_fxdo_method
        T_hat_ctrl = T_hat;
        if fault_ctrl > 0
            T_hat_ctrl(fault_ctrl) = 0.0;
        end
        u_t_feas = sum(T_hat_ctrl);
        tau_feas = [ cfg.l  * (T_hat_ctrl(2) - T_hat_ctrl(4));
                     cfg.l  * (T_hat_ctrl(3) - T_hat_ctrl(1));
                     cfg.cd * (T_hat_ctrl(1) - T_hat_ctrl(2) + T_hat_ctrl(3) - T_hat_ctrl(4)) ];
        obs = fxdo_observer(obs, v_m, Omega_m, R_m, u_t_feas, tau_feas, cfg, dt);
    end

    steps_run = k;
    h2_log(k) = h_true(2);
    r_log(k)  = r_err_m;
    w3_log(k) = Omega(3);

    % True rigid-body dynamics integration: RK4 on SO(3) (with Rodrigues exp map)
    [p, v, R, Omega] = rk4_so3_step(p, v, R, Omega, u_t_act, tau_act, m_true, J_true, J_inv_true, ...
                                    cfg.k_Omega, cfg.g, d_v_ext, d_w_ext, dt);

    if norm(p) > 50.0 || any(isnan(p)) || any(isnan(Omega))
        fail_flag = true; fail_reason = 'Diverged (>50 m or NaN)';
        t_crash = t; break;
    end
end

res.method          = method;
res.success         = ~fail_flag;
res.fail_reason     = fail_reason;
res.t_crash         = t_crash;
res.fdi_detected_id = fdi.detected_id;
res.fdi_false_alarm = fdi_false_alarm;
if fdi.detected_id > 0 && scen.t_fail > 0
    res.fdi_lat_ms = (fdi.t_detect - scen.t_fail) * 1000.0;
else
    res.fdi_lat_ms = NaN;
end

if res.success && steps_run > 0
    r_a  = r_log(1:steps_run);
    h2_a = h2_log(1:steps_run);
    ss_idx = max(1, steps_run - round(10.0 / dt) + 1):steps_run;

    res.rmse_r     = sqrt(mean(r_a.^2));
    res.ss_rmse_r  = sqrt(mean(r_a(ss_idx).^2));
    res.rmse_h2    = sqrt(mean(h2_a.^2));
    res.ss_rmse_h2 = sqrt(mean(h2_a(ss_idx).^2));
    res.T_min      = T_min_seen;
    res.T_max      = T_max_seen;
    res.sat_pct    = 100.0 * sat_count / steps_run;
    res.t_rms      = sqrt(T_sq_sum / steps_run);
    res.w3_end     = abs(w3_log(steps_run));
    res.avg_us     = (ctrl_time_total / steps_run) * 1e6;
else
    res.rmse_r = NaN; res.ss_rmse_r = NaN;
    res.rmse_h2 = NaN; res.ss_rmse_h2 = NaN;
    res.T_min = NaN; res.T_max = NaN;
    res.sat_pct = NaN; res.t_rms = NaN;
    res.w3_end = NaN;
    res.avg_us = (ctrl_time_total / max(steps_run, 1)) * 1e6;
end
end

function [p_n, v_n, R_n, w_n] = rk4_so3_step(p, v, R, w, u_t, tau, m, J, J_inv, k_w, g, d_v, d_w, dt)
e3 = [0; 0; 1];
% Stage 1
k1_p = v;
k1_v = g * e3 - (u_t / m) * R(:, 3) + d_v;
k1_w = J_inv * (-cross(w, J * w) + tau - J * (k_w .* w) + d_w);

% Stage 2 (midpoint)
R2 = exp_so3(R, w, 0.5 * dt);
w2 = w + 0.5 * dt * k1_w;
k2_p = v + 0.5 * dt * k1_v;
k2_v = g * e3 - (u_t / m) * R2(:, 3) + d_v;
k2_w = J_inv * (-cross(w2, J * w2) + tau - J * (k_w .* w2) + d_w);

% Stage 3 (midpoint)
R3 = exp_so3(R, w2, 0.5 * dt);
w3 = w + 0.5 * dt * k2_w;
k3_p = v + 0.5 * dt * k2_v;
k3_v = g * e3 - (u_t / m) * R3(:, 3) + d_v;
k3_w = J_inv * (-cross(w3, J * w3) + tau - J * (k_w .* w3) + d_w);

% Stage 4 (endpoint)
R4 = exp_so3(R, w3, dt);
w4 = w + dt * k3_w;
k4_p = v + dt * k3_v;
k4_v = g * e3 - (u_t / m) * R4(:, 3) + d_v;
k4_w = J_inv * (-cross(w4, J * w4) + tau - J * (k_w .* w4) + d_w);

p_n = p + (dt / 6.0) * (k1_p + 2*k2_p + 2*k3_p + k4_p);
v_n = v + (dt / 6.0) * (k1_v + 2*k2_v + 2*k3_v + k4_v);
w_n = w + (dt / 6.0) * (k1_w + 2*k2_w + 2*k3_w + k4_w);
w_avg = (k1_w_eff(w, w2, w3, w4));
R_n = exp_so3(R, w_avg, dt);
end

function w_avg = k1_w_eff(w1, w2, w3, w4)
w_avg = (w1 + 2*w2 + 2*w3 + w4) / 6.0;
end
