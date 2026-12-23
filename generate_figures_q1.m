% =========================================================================
% GENERATE_FIGURES_Q1.M
% Chay mo phong RK4 + nhieu R tren MATLAB va luu du lieu sang figures_data.mat
% (de xuat 5 hinh anh 300 DPI bang matplotlib, tranh loi legend/flipud).
% =========================================================================
clear; clc;

out_dir = 'd:/research/figures';
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

cfg = config_params();
rl_net = rl_actor_weights();

%% 1) SCENARIO 2: Wind + 15% Mass + 15ms Lag + Adaptive Active FDI (R4 @ t=5s)
fprintf('Simulating Scenario 2...\n');
sc2 = make_scen('circle', 50.0, 4, 5.0, 0.04, true, 0.0, 0.25, 1.0, 1.15, [0;0;0], true, 0.015, 0, 20.0, 1.0, 0.8);
rng(3); d_nofx = sim_log('CG_SMC_NO_FXDO',  sc2, cfg, rl_net);
rng(3); d_fxdo = sim_log('CG_SMC_FXDO',     sc2, cfg, rl_net);
rng(3); d_srrl = sim_log('SRRL_CGSMC_FXDO', sc2, cfg, rl_net);

%% 2) SCENARIO 1: Extreme Upset Recovery (phi0 = 120 deg)
fprintf('Simulating Scenario 1...\n');
sc1 = make_scen('circle', 50.0, 4, 0.0, 0.0, false, 120.0, 0.25, 0.0, 1.0, [0.3;0;-0.2], true, 0.015, 0, 20.0, 1.0, 0.8);
rng(2); u_nofx = sim_log('CG_SMC_NO_FXDO',  sc1, cfg, rl_net);
rng(2); u_fxdo = sim_log('CG_SMC_FXDO',     sc1, cfg, rl_net);
rng(2); u_srrl = sim_log('SRRL_CGSMC_FXDO', sc1, cfg, rl_net);

%% 3) SCENARIO 5: ZERO-SHOT 3D Elliptical Saddle (Unseen path)
fprintf('Simulating Scenario 5...\n');
sc5 = make_scen('saddle_ellipse', 50.0, 4, 5.0, 0.04, true, 0.0, 0.0, 1.0, 1.15, [0;0;0], true, 0.015, 0, 20.0, 1.0, 0.65);
rng(5); z_nofx = sim_log('CG_SMC_NO_FXDO',  sc5, cfg, rl_net);
rng(5); z_fxdo = sim_log('CG_SMC_FXDO',     sc5, cfg, rl_net);
rng(5); z_srrl = sim_log('SRRL_CGSMC_FXDO', sc5, cfg, rl_net);

r0 = cfg.r0; z0 = cfg.z0; Az = 0.25;
ell_a = cfg.ell_a; ell_b = cfg.ell_b; ell_As = cfg.ell_As;

save(fullfile(out_dir, 'figures_data.mat'), ...
    'd_nofx', 'd_fxdo', 'd_srrl', ...
    'u_nofx', 'u_fxdo', 'u_srrl', ...
    'z_nofx', 'z_fxdo', 'z_srrl', ...
    'r0', 'z0', 'Az', 'ell_a', 'ell_b', 'ell_As', '-v7');
fprintf('SAVED DATA TO %s/figures_data.mat\n', out_dir);

%% --- Helper functions ---
function s = make_scen(path_type, T_sim, fault_rotor, t_fail, fdi_delay, active_fdi, ...
                       phi0_deg, Az, wind_amp, mass_scale, pos_offset, noise_on, ...
                       tau_m, loe_rotor, t_loe, loe_eff, vd)
s = struct('path_type', path_type, 'T_sim', T_sim, 'fault_rotor', fault_rotor, ...
           't_fail', t_fail, 'fdi_delay', fdi_delay, 'active_fdi', active_fdi, ...
           'phi0_deg', phi0_deg, 'Az', Az, 'wind_amp', wind_amp, ...
           'mass_scale', mass_scale, 'pos_offset', pos_offset, 'noise_on', noise_on, ...
           'tau_m', tau_m, 'loe_rotor', loe_rotor, 't_loe', t_loe, ...
           'loe_eff', loe_eff, 'vd', vd);
end

function out = sim_log(method, scen, cfg, rl_net)
dt = cfg.dt; N = round(scen.T_sim / dt);
stride = 10; % luu moi 10 ms cho do thi gon & sac net
M = ceil(N / stride);

cfg.path_type = scen.path_type; cfg.Az = scen.Az; cfg.vd = scen.vd;
m_true = cfg.m * scen.mass_scale;
J_true = cfg.J * scen.mass_scale;
J_inv_true = inv(J_true);
e3 = [0;0;1];

if strcmp(cfg.path_type, 'saddle_ellipse')
    p = [cfg.ell_a; 0.0; cfg.z0 + cfg.ell_As] + scen.pos_offset;
    v = [0.0; cfg.ell_b * cfg.vd; 0.0];
else
    p = [cfg.r0; 0.0; cfg.z0 + cfg.Az * cfg.r0] + scen.pos_offset;
    v = [0.0; cfg.r0 * cfg.vd; 0.0];
end
R = euler_to_R(deg2rad(scen.phi0_deg), 0.0, 0.0);
Omega = zeros(3, 1);

T_init = (cfg.m * cfg.g / 4.0) * ones(4, 1);
if scen.t_fail == 0 && scen.fault_rotor > 0
    T_init = (cfg.m * cfg.g / 3.0) * ones(4, 1);
    T_init(scen.fault_rotor) = 0.0;
end
T_motor = T_init; T_hat = T_init;

obs.z_v = v; obs.d_v_hat = zeros(3,1);
obs.z_w = Omega; obs.d_w_hat = zeros(3,1);
fdi.detected_id = 0; fdi.t_detect = -1.0; fdi.counters = zeros(4,1);
if scen.t_fail == 0 && scen.fault_rotor > 0
    fdi.detected_id = scen.fault_rotor; fdi.t_detect = 0.0;
end

sc.v_aux = v; sc.first_step = true; sc.b3d_prev = R(:,3);
sc.db3d_f = zeros(3,1); sc.wd_prev = zeros(3,1); sc.dwd_f = zeros(3,1);
sc.S_prev = zeros(3,1); sc.T_prev = T_init; sc.ut_deficit_prev = 0.0;
sc.u_t_raw_last = cfg.m * cfg.g;
sc.rl_out = struct('c_R', cfg.c_R, 'gK1', 1.0, 'gK2', 1.0, 'eta_flip', 1.0, 'du_res', zeros(3,1));

use_fxdo = strcmp(method, 'CG_SMC_FXDO') || strcmp(method, 'SRRL_CGSMC_FXDO');
use_rl   = strcmp(method, 'SRRL_CGSMC_FXDO');

out.t = zeros(M,1); out.p = zeros(M,3); out.r_err = zeros(M,1);
out.h2 = zeros(M,1); out.T = zeros(M,4); out.align = zeros(M,1);
out.tau_res1 = zeros(M,1); out.gamma = zeros(M,1);
idx_s = 0;

for k = 1:N
    t = (k-1)*dt;
    eff = ones(4,1);
    if scen.fault_rotor > 0 && t >= scen.t_fail, eff(scen.fault_rotor) = 0.0; end
    if scen.loe_rotor > 0 && t >= scen.t_loe, eff(scen.loe_rotor) = scen.loe_eff; end

    wa = scen.wind_amp;
    if wa > 0
        d_v_ext = wa * [1.2*sin(0.8*t) + 0.5; 1.0*cos(0.6*t) - 0.4; 0.8*sin(1.1*t)];
        d_w_ext = wa * [0.05*sin(1.2*t); 0.05*cos(0.9*t); 0.01*sin(0.5*t)];
    else
        d_v_ext = zeros(3,1); d_w_ext = zeros(3,1);
    end

    if scen.noise_on
        p_m = p + cfg.sigma_p * randn(3,1);
        v_m = v + cfg.sigma_v * randn(3,1);
        Omega_m = Omega + cfg.sigma_w * randn(3,1);
        R_m = exp_so3(R, cfg.sigma_R * randn(3,1), 1.0);
    else
        p_m = p; v_m = v; Omega_m = Omega; R_m = R;
    end

    if scen.active_fdi && use_fxdo
        fdi = fdi_active_detector(fdi, obs, Omega_m, t, cfg);
        fault_ctrl = fdi.detected_id;
    else
        if scen.t_fail == 0, fault_ctrl = scen.fault_rotor;
        elseif t >= scen.t_fail + scen.fdi_delay, fault_ctrl = scen.fault_rotor;
        else, fault_ctrl = 0; end
    end

    [h_true, ~, ~, ~, ~, ~, ~, r_err_m] = path_geometry(p, v, cfg);
    [u_t, tau_cmd, sc] = controller_srrl_cgsmc(p_m, v_m, R_m, Omega_m, obs, sc, fault_ctrl, use_fxdo, use_rl, rl_net, k, cfg, dt);
    [T_cmd, u_t_feas_cmd, ~] = motor_allocation(u_t, tau_cmd, fault_ctrl, cfg);
    sc.ut_deficit_prev = u_t_feas_cmd - u_t;

    if scen.tau_m > 1e-5
        T_motor = T_motor + (dt/scen.tau_m)*(T_cmd - T_motor);
        T_hat   = T_hat   + (dt/scen.tau_m)*(T_cmd - T_hat);
    else
        T_motor = T_cmd; T_hat = T_cmd;
    end
    T_act = max(min(T_motor .* eff, cfg.T_max), cfg.T_min);
    sc.T_prev = T_act;

    u_t_act = sum(T_act);
    tau_act = [cfg.l*(T_act(2)-T_act(4)); cfg.l*(T_act(3)-T_act(1)); cfg.cd*(T_act(1)-T_act(2)+T_act(3)-T_act(4))];

    if use_fxdo
        T_hc = T_hat; if fault_ctrl > 0, T_hc(fault_ctrl) = 0.0; end
        u_tf = sum(T_hc);
        tau_f = [cfg.l*(T_hc(2)-T_hc(4)); cfg.l*(T_hc(3)-T_hc(1)); cfg.cd*(T_hc(1)-T_hc(2)+T_hc(3)-T_hc(4))];
        obs = fxdo_observer(obs, v_m, Omega_m, R_m, u_tf, tau_f, cfg, dt);
    end

    if mod(k-1, stride) == 0 || (t >= 4.7 && t <= 5.3 && mod(k-1, 2) == 0)
        if mod(k-1, stride) == 0
            idx_s = idx_s + 1;
            out.t(idx_s) = t;
            out.p(idx_s,:) = p';
            out.r_err(idx_s) = r_err_m;
            out.h2(idx_s) = h_true(2);
            out.T(idx_s,:) = T_act';
            % Approximate thrust alignment
            [h_m, dh_m, Jh_m, vhv_m] = path_geometry(p, v, cfg);
            ad_m = Jh_m \ ([-cfg.kp1*h_m(1)-cfg.kd1*dh_m(1); -cfg.kp2*h_m(2)-cfg.kd2*dh_m(2); -cfg.kd3*(dh_m(3)-cfg.vd)] - vhv_m);
            Fd = cfg.m * (cfg.g*e3 - ad_m);
            b3d = Fd / max(norm(Fd), 0.5);
            out.align(idx_s) = R(:,3)' * b3d;
            e_zw = obs.z_w - Omega_m;
            sig_w = sign(e_zw) .* (abs(e_zw).^0.5 + abs(e_zw).^1.5);
            tr = obs.d_w_hat - cfg.J * (cfg.kw1 * e_zw + cfg.kw2 * sig_w);
            out.tau_res1(idx_s) = tr(1);
            out.gamma(idx_s) = cfg.fdi_thresh0 + cfg.fdi_thresh_w * norm(Omega_m);
        end
    end

    % RK4 step on SO(3)
    k1_p = v; k1_v = cfg.g*e3 - (u_t_act/m_true)*R(:,3) + d_v_ext;
    k1_w = J_inv_true*(-cross(Omega, J_true*Omega) + tau_act - J_true*(cfg.k_Omega.*Omega) + d_w_ext);
    R2 = exp_so3(R, Omega, 0.5*dt); w2 = Omega + 0.5*dt*k1_w;
    k2_p = v + 0.5*dt*k1_v; k2_v = cfg.g*e3 - (u_t_act/m_true)*R2(:,3) + d_v_ext;
    k2_w = J_inv_true*(-cross(w2, J_true*w2) + tau_act - J_true*(cfg.k_Omega.*w2) + d_w_ext);
    R3 = exp_so3(R, w2, 0.5*dt); w3 = Omega + 0.5*dt*k2_w;
    k3_p = v + 0.5*dt*k2_v; k3_v = cfg.g*e3 - (u_t_act/m_true)*R3(:,3) + d_v_ext;
    k3_w = J_inv_true*(-cross(w3, J_true*w3) + tau_act - J_true*(cfg.k_Omega.*w3) + d_w_ext);
    R4 = exp_so3(R, w3, dt); w4 = Omega + dt*k3_w;
    k4_p = v + dt*k3_v; k4_v = cfg.g*e3 - (u_t_act/m_true)*R4(:,3) + d_v_ext;
    k4_w = J_inv_true*(-cross(w4, J_true*w4) + tau_act - J_true*(cfg.k_Omega.*w4) + d_w_ext);

    p = p + (dt/6)*(k1_p + 2*k2_p + 2*k3_p + k4_p);
    v = v + (dt/6)*(k1_v + 2*k2_v + 2*k3_v + k4_v);
    Omega = Omega + (dt/6)*(k1_w + 2*k2_w + 2*k3_w + k4_w);
    R = exp_so3(R, (Omega + 2*w2 + 2*w3 + w4)/6, dt);
end
out.t = out.t(1:idx_s); out.p = out.p(1:idx_s,:); out.r_err = out.r_err(1:idx_s);
out.h2 = out.h2(1:idx_s); out.T = out.T(1:idx_s,:); out.align = out.align(1:idx_s);
out.tau_res1 = out.tau_res1(1:idx_s); out.gamma = out.gamma(1:idx_s);
out.t_det = fdi.t_detect;
end
