function obs = fxdo_observer(obs, v_m, Omega_m, R, u_t_feas, tau_feas, cfg, dt)
% FXDO_OBSERVER Bo quan sat nhieu thoi gian co dinh luong gioi han (Bi-Limit FxDO)
% co nhan thuc dong hoc dong co bac 1 (Actuator-Aware).
%   dz = f(x) + g(x)*u_feas + d_hat - k1*e_z - k2*sig(e_z, 1/2, 3/2)
%   dd_hat = -k3*e_z - k4*tanh(e_z / eps) - k5*|e_z|^2 * sign(e_z)
% So hang bac 1/2 (sublinear) tang toc hoi tu tai lan can goc (finite-time),
% trong khi so hang bac 3/2 va bac 2 (superlinear) bao chan thoi gian hoi tu
% doc lap voi dieu kien dau (fixed-time property).
e3 = [0; 0; 1];
b3 = R(:, 3);

% Kenh tinh tien
e_zv = obs.z_v - v_m;
sig_v = sign(e_zv) .* (abs(e_zv).^0.5 + abs(e_zv).^1.5);
sup_v = sign(e_zv) .* (min(abs(e_zv), 5.0).^2);
dz_v = cfg.g * e3 - (u_t_feas / cfg.m) * b3 + obs.d_v_hat ...
       - cfg.kv1 * e_zv - cfg.kv2 * sig_v;
dd_v_hat = -cfg.kv3 * e_zv - cfg.kv4 * tanh(e_zv / cfg.obs_eps_v) - cfg.kv5 * sup_v;

% Kenh quay
f_w = cfg.J_inv * (-cross(Omega_m, cfg.J * Omega_m) - cfg.J * (cfg.k_Omega .* Omega_m));
e_zw = obs.z_w - Omega_m;
sig_w = sign(e_zw) .* (abs(e_zw).^0.5 + abs(e_zw).^1.5);
sup_w = sign(e_zw) .* (min(abs(e_zw), 5.0).^2);
dz_w = f_w + cfg.J_inv * (tau_feas + obs.d_w_hat) ...
       - cfg.kw1 * e_zw - cfg.kw2 * sig_w;
dd_w_hat = -cfg.kw3 * e_zw - cfg.kw4 * tanh(e_zw / cfg.obs_eps_w) - cfg.kw5 * sup_w;

obs.z_v = obs.z_v + dt * dz_v;
obs.d_v_hat = max(min(obs.d_v_hat + dt * dd_v_hat, cfg.dv_max), -cfg.dv_max);

obs.z_w = obs.z_w + dt * dz_w;
obs.d_w_hat = max(min(obs.d_w_hat + dt * dd_w_hat, cfg.dw_max), -cfg.dw_max);
end
