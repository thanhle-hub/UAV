function rl_out = rl_actor_infer(s_obs, rl_net)
% RL_ACTOR_INFER (v3 - Crash-Free Lyapunov Safe Box + Vanishing Residual Gate)
% Suy luan mang Actor TD3 va chieu hanh dong vao mien Lyapunov an toan toan cuc.
% Khop 100% voi project_action() trong train_srrl_td3.py.

if rl_net.trained
    h1 = tanh(rl_net.W1 * s_obs + rl_net.b1);
    h2 = tanh(rl_net.W2 * h1    + rl_net.b2);
    act = tanh(rl_net.W3 * h2   + rl_net.b3);
else
    align = s_obs(5);
    sat_ratio = s_obs(9);
    act = zeros(7, 1);
    act(1) = max(min(0.4 * (1.0 - align) - 0.3 * max(0, sat_ratio - 0.85), 1.0), -1.0);
    act(2) = max(min(-0.4 * max(0, sat_ratio - 0.85), 1.0), -1.0);
    act(3) = max(min(0.3 * (s_obs(6) + s_obs(7)) - 0.2, 1.0), -1.0);
    act(4) = max(min(align, 1.0), -1.0);
end

% Cong triet tieu phan du nhat quan Lyapunov: rho(s_t) in [0, 1]
h1_norm = abs(s_obs(1));   % |h1| / 4.0
h2_norm = abs(s_obs(2));   % |h2|
align   = s_obs(5);        % b3^T * b3d
st_norm = s_obs(6);        % |S_t| / 2.0
sw_norm = s_obs(7);        % ||S_w|| / 5.0
rho = tanh(2.5 * max(0.0, 1.0 - align) + 0.8 * (st_norm + sw_norm) + 0.5 * (h1_norm + h2_norm));

% Chieu chat vao mien an toan Lyapunov (100% khong crash tren moi dinh [-1, 1])
rl_out.c_R      = 13.50 + 2.50 * act(1);             % [11.00, 16.00]
rl_out.gK1      = 1.30  + 0.25 * act(2);             % [ 1.05,  1.55]
rl_out.gK2      = 1.40  + 0.35 * act(3);             % [ 1.05,  1.75]
rl_out.eta_flip = 0.75  + 0.25 * act(4);             % [ 0.50,  1.00]
rl_out.du_res   = rho * [3.0 * act(5); 0.5 * act(6); 0.03 * act(7)];
end
