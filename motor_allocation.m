function [T_cmd, u_t_cmd_feas, tau_cmd_feas] = motor_allocation(u_t, tau_cmd, fault_ctrl, cfg)
% MOTOR_ALLOCATION Bo phan bo luc day mot chieu (0 <= T_i <= 25 N) cho ca 4 truong hop
% hong canh (fault_ctrl = 0: binh thuong; 1..4: hong canh tuong ung).

l  = cfg.l;
cd = cfg.cd;

switch fault_ctrl
    case 0
        T1 = 0.25 * u_t - 0.5 * tau_cmd(2) / l + 0.25 * tau_cmd(3) / cd;
        T2 = 0.25 * u_t + 0.5 * tau_cmd(1) / l - 0.25 * tau_cmd(3) / cd;
        T3 = 0.25 * u_t + 0.5 * tau_cmd(2) / l + 0.25 * tau_cmd(3) / cd;
        T4 = 0.25 * u_t - 0.5 * tau_cmd(1) / l - 0.25 * tau_cmd(3) / cd;
        T  = [T1; T2; T3; T4];
    case 4
        tau2 = tau_cmd(2); tau3 = tau_cmd(3);
        T = [ 0.25*u_t - 0.5*tau2/l + 0.25*tau3/cd;
              0.50*u_t - 0.5*tau3/cd;
              0.25*u_t + 0.5*tau2/l + 0.25*tau3/cd;
              0.0 ];
    case 2
        tau2 = tau_cmd(2); tau3 = tau_cmd(3);
        T = [ 0.25*u_t - 0.5*tau2/l + 0.25*tau3/cd;
              0.0;
              0.25*u_t + 0.5*tau2/l + 0.25*tau3/cd;
              0.50*u_t - 0.5*tau3/cd ];
    case 1
        tau1 = tau_cmd(1); tau3 = tau_cmd(3);
        T = [ 0.0;
              0.25*u_t + 0.5*tau1/l - 0.25*tau3/cd;
              0.50*u_t + 0.5*tau3/cd;
              0.25*u_t - 0.5*tau1/l - 0.25*tau3/cd ];
    case 3
        tau1 = tau_cmd(1); tau3 = tau_cmd(3);
        T = [ 0.50*u_t + 0.5*tau3/cd;
              0.25*u_t + 0.5*tau1/l - 0.25*tau3/cd;
              0.0;
              0.25*u_t - 0.5*tau1/l - 0.25*tau3/cd ];
    otherwise
        error('Invalid fault_ctrl index: %d', fault_ctrl);
end

T_cmd = max(min(T, cfg.T_max), cfg.T_min);
u_t_cmd_feas = sum(T_cmd);
tau_cmd_feas = [ l  * (T_cmd(2) - T_cmd(4));
                 l  * (T_cmd(3) - T_cmd(1));
                 cd * (T_cmd(1) - T_cmd(2) + T_cmd(3) - T_cmd(4)) ];
end
