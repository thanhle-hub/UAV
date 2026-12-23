function cfg = config_params()
% CONFIG_PARAMS Thong so UAV, dong co bac 1 (motor lag), Active FDI, CG-SMC, FxDO va SRRL (v4 - Q1).

% Thong so vat ly danh dinh (khop Al Lawati & Akhtar 2026)
cfg.m = 3.0;                         % Khoi luong danh dinh (kg)
cfg.J = diag([0.03, 0.03, 0.06]);    % Ma tran quan tinh (kg*m^2)
cfg.J_inv = inv(cfg.J);
cfg.g = 9.81;                        % Gia toc trong truong (m/s^2)
cfg.l = 0.2;                         % Chieu dai canh tay don (m)
cfg.cd = 0.01;                       % He so mo-men can / luc day (m)
cfg.k_Omega = [2.0; 2.0; 0.4];       % Giam chan khi dong hoc [roll; pitch; yaw]

% Gioi han luc day vat ly tung canh quat mot chieu + Hang so thoi gian dong co bac 1
cfg.T_min = 0.0;
cfg.T_max = 25.0;
cfg.tau_m_default = 0.015;           % 15 ms first-order brushless motor lag

% Hang so khop noi hong 1 canh: c1 = l/2, c2 = l/(2*cd)
cfg.c1 = cfg.l / 2.0;
cfg.c2 = cfg.l / (2.0 * cfg.cd);

% Ma tran dau vao hang so 3x3 kha nghich toan cuc cho CA 4 canh quat (Rotor 1..4)
B4 = [ -1.0/cfg.m, 0.0, 0.0;  cfg.c1/cfg.J(1,1), 0.0, -cfg.c2/cfg.J(1,1); 0.0, 1.0/cfg.J(2,2), 0.0 ];
B2 = [ -1.0/cfg.m, 0.0, 0.0; -cfg.c1/cfg.J(1,1), 0.0,  cfg.c2/cfg.J(1,1); 0.0, 1.0/cfg.J(2,2), 0.0 ];
B1 = [ -1.0/cfg.m, 0.0, 0.0;  0.0, 1.0/cfg.J(1,1), 0.0;  cfg.c1/cfg.J(2,2), 0.0,  cfg.c2/cfg.J(2,2) ];
B3 = [ -1.0/cfg.m, 0.0, 0.0;  0.0, 1.0/cfg.J(1,1), 0.0; -cfg.c1/cfg.J(2,2), 0.0, -cfg.c2/cfg.J(2,2) ];

cfg.B_inv_all = {inv(B1), inv(B2), inv(B3), inv(B4)};
cfg.B_mat = B4;
cfg.B_inv = cfg.B_inv_all{4};

% Duong dan 3D bat bien (Circle & Zero-Shot 3D Elliptical Saddle)
cfg.path_type = 'circle';            % 'circle' hoac 'saddle_ellipse'
cfg.r0 = 2.0;                        % Ban kinh duong tron (m)
cfg.z0 = -2.0;                       % Do cao danh dinh NED (m)
cfg.Az = 0.25;                       % Do nghieng 3D cho duong tron
cfg.vd = 0.8;                        % Toc do goc doc duong dan (rad/s)

% Thong so duong dan 3D Elliptical Saddle (Zero-Shot, chua tung thay khi train TD3)
cfg.ell_a = 2.8;                     % Ban truc lon (m)
cfg.ell_b = 1.8;                     % Ban truc nho (m)
cfg.ell_As = 0.45;                   % Bien do yen ngua 3D (m)

% He so lop hinh hoc duong dan
cfg.kp1 = 4.0;  cfg.kd1 = 4.0;
cfg.kp2 = 6.0;  cfg.kd2 = 5.0;
cfg.kd3 = 3.0;
cfg.a_d_max = 15.0;

% He so CG-SMC danh dinh tren SO(3)
cfg.c_R = 10.0;
cfg.alpha_v = 3.0;
cfg.tau_f = 0.03;
cfg.K1 = [10.0; 18.0; 18.0];
cfg.K2_fxdo = [1.5; 2.5; 2.5];
cfg.K2_nofxdo = [3.5; 5.0; 5.0];
cfg.eps_s = [0.05; 0.10; 0.10];

% He so Bo quan sat nhieu thoi gian co dinh FxDO (Bi-Limit Actuator-Aware)
cfg.kv1 = 12.0;  cfg.kv2 = 3.0;  cfg.kv3 = 45.0;  cfg.kv4 = 5.0;  cfg.kv5 = 10.0;
cfg.kw1 = 16.0;  cfg.kw2 = 4.0;  cfg.kw3 = 1.5;   cfg.kw4 = 0.15; cfg.kw5 = 0.5;
cfg.dv_max = 15.0;
cfg.dw_max = 2.0;
cfg.obs_eps_v = 0.05;
cfg.obs_eps_w = 0.05;

% Tham so Active FDI thich nghi theo toc do goc su dung thang du mo-men tu FxDO
% gamma_FDI(Omega_m) = fdi_thresh0 + fdi_thresh_w * ||Omega_m||
cfg.fdi_thresh0  = 0.55;             % Nguong co so (N*m) (gio <= 0.06, hong canh ~ 1.47)
cfg.fdi_thresh_w = 0.08;             % He so thich nghi theo ||Omega_m|| (N*m*s/rad)
cfg.fdi_thresh   = 0.45;             % Gia tri tham chieu tinh (giu tuong thich nguoc)
cfg.fdi_persist  = 8;                % 8 ms lien tiep de chong bao dong gia tu nhieu IMU

% Dynamic Thrust-Aware Speed Scaling (khai thac uu the Path-Invariance)
cfg.use_speed_scaling = true;
cfg.vd_scale_min = 0.25;             % Ti le toc do toi thieu khi qua do/gan bao hoa
cfg.ss_h_gain    = 0.60;             % Do nhay giam toc theo sai so duong dan
cfg.ss_sat_start = 0.80;             % Nguong bat dau giam toc khi max(T)/T_max > 0.80

% Anti-windup cho bien phu v_aux khi luc day bao hoa
cfg.aw_v_gain = 0.50;

% Bien lenh truoc bo phan bo dong co
cfg.ut_min = 0.5;   cfg.ut_max = 65.0;
cfg.tau2_max = 6.0;

% Chu ky dieu khien da toc do: CG-SMC 1000 Hz, RL Supervisory 50 Hz
cfg.dt = 0.001;
cfg.rl_substeps = 20;

% Nhieu cam bien thuc te (Gaussian, bao gom nhieu uoc luong tu the R tren SO(3))
cfg.sigma_p = 0.005;                 % 5 mm
cfg.sigma_v = 0.010;                 % 1 cm/s
cfg.sigma_w = 0.010;                 % 0.01 rad/s
cfg.sigma_R = 0.005;                 % ~0.29 deg moi truc (tu EKF khi tu xoay 12 rad/s)
end
