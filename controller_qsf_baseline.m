function [u_t, tau_cmd, fail_flag, fail_reason] = controller_qsf_baseline(p_m, v_m, R, Omega_m, cfg)
% CONTROLLER_QSF_BASELINE
% Phien ban nang cap su dung DAO HAM LIE GIAI TICH CHINH XAC (Analytical Lie Derivatives)
% cho ca duong dan 'circle' va 'saddle_ellipse' (loai bo sai phan huu han eps1/eps2).
% Bao gom xu ly an toan diem ky di <grad h2, R3> -> 0 va gioi han vat ly dong co.

fail_flag = false;
fail_reason = 'None';
e3 = [0; 0; 1];

[h, dh, ~, vhv, gh1, gh2, gh3] = path_geometry(p_m, v_m, cfg);
[H1, H2, H3, dH3_v, ddH3_vv] = path_hessians_exact(p_m, v_m, cfg);

R1 = R(:, 1); R2 = R(:, 2); R3 = R(:, 3);

denom = gh2' * R3;
if abs(denom) < 0.08 || abs(R(3, 3)) < 0.08
    u_t = 0.0; tau_cmd = zeros(3, 1);
    fail_flag = true; fail_reason = 'Singularity (Gimbal Lock / <grad h2, R3> -> 0)';
    return;
end

% Buoc 1: Giai u_t giai tich tu dao ham bac 2 cua h2
beta2 = vhv(2) + gh2' * (cfg.g * e3);
nu2   = -cfg.kp2 * h(2) - cfg.kd2 * dh(2);
u_t_raw = cfg.m * (beta2 - nu2) / denom;
if abs(u_t_raw) > 200.0 || isnan(u_t_raw) || isinf(u_t_raw)
    u_t = 0.0; tau_cmd = zeros(3, 1);
    fail_flag = true; fail_reason = 'Thrust Explosion';
    return;
end
u_t = max(min(u_t_raw, 80.0), cfg.ut_min);

% Gia toc danh dinh va dao ham bac 1 cua R3
a_nom = cfg.g * e3 - (u_t / cfg.m) * R3;
dR3   = Omega_m(2) * R1 - Omega_m(1) * R2;

% Dong luc hoc quay danh dinh (Rotor 4 hong: tau1 = c1*u_t - c2*tau3)
f_w = cfg.J_inv * (-cross(Omega_m, cfg.J * Omega_m) - cfg.J * (cfg.k_Omega .* Omega_m));
dOmega_0 = f_w + [cfg.c1 * u_t / cfg.J(1,1); 0.0; 0.0];

% Thanh phan troi cua ddR3 (chua nhan tau2, tau3)
w_cross_e3 = cross(Omega_m, e3);
ddR3_0 = R * (cross(dOmega_0, e3) + cross(Omega_m, w_cross_e3));

% Dao ham bac 2 cua h1, h2, h3
ddh1 = gh1' * a_nom + vhv(1);
ddh2 = gh2' * a_nom + vhv(2);
ddh3 = gh3' * a_nom + vhv(3);

% Dao ham bac 1 giai tich cua gh1, gh2, gh3 va beta2, nu2, denom, u_t
dgh1 = H1 * v_m;
dgh2 = H2 * v_m;
dgh3 = H3 * v_m;

% d(beta2)/dt = d(v' H2 v)/dt + dgh2' * g*e3 = 2*v'*H2*a_nom + (H2*v)'*g*e3
dbeta2 = 2.0 * (v_m' * H2 * a_nom) + dgh2' * (cfg.g * e3);
dnu2   = -cfg.kp2 * dh(2) - cfg.kd2 * ddh2;
ddenom = dgh2' * R3 + gh2' * dR3;
du_t   = (cfg.m * (dbeta2 - dnu2) - u_t * ddenom) / denom;

% Dao ham bac 1 cua gia toc: da_nom = -(du_t*R3 + u_t*dR3)/m
da_nom = -(du_t * R3 + u_t * dR3) / cfg.m;

% Dao ham bac 3 cua h1, h2, h3 (giai tich chinh xac)
% H1, H2 la hang so; H3 phu thuoc (x, y)
d3h1 = gh1' * da_nom + 3.0 * (v_m' * H1 * a_nom);
d3h2 = gh2' * da_nom + 3.0 * (v_m' * H2 * a_nom);
d3h3 = gh3' * da_nom + 3.0 * (v_m' * H3 * a_nom) + dH3_v' * a_nom;

% Phan troi cua d^2(beta2)/dt^2, d^2(nu2)/dt^2, d^2(denom)/dt^2, d^2(u_t)/dt^2
ddgh2   = H2 * a_nom;
ddbeta2_0 = 2.0 * (a_nom' * H2 * a_nom) + 2.0 * (v_m' * H2 * da_nom) + ddgh2' * (cfg.g * e3);
ddnu2_0   = -cfg.kp2 * ddh2 - cfg.kd2 * d3h2;
dddenom_0 = ddgh2' * R3 + 2.0 * (dgh2' * dR3) + gh2' * ddR3_0;
ddu_t_0   = (cfg.m * (ddbeta2_0 - ddnu2_0) - 2.0 * du_t * ddenom - u_t * dddenom_0) / denom;

% Phan troi cua d^2(a_nom)/dt^2
dda_nom_0 = -(ddu_t_0 * R3 + 2.0 * du_t * dR3 + u_t * ddR3_0) / cfg.m;

% Dao ham bac 4 cua h1 va bac 3 cua h3 (phan troi beta_tilde)
% Ghi chu: d3h3 chi phu thuoc tuyen tinh vao da_nom (bac 1 cua tau), KHONG phu thuoc dda_nom!
% Do do trong QSF chuan (Al Lawati & Akhtar 2026), dao ham bac 4 cua h1 va bac 4 cua h3
% duoc su dung de ca hai co bac tuong doi 4 voi [tau2, tau3].
d4h1_0 = gh1' * dda_nom_0 + 4.0 * (v_m' * H1 * da_nom) + 3.0 * (a_nom' * H1 * a_nom);
d4h3_0 = gh3' * dda_nom_0 + 4.0 * (v_m' * H3 * da_nom) + 3.0 * (a_nom' * H3 * a_nom) ...
       + 2.0 * (dH3_v' * da_nom) + ddH3_vv;

beta_tilde = [d4h1_0; d4h3_0];

P1 = gh1 - ((gh1' * R3) / denom) * gh2;
P3 = gh3 - ((gh3' * R3) / denom) * gh2;
A_tilde = -(u_t / cfg.m) * [ (P1' * R1) / cfg.J(2,2), (P1' * (cfg.c2 * R2)) / cfg.J(1,1);
                             (P3' * R1) / cfg.J(2,2), (P3' * (cfg.c2 * R2)) / cfg.J(1,1) ];

if abs(det(A_tilde)) < 1e-6 || any(isnan(A_tilde(:)))
    tau_cmd = zeros(3, 1);
    fail_flag = true; fail_reason = 'Decoupling Matrix A_tilde Singular';
    return;
end

% Gan cuc tai s = -3 cho h1 (bac 4) va tien trinh dh3 - vd (bac 3)
nu1 = -81.0 * h(1) - 108.0 * dh(1) - 54.0 * ddh1 - 12.0 * d3h1;
nu3 = -27.0 * (dh(3) - cfg.vd) - 27.0 * ddh3 - 9.0 * d3h3;

tau_23 = A_tilde \ ([nu1; nu3] - beta_tilde);
tau2 = max(min(tau_23(1), cfg.tau2_max), -cfg.tau2_max);
tau3_lim = cfg.cd * u_t;
tau3 = max(min(tau_23(2), tau3_lim), -tau3_lim);
tau1 = cfg.c1 * u_t - cfg.c2 * tau3;
tau_cmd = [tau1; tau2; tau3];
end

function [H1, H2, H3, dH3_v, ddH3_vv] = path_hessians_exact(p, v, cfg)
x = p(1); y = p(2);
vx = v(1); vy = v(2);
r2 = max(x*x + y*y, 1e-4);
r4 = r2 * r2;
r6 = r4 * r2;

if strcmp(cfg.path_type, 'saddle_ellipse')
    a = cfg.ell_a; b = cfg.ell_b; As = cfg.ell_As; sf = a * b;
    H1 = diag([2.0*sf/(a^2), 2.0*sf/(b^2), 0.0]);
    H2 = diag([-2.0*As/(a^2), 2.0*As/(a^2), 0.0]);
else
    H1 = diag([2.0, 2.0, 0.0]);
    H2 = zeros(3, 3);
end

H3 = [ 2*x*y/r4,        (y^2 - x^2)/r4, 0.0;
       (y^2 - x^2)/r4, -2*x*y/r4,       0.0;
       0.0,             0.0,            0.0 ];

% Dao ham bac 1 cua ma tran H3 theo thoi gian: dH3 = d(H3)/dx * vx + d(H3)/dy * vy
% Su dung ket qua giai tich cho h3 = atan2(y, x):
%   f(x,y) = 2xy / r^4,  g(x,y) = (y^2 - x^2) / r^4
dr2 = 2.0 * (x * vx + y * vy);
df  = (2.0 * (vx * y + x * vy) * r2 - 4.0 * x * y * dr2) / r6;
dg  = (2.0 * (y * vy - x * vx) * r2 - 2.0 * (y^2 - x^2) * dr2) / r6;

dH3 = [ df,  dg, 0.0;
        dg, -df, 0.0;
        0.0, 0.0, 0.0 ];
dH3_v = dH3 * v;

% So hang bac 2 cua dao ham theo van toc cho d^4(h3) (chi can xap xi bac cao 0 tai diem tron deu)
% Tinh chinh xac d^2(f)/dt^2 va d^2(g)/dt^2 phan chua van toc (bo so hang gia toc da gom rieng)
d2r2 = 2.0 * (vx^2 + vy^2);
d2f  = (4.0 * vx * vy * r4 - 4.0 * (vx*y + x*vy) * r2 * dr2 ...
      - 4.0 * (x*y * d2r2 + (vx*y + x*vy) * dr2) * r2 ...
      + 24.0 * x * y * dr2^2) / (r6 * r2);
d2g  = (2.0 * (vy^2 - vx^2) * r4 - 4.0 * (y*vy - x*vx) * r2 * dr2 ...
      - 2.0 * ((y^2 - x^2) * d2r2 + 2.0*(y*vy - x*vx) * dr2) * r2 ...
      + 12.0 * (y^2 - x^2) * dr2^2) / (r6 * r2);

d2H3_vv = [ d2f,  d2g, 0.0;
            d2g, -d2f, 0.0;
            0.0,  0.0, 0.0 ];
ddH3_vv = v' * d2H3_vv * v;
end
