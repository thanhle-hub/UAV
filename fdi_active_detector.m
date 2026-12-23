function fdi = fdi_active_detector(fdi, obs, Omega_m, t, cfg)
% FDI_ACTIVE_DETECTOR Phat hien va dinh vi tu dong canh quat hong (Rotor 1..4)
% dua tren thang du mo-men tuc thoi cua Bi-Limit FxDO voi nguong thich nghi:
%   tau_res = d_w_hat - J * (kw1 * e_zw + kw2 * sig(e_zw, 1/2, 3/2))
%   gamma_FDI(Omega_m) = fdi_thresh0 + fdi_thresh_w * ||Omega_m||
% Quy tac dinh vi vat ly (+ configuration):
%   Rotor 1 hong (T1=0) => tau_res(2) > +gamma_FDI
%   Rotor 2 hong (T2=0) => tau_res(1) < -gamma_FDI
%   Rotor 3 hong (T3=0) => tau_res(2) < -gamma_FDI
%   Rotor 4 hong (T4=0) => tau_res(1) > +gamma_FDI

if fdi.detected_id > 0 || t < 0.2
    return;
end

e_zw = obs.z_w - Omega_m;
sig_w = sign(e_zw) .* (abs(e_zw).^0.5 + abs(e_zw).^1.5);
tau_res = obs.d_w_hat - cfg.J * (cfg.kw1 * e_zw + cfg.kw2 * sig_w);

% Nguong thich nghi theo toc do goc (triet tieu bao dong gia khi lat up manh)
gamma_fdi = cfg.fdi_thresh0 + cfg.fdi_thresh_w * norm(Omega_m);

conds = [ tau_res(2) >  gamma_fdi;   % Rotor 1
          tau_res(1) < -gamma_fdi;   % Rotor 2
          tau_res(2) < -gamma_fdi;   % Rotor 3
          tau_res(1) >  gamma_fdi ]; % Rotor 4

for idx = 1:4
    if conds(idx)
        fdi.counters(idx) = fdi.counters(idx) + 1;
    else
        fdi.counters(idx) = 0;
    end
    if fdi.counters(idx) >= cfg.fdi_persist
        fdi.detected_id = idx;
        fdi.t_detect = t;
        break;
    end
end
end
