% =========================================================================
% MAIN_RUN_ALL_Q1.M (v4 - Q1 JOURNAL BENCHMARK SUITE, 50 SECONDS)
% NANG CAP HUONG 1:
%   1) Active FDI & Reconfiguration tu dong tu FxDO (phat hien & dinh vi ca 4 canh)
%   2) Quan tinh dong co bac 1 thuc te (tau_m = 15 ms) & Loi kep (Compound Fault)
%   3) Zero-Shot Generalization tren duong dan 3D moi chua tung train (3D Elliptical Saddle)
%
% LUU Y: Copy file rl_actor_weights.m da train tu v3 vao thu muc nay (khong can train lai!)
% =========================================================================
clear; clc;
cfg = config_params();
rl_net = rl_actor_weights();

methods = {'QSF', 'CG_SMC_NO_FXDO', 'CG_SMC_FXDO', 'SRRL_CGSMC_FXDO'};
labels  = {'Baseline QSF (2026)', 'CG-SMC (No FxDO)', 'CG-SMC + FxDO', 'Proposed SRRL-CGSMC'};

fprintf('================================================================================================================================\n');
fprintf('  Q1 BENCHMARK SUITE (50s): SRRL-CGSMC + ACTIVE FDI/FxDO ON SO(3) | Motor Lag=15ms | RL Trained=%d                               \n', rl_net.trained);
fprintf('================================================================================================================================\n\n');

if ~rl_net.trained
    fprintf('[WARNING] rl_actor_weights.m chua co trong so train! Hay copy rl_actor_weights.m tu thu muc v3 vao day.\n\n');
end

%% SCENARIO 0: Nominal Sanity Check (Flat Circle, No Lag, No Wind, No Noise)
fprintf('--- SCENARIO 0 (50s): Flat Circle Nominal Sanity Check (tau_m=0ms, No Wind, No Noise) ---\n');
rng(1);
scen0 = make_scen('circle', 50.0, 4, 0.0, 0.0, false, 0.0, 0.0, 0.0, 1.0, [0;0;0], false, 0.0, 0, 20.0, 1.0, 0.8);
print_table_q1(methods, labels, scen0, cfg, rl_net);

%% SCENARIO 1: Extreme Upset Recovery (120 deg) WITH 15 ms Brushless Motor Lag
fprintf('\n--- SCENARIO 1 (50s): Extreme Upset Recovery (phi0 = 120 deg) + 15ms Motor Lag + Sensor Noise ---\n');
rng(2);
scen1 = make_scen('circle', 50.0, 4, 0.0, 0.0, false, 120.0, 0.25, 0.0, 1.0, [0.3;0;-0.2], true, 0.015, 0, 20.0, 1.0, 0.8);
print_table_q1(methods, labels, scen1, cfg, rl_net);

%% SCENARIO 2: Active FxDO-Based FDI + Wind + 15% Mass + 15 ms Motor Lag + Sensor Noise
fprintf('\n--- SCENARIO 2 (50s): Active FxDO FDI + 3D Path + Wind + 15%% Mass + 15ms Motor Lag (R4 Fail @ t=5s) ---\n');
rng(3);
scen2 = make_scen('circle', 50.0, 4, 5.0, 0.04, true, 0.0, 0.25, 1.0, 1.15, [0;0;0], true, 0.015, 0, 20.0, 1.0, 0.8);
print_table_q1(methods, labels, scen2, cfg, rl_net);

%% SCENARIO 3: Multi-Rotor Active FDI Isolation Test (Rotor 1, 2, 3, 4) - Proposed SRRL-CGSMC
fprintf('\n--- SCENARIO 3 (50s): Multi-Rotor Active FDI & Reconfiguration (R1..R4 @ t=5s, Wind+15%%Mass+15ms Lag) ---\n');
fprintf('%-14s | %-7s | %-10s | %-10s | %-11s | %-9s | %-9s | %-9s | %-9s\n', ...
    'Failed Rotor', 'Status', 'Isolated', 'Latency', 'FalseAlarm', 'RMSE_r(m)', 'SS_RMSE_r', 'RMSE_h2', 'SS_RMSE_h2');
fprintf('%s\n', repmat('-', 1, 108));
for r_id = 1:4
    rng(10 + r_id);
    sc_r = make_scen('circle', 50.0, r_id, 5.0, 0.04, true, 0.0, 0.25, 1.0, 1.15, [0;0;0], true, 0.015, 0, 20.0, 1.0, 0.8);
    res = run_single_simulation('SRRL_CGSMC_FXDO', sc_r, cfg, rl_net);
    if res.success
        fprintf('Rotor %-8d | %-7s | Rotor %-4d | %7.1f ms | %-11d | %9.4f | %9.4f | %9.4f | %9.4f\n', ...
            r_id, 'SUCCESS', res.fdi_detected_id, res.fdi_lat_ms, res.fdi_false_alarm, ...
            res.rmse_r, res.ss_rmse_r, res.rmse_h2, res.ss_rmse_h2);
    else
        fprintf('Rotor %-8d | %-7s | Crash @ t=%.3fs (%s)\n', r_id, 'FAILED', res.t_crash, res.fail_reason);
    end
end

%% SCENARIO 4: Compound Fault (100% Loss of R4 @ t=5s + 20% LOE on R1 @ t=20s) + 15ms Motor Lag
fprintf('\n--- SCENARIO 4 (50s): Compound Fault (R4 100%% @5s + R1 20%% LOE @20s) + Active FDI + Wind + 15ms Lag ---\n');
rng(4);
scen4 = make_scen('circle', 50.0, 4, 5.0, 0.04, true, 0.0, 0.25, 1.0, 1.15, [0;0;0], true, 0.015, 1, 20.0, 0.80, 0.8);
print_table_q1(methods, labels, scen4, cfg, rl_net);

%% SCENARIO 5: ZERO-SHOT GENERALIZATION on Unseen 3D Elliptical Saddle Path (No RL Retraining!)
fprintf('\n--- SCENARIO 5 (50s): ZERO-SHOT 3D Elliptical Saddle (Unseen Path, Active FDI, Wind, 15%% Mass, 15ms Lag) ---\n');
rng(5);
scen5 = make_scen('saddle_ellipse', 50.0, 4, 5.0, 0.04, true, 0.0, 0.0, 1.0, 1.15, [0;0;0], true, 0.015, 0, 20.0, 1.0, 0.65);
print_table_q1(methods, labels, scen5, cfg, rl_net);

%% SCENARIO 6: Monte Carlo Robustness (100 Runs x 50s, Active FDI + 15ms Motor Lag + Sensor Noise)
N_mc = 100;
fprintf('\n--- SCENARIO 6: Monte Carlo (%d Runs x 50s, Active FDI + 15ms Motor Lag + Wind + Sensor Noise) ---\n', N_mc);
rng(42);

mc_succ = zeros(1, 4);
mc_r    = cell(1, 4); mc_ssr  = cell(1, 4);
mc_h2   = cell(1, 4); mc_ssh2 = cell(1, 4);
mc_us   = cell(1, 4); mc_lat  = cell(1, 4);
mc_sat  = cell(1, 4); mc_trms = cell(1, 4);
mc_fa   = zeros(1, 4);

for r = 1:N_mc
    scen_mc = make_scen('circle', 50.0, 4, 2.0 + 3.0*rand(), 0.03 + 0.02*rand(), true, ...
                        -50.0 + 160.0*rand(), 0.25, 0.2 + 1.0*rand(), 0.85 + 0.30*rand(), ...
                        -0.25 + 0.50*rand(3,1), true, 0.015, 0, 20.0, 1.0, 0.8);
    for m_idx = 1:4
        res = run_single_simulation(methods{m_idx}, scen_mc, cfg, rl_net);
        if res.fdi_false_alarm
            mc_fa(m_idx) = mc_fa(m_idx) + 1;
        end
        if res.success
            mc_succ(m_idx) = mc_succ(m_idx) + 1;
            mc_r{m_idx}(end+1)    = res.rmse_r;     %#ok<SAGROW>
            mc_ssr{m_idx}(end+1)  = res.ss_rmse_r;  %#ok<SAGROW>
            mc_h2{m_idx}(end+1)   = res.rmse_h2;    %#ok<SAGROW>
            mc_ssh2{m_idx}(end+1) = res.ss_rmse_h2; %#ok<SAGROW>
            mc_us{m_idx}(end+1)   = res.avg_us;     %#ok<SAGROW>
            mc_sat{m_idx}(end+1)  = res.sat_pct;    %#ok<SAGROW>
            mc_trms{m_idx}(end+1) = res.t_rms;      %#ok<SAGROW>
            if ~isnan(res.fdi_lat_ms)
                mc_lat{m_idx}(end+1) = res.fdi_lat_ms; %#ok<SAGROW>
            end
        end
    end
end

fprintf('%-22s | %-10s | %-15s | %-10s | %-10s | %-8s | %-8s | %-8s | %-8s\n', ...
    'Method', 'Success(%)', 'RMSE_r Mean+-SD', 'SS_RMSE_r', 'SS_RMSE_h2', 'Sat(%)', 'T_rms(N)', 'FDI Lat', 'Step(us)');
fprintf('%s\n', repmat('-', 1, 124));
for m_idx = 1:4
    rate = 100.0 * mc_succ(m_idx) / N_mc;
    if mc_succ(m_idx) > 0
        if ~isempty(mc_lat{m_idx})
            lat_str = sprintf('%5.1f ms', mean(mc_lat{m_idx}));
        else
            lat_str = 'Fixed   ';
        end
        fprintf('%-22s | %8.1f%%  | %6.4f+-%.4f  | %10.4f | %10.4f | %6.2f%%  | %8.2f | %-8s | %5.1f us\n', ...
            labels{m_idx}, rate, mean(mc_r{m_idx}), std(mc_r{m_idx}), mean(mc_ssr{m_idx}), ...
            mean(mc_ssh2{m_idx}), mean(mc_sat{m_idx}), mean(mc_trms{m_idx}), lat_str, mean(mc_us{m_idx}));
    else
        fprintf('%-22s | %8.1f%%  |             N/A |        N/A |        N/A |      N/A |      N/A |      N/A |     N/A\n', labels{m_idx}, rate);
    end
end
% Thong ke Median / IQR / P95 cho 2 phuong phap chinh
for m_idx = [3, 4]
    if mc_succ(m_idx) >= 5
        rs = sort(mc_r{m_idx});
        p95 = rs(max(1, ceil(0.95 * numel(rs))));
        fprintf('  [%s] RMSE_r: Median=%.4f m, IQR=%.4f m, P95=%.4f m | FalseAlarms=%d/%d\n', ...
            labels{m_idx}, median(rs), iqr_local(rs), p95, mc_fa(m_idx), N_mc);
    end
end
fprintf('================================================================================================================================\n');

%% Helper constructors & printers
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

function print_table_q1(methods, labels, scen, cfg, rl_net)
fprintf('%-22s | %-7s | %-9s | %-9s | %-9s | %-9s | %-11s | %-8s | %-8s\n', ...
    'Method', 'Status', 'RMSE_r(m)', 'SS_RMSE_r', 'RMSE_h2', 'SS_RMSE_h2', 'FDI Info', '|w3|_end', 'Step(us)');
fprintf('%s\n', repmat('-', 1, 120));
for i = 1:length(methods)
    res = run_single_simulation(methods{i}, scen, cfg, rl_net);
    if res.success
        if ~isnan(res.fdi_lat_ms)
            fdi_str = sprintf('R%d (%4.1fms)', res.fdi_detected_id, res.fdi_lat_ms);
        else
            fdi_str = 'Pre-known  ';
        end
        fprintf('%-22s | %-7s | %9.4f | %9.4f | %9.4f | %9.4f | %-11s | %5.2f r/s| %5.1f us\n', ...
            labels{i}, 'SUCCESS', res.rmse_r, res.ss_rmse_r, res.rmse_h2, res.ss_rmse_h2, ...
            fdi_str, res.w3_end, res.avg_us);
    else
        fprintf('%-22s | %-7s | Crash @ t=%.3fs (%s)\n', labels{i}, 'FAILED', res.t_crash, res.fail_reason);
    end
end
end

function v = iqr_local(x_sorted)
n = numel(x_sorted);
q1 = x_sorted(max(1, round(0.25 * n)));
q3 = x_sorted(max(1, round(0.75 * n)));
v = q3 - q1;
end
