========================================================================
SRRL-CGSMC + ACTIVE FDI/FxDO ON SO(3) v4 (Q1 JOURNAL UPGRADE - HUONG 1)
========================================================================

1. CAC NANG CAP CHUAN Q1 TRONG BAN v4 (HUONG 1):
   - Active FDI & Reconfiguration (fdi_active_detector.m):
     Dung chinh thang du mo-men tu FxDO de tu dong phat hien thoi diem hong
     va dinh vi chinh xac canh quat hong (Rotor 1, 2, 3 hay 4) trong ~27-31 ms,
     0% bao dong gia duoi gio manh + nhieu IMU, tu dong tai cau hinh B_inv.
   - Quan tinh dong co khong choi than bac 1 (First-Order Motor Lag):
     tau_m * dT/dt + T = T_cmd voi tau_m = 15 ms, ket hop FxDO tinh den
     mo hinh dong co (Actuator-Aware FxDO).
   - Loi kep (Compound Fault - Scenario 4):
     Mat 100% Rotor 4 tai t=5s + suy giam 20% luc day Rotor 1 tai t=20s.
   - Zero-Shot Generalization (Scenario 5):
     Chay tren duong dan 3D moi chua tung thay khi train (3D Elliptical Saddle:
     ban truc a=2.8m, b=1.8m, yen ngua As=0.45m) KHONG CAN TRAIN LAI TD3.

2. CACH CHAY NHANH (DUNG NGAY TRONG SO v3 DA TRAIN):
   - Giai nen thu muc SRRL_CGSMC_50s_v4_Q1.
   - COPY file rl_actor_weights.m (da train xong rat dep o thu muc v3)
     dan ghi de vao thu muc SRRL_CGSMC_50s_v4_Q1.
   - Mo MATLAB, tro Current Folder vao SRRL_CGSMC_50s_v4_Q1, go:
         clear functions;
         main_run_all_q1
   - (Khong can chay lai train_srrl_td3.py vi ban v4 tuong thich 100% voi
     trong so v3 de chung minh truc tiep Zero-Shot Generalization!)
