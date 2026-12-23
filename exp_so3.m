function R_next = exp_so3(R, Omega, dt)
wn = norm(Omega);
if wn > 1e-8
    K = skew(Omega / wn);
    ang = wn * dt;
    R_next = R * (eye(3) + sin(ang) * K + (1 - cos(ang)) * (K * K));
else
    R_next = R * (eye(3) + skew(Omega * dt));
end
end
