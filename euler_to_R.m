function R = euler_to_R(phi, theta, psi)
cph = cos(phi);   sph = sin(phi);
cth = cos(theta); sth = sin(theta);
cps = cos(psi);   sps = sin(psi);
Rz = [cps, -sps, 0; sps, cps, 0; 0, 0, 1];
Ry = [cth, 0, sth; 0, 1, 0; -sth, 0, cth];
Rx = [1, 0, 0; 0, cph, -sph; 0, sph, cph];
R = Rz * Ry * Rx;
end
