function [h, dh, Jh, vhv, gh1, gh2, gh3, r_err_m] = path_geometry(p, v, cfg)
% PATH_GEOMETRY Ho tro 2 loai duong dan 3D bat bien:
%   1) 'circle'         : h1 = x^2 + y^2 - r0^2, h2 = z - z0 - Az*x
%   2) 'saddle_ellipse' : Zero-Shot 3D Elliptical Saddle (bien do cong & do cao bien thien)
%                         h1 = (a*b)*((x/a)^2 + (y/b)^2 - 1)
%                         h2 = z - z0 - As*(x^2 - y^2)/a^2

x = p(1); y = p(2); z = p(3);
r2 = max(x*x + y*y, 1e-4);

if strcmp(cfg.path_type, 'saddle_ellipse')
    a  = cfg.ell_a;
    b  = cfg.ell_b;
    As = cfg.ell_As;
    sf = a * b;

    h1  = sf * ((x/a)^2 + (y/b)^2 - 1.0);
    gh1 = [2.0*sf*x/(a^2); 2.0*sf*y/(b^2); 0.0];
    H1  = diag([2.0*sf/(a^2), 2.0*sf/(b^2), 0.0]);

    h2  = z - cfg.z0 - As * (x^2 - y^2) / (a^2);
    gh2 = [-2.0*As*x/(a^2); 2.0*As*y/(a^2); 1.0];
    H2  = diag([-2.0*As/(a^2), 2.0*As/(a^2), 0.0]);

    % Sai so lech bien ngang quy doi sang met: h1 / ||grad h1||
    r_err_m = h1 / max(norm(gh1), 1e-3);
else
    h1  = x*x + y*y - cfg.r0^2;
    gh1 = [2*x; 2*y; 0.0];
    H1  = diag([2.0, 2.0, 0.0]);

    h2  = z - cfg.z0 - cfg.Az * x;
    gh2 = [-cfg.Az; 0.0; 1.0];
    H2  = zeros(3, 3);

    r_err_m = hypot(x, y) - cfg.r0;
end

h3  = atan2(y, x);
gh3 = [-y/r2; x/r2; 0.0];
H3  = [ 2*x*y/(r2^2),      (y^2 - x^2)/(r2^2), 0.0;
       (y^2 - x^2)/(r2^2), -2*x*y/(r2^2),      0.0;
        0.0,                0.0,               0.0 ];

h   = [h1; h2; h3];
dh  = [gh1' * v; gh2' * v; gh3' * v];
Jh  = [gh1'; gh2'; gh3'];
vhv = [v' * H1 * v; v' * H2 * v; v' * H3 * v];
end
