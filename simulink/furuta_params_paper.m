function p = furuta_params_paper(gear_config)
%FURUTA_PARAMS_PAPER  Parameter struct matching symbols used in Appendix II.A.
%
% Fields:
%   lr, lp, mp, Jr, Jp, dr, dp, kg, kt, km, Rm, g
%
% IMPORTANT (paper consistency):
%   Appendix II.A uses D2 = Jp + (1/4)*mp*lp^2
%   => Jp must be the pendulum inertia about its COM (Ip), not about pivot.
%   For a uniform rod: Ip = (1/12)*mp*lp^2.
%
% Notes:
%  - The paper defines symbols but does not publish a complete numeric table
%    for a specific SRV02+ROTPEN unit. The geometry/mass below are standard
%    Quanser ROTPEN long-pendulum specs; Jr/dr/dp should be identified for
%    your exact hardware for best fidelity.
%
% Usage:
%   p = furuta_params_paper();        % defaults to 'high'
%   p = furuta_params_paper('low');   % low gear
%   p = furuta_params_paper('high');  % high gear

if nargin < 1 || isempty(gear_config)
    gear_config = 'high';
end

% Gravity
p.g = 9.81;   % [m/s^2]

% ROTPEN geometry & mass (long pendulum)
p.lr = 0.20;   % [m] arm length (pivot -> pendulum joint)
p.lp = 0.65;   % [m] pendulum length
p.mp = 0.231;  % [kg] pendulum mass

% SRV02 motor electrical constants
p.Rm = 2.6;        % [ohm] armature resistance
p.kt = 7.68e-3;    % [N*m/A] torque constant
p.km = 7.68e-3;    % [V/(rad/s)] back-emf constant

% Gear ratio
switch lower(string(gear_config))
    case "low"
        p.kg = 14;
    case "high"
        p.kg = 70;
    otherwise
        error('gear_config must be ''low'' or ''high''.');
end

% Inertias
% Pendulum inertia about COM (Appendix II.A convention)
p.Jp = (1/12) * p.mp * p.lp^2;   % [kg*m^2]

% Arm inertia about vertical axis Jr (needs ID/CAD for your unit)
m_arm_equiv = 0.278;                 % [kg] coarse equivalent arm+fixture mass
p.Jr = (1/3) * m_arm_equiv * p.lr^2; % [kg*m^2] first-cut estimate

% Viscous damping (identify on your rig)
p.dr = 0.0;   % [N*m*s/rad]
p.dp = 0.0;   % [N*m*s/rad]

% Helpful derived constants (optional)
p.b_u   = (p.kg * p.kt) / p.Rm;          % [N*m/V] joint torque per volt
p.b_emf = (p.kg^2 * p.kt * p.km) / p.Rm; % [N*m*s/rad] electrical damping torque coefficient

% Meta
p.meta.gear_config = char(gear_config);
p.meta.m_arm_equiv_used_for_Jr = m_arm_equiv;
p.meta.note = 'Jp is COM inertia (Appendix II.A). Jr/dr/dp should be identified for best fidelity.';
end
