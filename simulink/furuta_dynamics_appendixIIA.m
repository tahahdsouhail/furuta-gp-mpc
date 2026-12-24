function [xdot, out] = furuta_dynamics_appendixIIA(x, Vm, p)
%FURUTA_DYNAMICS_APPENDIXIIA  Continuous-time Furuta model (Appendix II.A).
%
% State:
%   x = [theta1; theta2; alpha1; alpha2]
% where
%   theta1 = arm angle
%   theta2 = arm angular velocity
%   alpha1 = pendulum angle
%   alpha2 = pendulum angular velocity
%
% Input:
%   Vm = motor voltage [V]
%
% Model (paper Appendix II.A):
%   D(q) * qddot + H(q,qdot) = [tau; 0]
% with q=[theta1; alpha1], qdot=[theta2; alpha2],
% and tau = (kg*kt/Rm)*Vm.
%
% Includes electrical damping term (kg^2*kt*km/Rm)*theta2 in H1.

theta1 = x(1);
theta2 = x(2);
alpha1 = x(3);
alpha2 = x(4);

sa = sin(alpha1);
ca = cos(alpha1);

% ---- D(q) terms (Appendix II.A) ----
D1 = p.mp*p.lr^2 + 0.25*p.mp*p.lp^2*(sa^2) + p.Jr;
D2 = p.Jp + 0.25*p.mp*p.lp^2;
D3 = -0.5*p.mp*p.lp*p.lr*ca;

% ---- H(q,qdot) terms (Appendix II.A) ----
H1 = 0.5*p.mp*p.lp^2*theta2*alpha2*sa*ca ...
   + 0.5*p.mp*p.lp*p.lr*(alpha2^2)*sa ...
   + p.dr*theta2 ...
   + (p.kg^2*p.kt*p.km/p.Rm)*theta2;

H2 = -0.25*p.mp*p.lp^2*ca*sa*(theta2^2) ...
   + p.dp*alpha2 ...
   - 0.5*p.mp*p.lp*p.g*sa;

% Input torque from voltage
tau = (p.kg*p.kt/p.Rm) * Vm;

% Solve: [D1 D3; D3 D2] * [theta_ddot; alpha_ddot] = [tau - H1; -H2]
detD = D1*D2 - D3*D3;
rhs1 = tau - H1;
rhs2 = -H2;

if abs(detD) < 1e-10
    theta_ddot = 0.0;
    alpha_ddot = 0.0;
else
    theta_ddot = ( D2*rhs1 - D3*rhs2 ) / detD;
    alpha_ddot = ( -D3*rhs1 + D1*rhs2 ) / detD;
end

xdot = [theta2;
        theta_ddot;
        alpha2;
        alpha_ddot];

if nargout > 1
    out.D1 = D1; out.D2 = D2; out.D3 = D3;
    out.H1 = H1; out.H2 = H2;
    out.tau = tau;
    out.detD = detD;
end
end
