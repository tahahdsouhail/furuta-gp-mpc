function build_furuta_plant_model(varargin)
%BUILD_FURUTA_PLANT_MODEL Build Appendix II.A Furuta plant model as Simulink .slx
%
% Usage:
%   p_furuta = furuta_params_paper('high');
%   build_furuta_plant_model('Name','furuta_plant_block','Ts',0.002,'x0',[0;0;0.05;0]);

% ---- Parse inputs ----
ip = inputParser;
ip.addParameter('Name','furuta_plant_block',@(s)ischar(s) || (isstring(s)&&isscalar(s)));
ip.addParameter('Ts',0.002,@(x)isnumeric(x)&&isscalar(x)&&x>0);
ip.addParameter('x0',[0;0;0.05;0],@(x)isnumeric(x)&&numel(x)==4);
ip.parse(varargin{:});

mdl = char(ip.Results.Name);
Ts  = ip.Results.Ts;
x0  = ip.Results.x0(:);

% ---- Require p_furuta in base workspace ----
if evalin('base','exist(''p_furuta'',''var'')') ~= 1
    error('Base workspace must contain p_furuta. Run: p_furuta = furuta_params_paper(''high'');');
end
p = evalin('base','p_furuta');

% ---- Create/overwrite model ----
if bdIsLoaded(mdl)
    close_system(mdl,0);
end
new_system(mdl);
open_system(mdl);

% Solver settings (fixed-step; continuous dynamics integrated)
set_param(mdl,'SolverType','Fixed-step', ...
              'Solver','ode4', ...
              'FixedStep',num2str(Ts), ...
              'StopTime','10');

% ---- Blocks ----
blkVm   = [mdl '/Vm'];
blkDyn  = [mdl '/Dynamics'];

blkTh1  = [mdl '/theta1_int'];
blkTh2  = [mdl '/theta2_int'];
blkAl1  = [mdl '/alpha1_int'];
blkAl2  = [mdl '/alpha2_int'];

blkMux  = [mdl '/mux_x'];
blkOut  = [mdl '/x'];

add_block('simulink/Sources/In1', blkVm, 'Position',[30 90 60 110]);

% 4 scalar integrators
add_block('simulink/Continuous/Integrator', blkTh1, 'Position',[260 40 300 70],  'InitialCondition',num2str(x0(1)));
add_block('simulink/Continuous/Integrator', blkTh2, 'Position',[260 90 300 120], 'InitialCondition',num2str(x0(2)));
add_block('simulink/Continuous/Integrator', blkAl1, 'Position',[260 140 300 170],'InitialCondition',num2str(x0(3)));
add_block('simulink/Continuous/Integrator', blkAl2, 'Position',[260 190 300 220],'InitialCondition',num2str(x0(4)));

% MATLAB Function block
add_block('simulink/User-Defined Functions/MATLAB Function', blkDyn, ...
    'Position',[120 110 200 180]);

% Mux and output
add_block('simulink/Signal Routing/Mux', blkMux, 'Position',[380 95 400 205]);
set_param(blkMux,'Inputs','4');
add_block('simulink/Sinks/Out1', blkOut, 'Position',[470 140 500 160]);

% ---- Parameter Constant blocks (make every parameter an explicit input) ----
% Helper to add a Constant block
addC = @(name,val,pos) add_block('simulink/Sources/Constant',[mdl '/' name], ...
                                'Value',num2str(val,'%.15g'), 'Position',pos);

% Place constants on left of Dynamics
x0c = 30; y0c = 140; dy = 28;
addC('lr', p.lr, [x0c y0c+0*dy x0c+60 y0c+0*dy+20]);
addC('lp', p.lp, [x0c y0c+1*dy x0c+60 y0c+1*dy+20]);
addC('mp', p.mp, [x0c y0c+2*dy x0c+60 y0c+2*dy+20]);
addC('Jr', p.Jr, [x0c y0c+3*dy x0c+60 y0c+3*dy+20]);
addC('Jp', p.Jp, [x0c y0c+4*dy x0c+60 y0c+4*dy+20]);
addC('dr', p.dr, [x0c y0c+5*dy x0c+60 y0c+5*dy+20]);
addC('dp', p.dp, [x0c y0c+6*dy x0c+60 y0c+6*dy+20]);
addC('kg', p.kg, [x0c y0c+7*dy x0c+60 y0c+7*dy+20]);
addC('kt', p.kt, [x0c y0c+8*dy x0c+60 y0c+8*dy+20]);
addC('km', p.km, [x0c y0c+9*dy x0c+60 y0c+9*dy+20]);
addC('Rm', p.Rm, [x0c y0c+10*dy x0c+60 y0c+10*dy+20]);
addC('g',  p.g,  [x0c y0c+11*dy x0c+60 y0c+11*dy+20]);

% ---- Set MATLAB Function code (scalar ports, always parses) ----
rt = sfroot;
ch = rt.find('-isa','Stateflow.EMChart','Path',blkDyn);
if isempty(ch)
    error('Could not find Stateflow EMChart for MATLAB Function block. Is Stateflow installed/licensed?');
end
ch = ch(1);

nl = sprintf('\n');
scriptTxt = [ ...
'function [theta_ddot, alpha_ddot] = Dynamics(theta2, alpha1, alpha2, Vm, lr, lp, mp, Jr, Jp, dr, dp, kg, kt, km, Rm, g)' nl ...
'%#codegen' nl ...
'% Paper Appendix II.A Furuta dynamics (scalar form)' nl ...
'sa = sin(alpha1);' nl ...
'ca = cos(alpha1);' nl ...
'D1 = mp*(lr*lr) + 0.25*mp*(lp*lp)*(sa*sa) + Jr;' nl ...
'D2 = Jp + 0.25*mp*(lp*lp);' nl ...
'D3 = -0.5*mp*lp*lr*ca;' nl ...
'H1 = 0.5*mp*(lp*lp)*theta2*alpha2*sa*ca + 0.5*mp*lp*lr*(alpha2*alpha2)*sa + dr*theta2 + ((kg*kg*kt*km)/Rm)*theta2;' nl ...
'H2 = -0.25*mp*(lp*lp)*ca*sa*(theta2*theta2) + dp*alpha2 - 0.5*mp*lp*g*sa;' nl ...
'tau = ((kg*kt)/Rm) * Vm;' nl ...
'detD = D1*D2 - D3*D3;' nl ...
'rhs1 = tau - H1;' nl ...
'rhs2 = -H2;' nl ...
'if abs(detD) < 1e-10' nl ...
'  theta_ddot = 0.0;' nl ...
'  alpha_ddot = 0.0;' nl ...
'else' nl ...
'  theta_ddot = (D2*rhs1 - D3*rhs2)/detD;' nl ...
'  alpha_ddot = (-D3*rhs1 + D1*rhs2)/detD;' nl ...
'end' nl ...
'end' nl ...
];
ch.Script = scriptTxt;

% Update to materialize ports
set_param(mdl,'SimulationCommand','update');

% ---- Wire plant dynamics (no vectors anywhere) ----
% theta1_dot = theta2
add_line(mdl,'theta2_int/1','theta1_int/1','autorouting','on');

% alpha1_dot = alpha2
add_line(mdl,'alpha2_int/1','alpha1_int/1','autorouting','on');

% Dynamics inputs order:
% 1 theta2, 2 alpha1, 3 alpha2, 4 Vm, then 12 params
% Outputs: 1 theta_ddot, 2 alpha_ddot

% theta2, alpha1, alpha2, Vm
add_line(mdl,'theta2_int/1','Dynamics/1','autorouting','on');
add_line(mdl,'alpha1_int/1','Dynamics/2','autorouting','on');
add_line(mdl,'alpha2_int/1','Dynamics/3','autorouting','on');
add_line(mdl,'Vm/1','Dynamics/4','autorouting','on');

% Params (connect constants to Dynamics ports 5..16)
paramNames = {'lr','lp','mp','Jr','Jp','dr','dp','kg','kt','km','Rm','g'};
for k = 1:numel(paramNames)
    add_line(mdl,[paramNames{k} '/1'], sprintf('Dynamics/%d',4+k), 'autorouting','on');
end

% Dynamics outputs to integrators
add_line(mdl,'Dynamics/1','theta2_int/1','autorouting','on'); % theta_ddot -> theta2_dot
add_line(mdl,'Dynamics/2','alpha2_int/1','autorouting','on'); % alpha_ddot -> alpha2_dot

% ---- Output vector x = [theta1; theta2; alpha1; alpha2] ----
add_line(mdl,'theta1_int/1','mux_x/1','autorouting','on');
add_line(mdl,'theta2_int/1','mux_x/2','autorouting','on');
add_line(mdl,'alpha1_int/1','mux_x/3','autorouting','on');
add_line(mdl,'alpha2_int/1','mux_x/4','autorouting','on');
add_line(mdl,'mux_x/1','x/1','autorouting','on');

save_system(mdl,[mdl '.slx']);
fprintf('Saved %s.slx\n', mdl);
end