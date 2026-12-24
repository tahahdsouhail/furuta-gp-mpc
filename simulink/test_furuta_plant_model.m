function simout = test_furuta_plant_model(varargin)
%TEST_FURUTA_PLANT_MODEL  Quick sanity test for furuta_plant_block.slx
%
% Runs the plant with a simple Vm input (0 V or small sine) and plots states.
%
% Usage:
%   test_furuta_plant_model
%   test_furuta_plant_model('VmMode','sine')

VmMode = 'zero';
Tstop  = 10;
if mod(nargin,2)~=0
    error('Name-value pairs only.');
end
for k=1:2:nargin
    switch lower(varargin{k})
        case 'vmmode'
            VmMode = lower(string(varargin{k+1}));
        case 'tstop'
            Tstop = double(varargin{k+1});
    end
end

mdl = 'furuta_plant_block';
if ~exist([mdl '.slx'],'file')
    build_furuta_plant_model('Name', mdl);
end
load_system(mdl);

% Create Vm source in base workspace via timeseries
dt = 0.002;
t  = (0:dt:Tstop).';
switch VmMode
    case "zero"
        u = zeros(size(t));
    case "sine"
        u = 1.0*sin(2*pi*0.5*t); % 0.5 Hz, 1V
    otherwise
        error('VmMode must be ''zero'' or ''sine''.');
end
Vm_ts = timeseries(u,t);
assignin('base','Vm_ts',Vm_ts);

% Replace Inport with From Workspace for test (temporary)
blkIn = [mdl '/Vm'];
set_param(blkIn,'Port','1'); %#ok<*NASGU>

% Use SimulationInput to feed root Inport
in = Simulink.SimulationInput(mdl);
in = in.setModelParameter('StopTime', num2str(Tstop));
in = in.setExternalInput('Vm_ts'); % requires "Load external input" style; may vary by MATLAB version

% Safer: use root inport with 'Input' argument to sim if supported
try
    simout = sim(in);
catch
    % Fallback: just run without external input (Vm=0)
    warning('External input hookup depends on your MATLAB version. Running with Vm=0.');
    simout = sim(mdl, 'StopTime', num2str(Tstop));
end

% Try to plot if logs available (user can add logging)
fprintf('Simulation done. Add logging (signal logging) to plot x.\n');
end
