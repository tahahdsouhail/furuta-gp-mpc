%% Furuta GP-MPC on corrected Quanser plant
% Self-contained MATLAB script for:
%   1) paper-style Furuta open-loop data collection
%   2) GP_alpha / GP_theta training with ARD SE kernels
%   3) held-out validation
%   4) GP-MPC closed-loop tracking on the corrected Quanser plant
%   5) single-run and multi-run figure-style outputs
%
% IMPORTANT
% - This is a simulation-only implementation built on a corrected Quanser
%   nonlinear plant model that has already passed sanity checks.
% - It is intended to be runnable and debuggable first.
% - It is not a claim of exact byte-for-byte reproduction of the paper code.

clear; clc; close all;
rng(42);

fprintf('\n============================================================\n');
fprintf(' Furuta GP-MPC on corrected Quanser plant\n');
fprintf('============================================================\n');
fprintf('Start time: %s\n\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));

%% ==================== 1) SETTINGS ====================
cfg = struct();

% Toggle this to false after the fast version works.
cfg.fast_demo = true;

% Training collection is 100 Hz as in the paper.
cfg.dt_train = 0.010;
cfg.T_train_trial = 16.0;
cfg.max_train_trials = 80;

% Closed-loop control is 50 Hz as in the paper.
cfg.dt_ctrl = 0.020;

% Reference study lengths
if cfg.fast_demo
    cfg.T_single = 8.0;
    cfg.n_multi = 3;
    cfg.train_target = 400;
    cfg.hyperopt_subset = 180;
    cfg.gp_support = 90;
    cfg.max_gp_iters = 28;
    cfg.mpc_replan_every = 2;
    cfg.run_fig10 = false;
else
    cfg.T_single = 20.0;
    cfg.n_multi = 5;
    cfg.train_target = 800;
    cfg.hyperopt_subset = 240;
    cfg.gp_support = 120;
    cfg.max_gp_iters = 40;
    cfg.mpc_replan_every = 1;
    cfg.run_fig10 = true;
end

cfg.train_split = 0.80;
cfg.u_sat = 5.0;

% MPC / robust control settings
ctrl = struct();
ctrl.kp = 5;
ctrl.kd = 5;
ctrl.epsilon = 0.1;
ctrl.xi = 0.01;
ctrl.H = 27;
ctrl.Q1 = diag([1000, 100]);
ctrl.Q2 = diag([100, 100]);
ctrl.Q3 = diag([1000, 100]);
ctrl.R = 10;
ctrl.nu = 10;                 % paper's best tradeoff in Fig. 10(b)
ctrl.beta = 3.0;              % practical uncertainty multiplier

% GP training options
cfg.do_validation_plots = true;
cfg.verbose_gp = true;

fprintf('[1/9] Settings loaded.\n');
fprintf('  fast_demo           = %d\n', cfg.fast_demo);
fprintf('  training dt         = %.4f s\n', cfg.dt_train);
fprintf('  closed-loop dt      = %.4f s\n', cfg.dt_ctrl);
fprintf('  training target     = %d\n', cfg.train_target);
fprintf('  hyperopt subset     = %d\n', cfg.hyperopt_subset);
fprintf('  online GP support   = %d\n', cfg.gp_support);
fprintf('  MPC horizon H       = %d\n', ctrl.H);
fprintf('  MPC replans every   = %d step(s)\n', cfg.mpc_replan_every);
fprintf('  input saturation    = +/- %.2f V\n\n', cfg.u_sat);

%% ==================== 2) CORRECTED QUANSER PLANT ====================
params = getQuanserParams();

fprintf('[2/9] Corrected Quanser parameters loaded.\n');
disp(params);

%% ==================== 3) BUILD REFERENCE TRAJECTORIES ====================
refSingle = buildReferenceSet(cfg.T_single, cfg.dt_ctrl);
fprintf('[3/9] Reference trajectories prepared.\n');
fprintf('  single-run samples  = %d\n\n', numel(refSingle.t));

%% ==================== 4) COLLECT PAPER-STYLE TRAINING DATA ====================
fprintf('[4/9] Collecting paper-style open-loop training data...\n');
trainPool = collectPaperStyleTrainingData(params, cfg);
fprintf('  training pool size  = %d samples\n\n', size(trainPool.X_alpha,1));

%% ==================== 5) SPLIT DATA AND TRAIN GP MODELS ====================
fprintf('[5/9] Splitting data and fitting GP models...\n');
[dataAlpha, dataTheta] = buildTrainValSets(trainPool, cfg);

gpAlpha = fitGpModel(dataAlpha.X_train, dataAlpha.y_train, cfg, 'GP_alpha');
gpTheta = fitGpModel(dataTheta.X_train, dataTheta.y_train, cfg, 'GP_theta');

fprintf('  GP_alpha support    = %d\n', size(gpAlpha.Xs,1));
fprintf('  GP_theta support    = %d\n', size(gpTheta.Xs,1));
fprintf('  GP_alpha nlml       = %.6f\n', gpAlpha.nlml);
fprintf('  GP_theta nlml       = %.6f\n\n', gpTheta.nlml);

%% ==================== 6) VALIDATE GPs ====================
fprintf('[6/9] Validating learned GP models on held-out data...\n');
valAlpha = evaluateGpDataset(gpAlpha, dataAlpha.X_val, dataAlpha.y_val);
valTheta = evaluateGpDataset(gpTheta, dataTheta.X_val, dataTheta.y_val);

fprintf('  GP_alpha RMSE       = %.6f\n', valAlpha.rmse);
fprintf('  GP_alpha MAE        = %.6f\n', valAlpha.mae);
fprintf('  GP_theta RMSE       = %.6f\n', valTheta.rmse);
fprintf('  GP_theta MAE        = %.6f\n\n', valTheta.mae);

if cfg.do_validation_plots
    plotValidationFigures(valAlpha, valTheta);
end

%% ==================== 7) BUILD ROBUST-CONTROL MATRICES ====================
fprintf('[7/9] Building robust-control matrices...\n');
robust = buildRobustMatrices(ctrl);
fprintf('  lambda1             = %.6f\n', robust.lambda1);
fprintf('  lambda2             = %.6f\n\n', robust.lambda2);

%% ==================== 8) SINGLE-RUN GP-MPC ====================
fprintf('[8/9] Running single-run GP-MPC studies...\n');

optsRun = struct();
optsRun.replan_every = cfg.mpc_replan_every;
optsRun.tag = 'single-composite';
singleComposite = runClosedLoopGpMpc(params, ctrl, robust, gpAlpha, gpTheta, refSingle.composite, cfg, optsRun);

optsRun.tag = 'single-square';
singleSquare = runClosedLoopGpMpc(params, ctrl, robust, gpAlpha, gpTheta, refSingle.square, cfg, optsRun);

plotSingleRunFigures(singleComposite, singleSquare, refSingle);
fprintf('  single-run composite RMSE theta = %.6f rad\n', localRms(singleComposite.e_theta));
fprintf('  single-run composite RMSE alpha = %.6f rad\n', localRms(singleComposite.e_alpha));
fprintf('  single-run square    RMSE theta = %.6f rad\n', localRms(singleSquare.e_theta));
fprintf('  single-run square    RMSE alpha = %.6f rad\n\n', localRms(singleSquare.e_alpha));

%% ==================== 9) MULTI-RUN STATISTICS (+ optional Fig.10-style studies) ====================
fprintf('[9/9] Running multi-run statistics...\n');

multiComposite = runMultiRunStudy(params, ctrl, robust, gpAlpha, gpTheta, refSingle.composite, cfg, 'composite');
multiSquare    = runMultiRunStudy(params, ctrl, robust, gpAlpha, gpTheta, refSingle.square, cfg, 'square');

plotMultiRunFigures(multiComposite, multiSquare, refSingle);

fig10 = [];
if cfg.run_fig10
    fig10 = runSensitivityStudies(params, ctrl, robust, gpAlpha, gpTheta, trainPool, refSingle.composite, cfg);
end

save('furuta_gpmpc_quanser_full_results.mat', ...
     'params', 'cfg', 'ctrl', 'gpAlpha', 'gpTheta', ...
     'dataAlpha', 'dataTheta', 'valAlpha', 'valTheta', ...
     'singleComposite', 'singleSquare', 'multiComposite', 'multiSquare', ...
     'fig10');

fprintf('\nSaved results to furuta_gpmpc_quanser_full_results.mat\n');
fprintf('All done.\n');

%% ========================================================================
%%                               FUNCTIONS
%% ========================================================================

function params = getQuanserParams()
    params = struct();

    % SRV02 + high gear
    params.Rm    = 2.6;
    params.kt    = 0.00767;
    params.km    = 0.00767;
    params.Kg    = 70;
    params.eta_g = 0.90;
    params.eta_m = 0.69;
    params.g     = 9.81;

    % Rotary arm
    params.lr = 0.2159;
    params.Jr = 9.98291e-4;

    % Pendulum
    params.mp = 0.127;
    params.Lp = 0.33655;
    params.lp = 0.155575;
    params.Jp = 1.19873e-3;

    % Damping
    params.dr = 0.015;
    params.dp = 0.0024;

    % Voltage-to-load torque
    params.Kt_load = params.eta_g * params.eta_m * params.Kg * params.kt / params.Rm;
    params.Ke_load = params.Kg * params.km;
end

function ref = buildReferenceSet(T, dt)
    t = 0:dt:T;
    ref = struct();
    ref.t = t;

    th1 = 0.6 * sin(t) + 0.4 * sin(4*t);
    th2 = 0.6 * cos(t) + 1.6 * cos(4*t);
    ref.composite = struct('t', t, 'theta_d', [th1; th2], 'name', 'composite');

    sq = 0.6 * sign(sin(t));
    sq(1) = 0;
    sqd = gradient(sq, dt);
    ref.square = struct('t', t, 'theta_d', [sq; sqd], 'name', 'square');
end

function trainPool = collectPaperStyleTrainingData(params, cfg)
    X_alpha_all = [];
    y_alpha_all = [];
    X_theta_all = [];
    y_theta_all = [];

    trial = 0;
    target = cfg.train_target;

    while size(X_alpha_all,1) < target && trial < cfg.max_train_trials
        trial = trial + 1;

        alpha0     = 0.12 * randn();
        alpha_dot0 = 2.0 * randn();

        fprintf('  training trial %03d | alpha0 = %+ .4f rad | alphaDot0 = %+ .4f rad/s\n', ...
                trial, alpha0, alpha_dot0);

        N = floor(cfg.T_train_trial / cfg.dt_train) + 1;
        t = (0:N-1) * cfg.dt_train;

        theta = zeros(1,N);
        alpha = zeros(1,N);
        theta_dot = zeros(1,N);
        alpha_dot = zeros(1,N);
        theta(1) = 0;
        alpha(1) = alpha0;
        theta_dot(1) = 0;
        alpha_dot(1) = alpha_dot0;

        u = zeros(1,N-1);
        theta_ddot_hist = zeros(1,N-1);
        alpha_ddot_hist = zeros(1,N-1);

        for k = 1:N-1
            if abs(alpha(k)) <= pi/3
                uk = 3.0 * sin(8.0 * t(k)) + 1.5 * sin(40.0 * t(k));
            else
                uk = 0.0;
            end
            uk = saturateVoltage(uk, 5.0);
            u(k) = uk;

            [theta_dot(k+1), alpha_dot(k+1), theta(k+1), alpha(k+1), ...
             theta_ddot_hist(k), alpha_ddot_hist(k)] = ...
                furutaDynamicsVoltageQuanser(theta(k), alpha(k), theta_dot(k), alpha_dot(k), uk, cfg.dt_train, params);
        end

        mask = abs(alpha(1:end-1)) <= pi/3;

        % GP_alpha: kappa_alpha(theta, theta_dot, alpha, alpha_dot)
        X_alpha = [theta(1:end-1)', theta_dot(1:end-1)', alpha(1:end-1)', alpha_dot(1:end-1)'];
        y_alpha = u(:) - alpha_ddot_hist(:);

        % GP_theta: theta_ddot(theta, theta_dot, alpha, alpha_dot, u)
        X_theta = [theta(1:end-1)', theta_dot(1:end-1)', alpha(1:end-1)', alpha_dot(1:end-1)', u(:)];
        y_theta = theta_ddot_hist(:);

        X_alpha = X_alpha(mask,:);
        y_alpha = y_alpha(mask,:);
        X_theta = X_theta(mask,:);
        y_theta = y_theta(mask,:);

        valid = isfinite(y_alpha) & isfinite(y_theta);
        X_alpha = X_alpha(valid,:);
        y_alpha = y_alpha(valid,:);
        X_theta = X_theta(valid,:);
        y_theta = y_theta(valid,:);

        X_alpha_all = [X_alpha_all; X_alpha]; %#ok<AGROW>
        y_alpha_all = [y_alpha_all; y_alpha]; %#ok<AGROW>
        X_theta_all = [X_theta_all; X_theta]; %#ok<AGROW>
        y_theta_all = [y_theta_all; y_theta]; %#ok<AGROW>

        fprintf('    -> cumulative valid samples: %d / %d\n', size(X_alpha_all,1), target);
    end

    nKeep = min(target, size(X_alpha_all,1));
    idx = randperm(size(X_alpha_all,1), nKeep);

    trainPool = struct();
    trainPool.X_alpha = X_alpha_all(idx,:);
    trainPool.y_alpha = y_alpha_all(idx,:);
    trainPool.X_theta = X_theta_all(idx,:);
    trainPool.y_theta = y_theta_all(idx,:);
end

function [dataAlpha, dataTheta] = buildTrainValSets(trainPool, cfg)
    nA = size(trainPool.X_alpha,1);
    idxA = randperm(nA);
    nATrain = max(10, floor(cfg.train_split * nA));
    trA = idxA(1:nATrain);
    vaA = idxA(nATrain+1:end);

    nT = size(trainPool.X_theta,1);
    idxT = randperm(nT);
    nTTrain = max(10, floor(cfg.train_split * nT));
    trT = idxT(1:nTTrain);
    vaT = idxT(nTTrain+1:end);

    dataAlpha = struct( ...
        'X_train', trainPool.X_alpha(trA,:), ...
        'y_train', trainPool.y_alpha(trA,:), ...
        'X_val', trainPool.X_alpha(vaA,:), ...
        'y_val', trainPool.y_alpha(vaA,:) );

    dataTheta = struct( ...
        'X_train', trainPool.X_theta(trT,:), ...
        'y_train', trainPool.y_theta(trT,:), ...
        'X_val', trainPool.X_theta(vaT,:), ...
        'y_val', trainPool.y_theta(vaT,:) );
end

function gp = fitGpModel(X, y, cfg, modelName)
    fprintf('  fitting %s with %d samples and %d features...\n', modelName, size(X,1), size(X,2));

    % Normalize
    [Xn, muX, sigX] = normalizeMatrix(X);
    [yn, muy, sigy] = normalizeVector(y);

    % Hyperparameter subset
    nHyper = min(cfg.hyperopt_subset, size(Xn,1));
    idxHyper = selectSupportIndices(Xn, nHyper, 1);
    Xh = Xn(idxHyper,:);
    yh = yn(idxHyper);

    fprintf('    hyperopt subset = %d samples\n', size(Xh,1));

    d = size(Xn,2);
    theta0 = [0; zeros(d,1); log(0.10)];  % [log sf ; log ell_1..d ; log sn]

    if exist('fminunc','file') == 2
        opt = optimoptions('fminunc', ...
            'Algorithm', 'trust-region', ...
            'SpecifyObjectiveGradient', true, ...
            'Display', ternary(cfg.verbose_gp, 'iter', 'off'), ...
            'MaxIterations', cfg.max_gp_iters, ...
            'OptimalityTolerance', 1e-4);
        [thetaOpt, fval] = fminunc(@(th) gpNegLogLikArdSe(th, Xh, yh), theta0, opt);
    else
        warning('%s: fminunc not found, using fminsearch without gradient.', modelName);
        opt = optimset('Display', ternary(cfg.verbose_gp, 'iter', 'off'), 'MaxIter', cfg.max_gp_iters);
        thetaOpt = fminsearch(@(th) gpNegLogLikArdSeValueOnly(th, Xh, yh), theta0, opt);
        fval = gpNegLogLikArdSeValueOnly(thetaOpt, Xh, yh);
    end

    % Online support compression
    nSupp = min(cfg.gp_support, size(Xn,1));
    idxSupp = selectSupportIndices(Xn, nSupp, 2);
    Xs = Xn(idxSupp,:);
    ys = yn(idxSupp);

    [K, L, alpha] = gpPrecompute(Xs, ys, thetaOpt);

    gp = struct();
    gp.name = modelName;
    gp.theta = thetaOpt;
    gp.nlml = fval;

    gp.muX = muX;
    gp.sigX = sigX;
    gp.muy = muy;
    gp.sigy = sigy;

    gp.Xs = Xs;
    gp.ys = ys;
    gp.K = K;
    gp.L = L;
    gp.alpha = alpha;

    fprintf('    compressed online support = %d samples\n', size(Xs,1));
end

function [Xn, muX, sigX] = normalizeMatrix(X)
    muX = mean(X,1);
    sigX = std(X,0,1);
    sigX(sigX < 1e-8) = 1.0;
    Xn = (X - muX) ./ sigX;
end

function [yn, muy, sigy] = normalizeVector(y)
    muy = mean(y);
    sigy = std(y);
    if sigy < 1e-8
        sigy = 1.0;
    end
    yn = (y - muy) / sigy;
end

function idx = selectSupportIndices(X, m, seedShift)
    n = size(X,1);
    if m >= n
        idx = (1:n)';
        return;
    end

    rng(100 + seedShift);
    idx = zeros(m,1);
    idx(1) = randi(n);

    d2 = sum((X - X(idx(1),:)).^2, 2);
    for k = 2:m
        [~, idx(k)] = max(d2);
        dk = sum((X - X(idx(k),:)).^2, 2);
        d2 = min(d2, dk);
    end

    idx = unique(idx, 'stable');
    if numel(idx) < m
        remaining = setdiff((1:n)', idx, 'stable');
        idx = [idx; remaining(1:(m-numel(idx)))];
    end
end

function [val, grad] = gpNegLogLikArdSe(theta, X, y)
    [K, L, alpha, Ksig] = gpPrecompute(X, y, theta);

    n = size(X,1);
    val = 0.5 * (y' * alpha) + sum(log(diag(L))) + 0.5 * n * log(2*pi);

    if nargout < 2
        return;
    end

    invK = L' \ (L \ eye(n));
    W = invK - alpha * alpha';

    sf2 = exp(2 * theta(1));
    ell = exp(theta(2:end-1));
    sn2 = exp(2 * theta(end));

    d = size(X,2);
    grad = zeros(size(theta));

    % dK / d log(sf)
    dK = 2 * Ksig;
    grad(1) = 0.5 * sum(sum(W .* dK));

    % dK / d log(ell_j)
    for j = 1:d
        Dj = bsxfun(@minus, X(:,j), X(:,j)').^2 / (ell(j)^2);
        dK = Ksig .* Dj;
        grad(1+j) = 0.5 * sum(sum(W .* dK));
    end

    % dK / d log(sn)
    dK = 2 * sn2 * eye(n);
    grad(end) = 0.5 * sum(sum(W .* dK));
end

function val = gpNegLogLikArdSeValueOnly(theta, X, y)
    val = gpNegLogLikArdSe(theta, X, y);
end

function [K, L, alpha, Ksig] = gpPrecompute(X, y, theta)
    sf2 = exp(2 * theta(1));
    ell = exp(theta(2:end-1));
    sn2 = exp(2 * theta(end));

    Ksig = gpKernelArdSe(X, X, sf2, ell);
    K = Ksig + sn2 * eye(size(X,1));
    K = (K + K') / 2;

    jitter = 1e-8;
    ok = false;
    for tr = 1:8
        [L, p] = chol(K + jitter * eye(size(K,1)), 'lower');
        if p == 0
            ok = true;
            break;
        end
        jitter = 10 * jitter;
    end
    if ~ok
        error('Cholesky failed in gpPrecompute.');
    end

    alpha = L' \ (L \ y);
end

function K = gpKernelArdSe(X1, X2, sf2, ell)
    X1s = bsxfun(@rdivide, X1, ell');
    X2s = bsxfun(@rdivide, X2, ell');
    D2 = sqDist(X1s, X2s);
    K = sf2 * exp(-0.5 * D2);
end

function D2 = sqDist(X1, X2)
    a = sum(X1.^2, 2);
    b = sum(X2.^2, 2)';
    D2 = bsxfun(@plus, a, b) - 2 * (X1 * X2');
    D2 = max(D2, 0);
end

function out = evaluateGpDataset(gp, X, y)
    n = size(X,1);
    mu = zeros(n,1);
    varp = zeros(n,1);

    for i = 1:n
        [mu(i), varp(i)] = gpPredictSingle(gp, X(i,:), false);
    end

    out = struct();
    out.mu = mu;
    out.var = varp;
    out.y = y;
    out.rmse = sqrt(mean((mu - y).^2));
    out.mae = mean(abs(mu - y));
end

function [mu, varp, grad] = gpPredictSingle(gp, x, needGrad)
    if nargin < 3
        needGrad = false;
    end

    x = x(:)';
    xn = (x - gp.muX) ./ gp.sigX;

    sf2 = exp(2 * gp.theta(1));
    ell = exp(gp.theta(2:end-1));

    k = gpKernelArdSe(gp.Xs, xn, sf2, ell);     % n x 1
    mu_n = k' * gp.alpha;

    v = gp.L \ k;
    var_n = max(sf2 - v' * v, 1e-9);

    mu = gp.muy + gp.sigy * mu_n;
    varp = (gp.sigy^2) * var_n;

    if ~needGrad
        grad = [];
        return;
    end

    n = size(gp.Xs,1);
    d = size(gp.Xs,2);
    dk_dx = zeros(n, d);
    for j = 1:d
        dk_dx(:,j) = k .* ((gp.Xs(:,j) - xn(j)) / (ell(j)^2));
    end
    grad_n = (dk_dx' * gp.alpha)';  % 1xd
    grad = gp.sigy * (grad_n ./ gp.sigX);
end

function robust = buildRobustMatrices(ctrl)
    kp = ctrl.kp;
    kd = ctrl.kd;
    epsv = ctrl.epsilon;

    A = [0 1; -kp/epsv^2, -kd/epsv];
    [V, D] = eig(A);

    lambda1 = D(1,1);
    lambda2 = D(2,2);
    P_alpha = diag([-1/(2*real(lambda1)), -1/(2*real(lambda2))]);
    P = (V' \ P_alpha) / V;
    P = (P + P') / 2;

    robust = struct();
    robust.P = P;
    robust.B = [0; 1];
    robust.Fm = [1 ctrl.epsilon*0 + 0; 0 1]; %#ok<NASGU>
    robust.lambda1 = real(lambda1);
    robust.lambda2 = real(lambda2);
    robust.A_alpha = [1 cfgSafe(ctrl, 'dt_placeholder', 0); 0 1]; %#ok<NASGU>
end

function out = cfgSafe(~, ~, defaultVal)
    out = defaultVal;
end

function run = runClosedLoopGpMpc(params, ctrl, robust, gpAlpha, gpTheta, ref, cfg, optsRun)
    dt = cfg.dt_ctrl;
    N = numel(ref.t);
    H = ctrl.H;

    x = zeros(4, N);  % [theta; alpha; theta_dot; alpha_dot]
    x(:,1) = [0; 0.10; 0; 0];

    alpha_d = zeros(2, N);
    u = zeros(1, N-1);
    w_used = zeros(1, N-1);
    sigma_alpha_hist = zeros(1, N-1);

    w_plan = zeros(H,1);
    alpha_d_state = [0; 0];

    % Discrete desired-alpha integrator
    Fm = [1 dt; 0 1];
    Gm = [0; dt];

    lb = [-0.5; -10; -10 * ones(H,1)];
    ub = [ 0.5;  10;  10 * ones(H,1)];

    optsFmin = [];
    if exist('fmincon','file') == 2
        optsFmin = optimoptions('fmincon', ...
            'Display', 'off', ...
            'Algorithm', 'sqp', ...
            'MaxIterations', ternary(cfg.fast_demo, 20, 40), ...
            'OptimalityTolerance', 1e-3);
    end

    for k = 1:N-1
        if mod(k-1, max(1, floor((N-1)/6))) == 0 || k == N-1
            fprintf('  [%s] step %4d / %4d | theta = %+ .3f | alpha = %+ .3f\n', ...
                    optsRun.tag, k, N-1, x(1,k), x(2,k));
        end

        Hk = min(H, N - k);
        refSeg = packReferenceSegment(ref, k, Hk);

        needReplan = (k == 1) || (mod(k-1, optsRun.replan_every) == 0);

        if needReplan
            x0 = [alpha_d_state; w_plan];
            if numel(x0) ~= 2 + H
                x0 = [alpha_d_state; zeros(H,1)];
            end

            costFun = @(z) mpcCostGp(z, x(:,k), refSeg, gpAlpha, gpTheta, ctrl, cfg, Hk);

            if isempty(optsFmin)
                zOpt = x0;
            else
                try
                    zOpt = fmincon(costFun, x0, [], [], [], [], lb, ub, [], optsFmin);
                catch
                    zOpt = x0;
                end
            end

            alpha_d_state = zOpt(1:2);
            w_plan = zOpt(3:end);
        end

        alpha_d(:,k) = alpha_d_state;
        w_now = w_plan(1);

        % Internal inverse dynamics controller
        Xa = [x(1,k), x(3,k), x(2,k), x(4,k)];
        [mu_a, sig_a] = gpPredictSingle(gpAlpha, Xa, false);

        e1 = wrapToPi(x(2,k) - alpha_d_state(1));
        e2 = x(4,k) - alpha_d_state(2);

        v = w_now - (ctrl.kd / ctrl.epsilon) * e2 - (ctrl.kp / ctrl.epsilon^2) * e1;

        rho = ctrl.beta * sqrt(max(sig_a, 1e-9));
        BTPe = robust.B' * robust.P * [e1; e2];

        if abs(BTPe) > ctrl.xi
            r = -rho * sign(BTPe);
        else
            r = -(rho / ctrl.xi) * BTPe;
        end

        uk = mu_a + v + r;
        uk = saturateVoltage(uk, cfg.u_sat);

        u(k) = uk;
        w_used(k) = w_now;
        sigma_alpha_hist(k) = sqrt(max(sig_a, 0));

        [theta_dot_next, alpha_dot_next, theta_next, alpha_next] = ...
            furutaDynamicsVoltageQuanser(x(1,k), x(2,k), x(3,k), x(4,k), uk, dt, params);

        x(:,k+1) = [theta_next; alpha_next; theta_dot_next; alpha_dot_next];

        % propagate desired alpha one step
        alpha_d_state = Fm * alpha_d_state + Gm * w_now;
        w_plan = [w_plan(2:end); w_plan(end)];
    end

    alpha_d(:,N) = alpha_d_state;

    run = struct();
    run.t = ref.t;
    run.x = x;
    run.alpha_d = alpha_d;
    run.u = u;
    run.w = w_used;
    run.sigma_alpha = sigma_alpha_hist;
    run.ref = ref;
    run.e_theta = x(1,:) - ref.theta_d(1,:);
    run.e_alpha = wrapToPi(x(2,:) - alpha_d(1,:));
end

function J = mpcCostGp(z, xk, refSeg, gpAlpha, gpTheta, ctrl, cfg, Hk)
    dt = cfg.dt_ctrl;
    Fm = [1 dt; 0 1];
    Gm = [0; dt];

    alpha_d = z(1:2);
    w = z(3:end);

    theta_mu = [xk(1); xk(3)];
    Sigma = zeros(2,2);

    J = alpha_d' * ctrl.Q2 * alpha_d;

    for i = 1:Hk
        Xa = [theta_mu(1), theta_mu(2), alpha_d(1), alpha_d(2)];
        [mu_a, sig_a] = gpPredictSingle(gpAlpha, Xa, false);

        u_pred = mu_a + w(i);

        Xt = [theta_mu(1), theta_mu(2), alpha_d(1), alpha_d(2), u_pred];
        [mu_th, sig_th, grad_th] = gpPredictSingle(gpTheta, Xt, true);

        theta_mu_next = Fm * theta_mu + Gm * mu_th;

        Acl = Fm;
        Acl(:,1) = Acl(:,1) + Gm * grad_th(1);
        Acl(:,2) = Acl(:,2) + Gm * grad_th(2);

        Sigma_next = Acl * Sigma * Acl' + Gm * sig_th * Gm';
        Sigma_next = (Sigma_next + Sigma_next') / 2;

        e = theta_mu_next - refSeg.theta_d(:,i+1);
        J = J + e' * ctrl.Q1 * e + trace(ctrl.Q1 * Sigma_next) + ctrl.R * (w(i)^2);

        if i == 1
            J = J + ctrl.nu * sqrt(max(sig_a, 1e-9));
        end

        alpha_d = Fm * alpha_d + Gm * w(i);
        theta_mu = theta_mu_next;
        Sigma = Sigma_next;
    end

    eT = theta_mu - refSeg.theta_d(:,Hk+1);
    J = J + eT' * ctrl.Q3 * eT + trace(ctrl.Q3 * Sigma);

    if ~isfinite(J)
        J = 1e12;
    end
end

function refSeg = packReferenceSegment(ref, k, Hk)
    refSeg = struct();
    refSeg.theta_d = ref.theta_d(:, k:(k+Hk));
end

function plotValidationFigures(valAlpha, valTheta)
    figure('Name','GP validation','Position',[80 80 1100 800]);

    subplot(2,2,1);
    plot(valAlpha.y, valAlpha.mu, '.');
    grid on; xlabel('true'); ylabel('pred');
    title(sprintf('GP\\_alpha val, RMSE = %.4f', valAlpha.rmse));

    subplot(2,2,2);
    plot(valTheta.y, valTheta.mu, '.');
    grid on; xlabel('true'); ylabel('pred');
    title(sprintf('GP\\_theta val, RMSE = %.4f', valTheta.rmse));

    subplot(2,2,3);
    plot(valAlpha.y - valAlpha.mu, 'LineWidth', 1);
    grid on; xlabel('sample'); ylabel('error');
    title('GP\_alpha residuals');

    subplot(2,2,4);
    plot(valTheta.y - valTheta.mu, 'LineWidth', 1);
    grid on; xlabel('sample'); ylabel('error');
    title('GP\_theta residuals');
end

function plotSingleRunFigures(singleComposite, singleSquare, refSet)
    figure('Name','Single-run GP-MPC composite','Position',[60 60 1400 850]);

    t = refSet.composite.t;
    subplot(2,3,1);
    plot(t, singleComposite.x(1,:), 'b-', 'LineWidth', 1.5); hold on;
    plot(t, refSet.composite.theta_d(1,:), 'r--', 'LineWidth', 1.5);
    grid on; xlabel('Time (s)'); ylabel('\theta (rad)'); title('Composite: \theta');

    subplot(2,3,2);
    plot(t, singleComposite.x(2,:), 'b-', 'LineWidth', 1.5); hold on;
    plot(t, singleComposite.alpha_d(1,:), 'r--', 'LineWidth', 1.5);
    grid on; xlabel('Time (s)'); ylabel('\alpha (rad)'); title('Composite: \alpha and \alpha_d');

    subplot(2,3,3);
    plot(t, singleComposite.e_theta, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('e_\theta (rad)'); title('Composite: tracking error');

    subplot(2,3,4);
    plot(t, singleComposite.e_alpha, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('e_\alpha (rad)'); title('Composite: balance error');

    subplot(2,3,5);
    plot(t(1:end-1), singleComposite.u, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('V_m (V)'); title('Composite: control voltage');

    subplot(2,3,6);
    plot(t(1:end-1), singleComposite.w, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('w'); title('Composite: MPC solution');

    saveas(gcf, 'Fig6_style_single_composite.png');

    figure('Name','Single-run GP-MPC square','Position',[80 80 1400 850]);

    t = refSet.square.t;
    subplot(2,3,1);
    plot(t, singleSquare.x(1,:), 'b-', 'LineWidth', 1.5); hold on;
    plot(t, refSet.square.theta_d(1,:), 'r--', 'LineWidth', 1.5);
    grid on; xlabel('Time (s)'); ylabel('\theta (rad)'); title('Square: \theta');

    subplot(2,3,2);
    plot(t, singleSquare.x(2,:), 'b-', 'LineWidth', 1.5); hold on;
    plot(t, singleSquare.alpha_d(1,:), 'r--', 'LineWidth', 1.5);
    grid on; xlabel('Time (s)'); ylabel('\alpha (rad)'); title('Square: \alpha and \alpha_d');

    subplot(2,3,3);
    plot(t, singleSquare.e_theta, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('e_\theta (rad)'); title('Square: tracking error');

    subplot(2,3,4);
    plot(t, singleSquare.e_alpha, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('e_\alpha (rad)'); title('Square: balance error');

    subplot(2,3,5);
    plot(t(1:end-1), singleSquare.u, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('V_m (V)'); title('Square: control voltage');

    subplot(2,3,6);
    plot(t(1:end-1), singleSquare.w, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('w'); title('Square: MPC solution');

    saveas(gcf, 'Fig6_style_single_square.png');
end

function multi = runMultiRunStudy(params, ctrl, robust, gpAlpha, gpTheta, ref, cfg, tag)
    fprintf('  multi-run study: %s | runs = %d\n', tag, cfg.n_multi);

    N = numel(ref.t);
    e_theta_all = zeros(cfg.n_multi, N);
    e_alpha_all = zeros(cfg.n_multi, N);

    for r = 1:cfg.n_multi
        fprintf('    run %d / %d\n', r, cfg.n_multi);
        optsRun = struct();
        optsRun.replan_every = cfg.mpc_replan_every;
        optsRun.tag = sprintf('%s-%d', tag, r);

        run = runClosedLoopGpMpc(params, ctrl, robust, gpAlpha, gpTheta, ref, cfg, optsRun);

        e_theta_all(r,:) = run.e_theta;
        e_alpha_all(r,:) = run.e_alpha;
    end

    multi = struct();
    multi.t = ref.t;
    multi.e_theta_all = e_theta_all;
    multi.e_alpha_all = e_alpha_all;
    multi.mean_e_theta = mean(e_theta_all, 1);
    multi.std_e_theta = std(e_theta_all, 0, 1);
    multi.mean_e_alpha = mean(e_alpha_all, 1);
    multi.std_e_alpha = std(e_alpha_all, 0, 1);
end

function plotMultiRunFigures(multiComposite, multiSquare, refSet)
    figure('Name','Multi-run statistics','Position',[100 100 1300 850]);

    t = refSet.composite.t;
    subplot(2,2,1);
    fillBand(t, multiComposite.mean_e_theta, multiComposite.std_e_theta);
    xlabel('Time (s)'); ylabel('mean e_theta (rad)');
    title('Composite: mean +/- std of e_theta'); grid on;

    subplot(2,2,2);
    fillBand(t, multiComposite.mean_e_alpha, multiComposite.std_e_alpha);
    xlabel('Time (s)'); ylabel('mean e_alpha (rad)');
    title('Composite: mean +/- std of e_alpha'); grid on;

    t = refSet.square.t;
    subplot(2,2,3);
    fillBand(t, multiSquare.mean_e_theta, multiSquare.std_e_theta);
    xlabel('Time (s)'); ylabel('mean e_theta (rad)');
    title('Square: mean +/- std of e_theta'); grid on;

    subplot(2,2,4);
    fillBand(t, multiSquare.mean_e_alpha, multiSquare.std_e_alpha);
    xlabel('Time (s)'); ylabel('mean e_alpha (rad)');
    title('Square: mean +/- std of e_alpha'); grid on;

    saveas(gcf, 'Fig7_style_multi_runs.png');
end

function fillBand(t, mu, sigma)
    X = [t, fliplr(t)];
    Y = [mu + sigma, fliplr(mu - sigma)];
    fill(X, Y, [0.85 0.85 1.0], 'EdgeColor', 'none'); hold on;
    plot(t, mu, 'b-', 'LineWidth', 1.5);
end

function fig10 = runSensitivityStudies(params, ctrl, robust, gpAlphaBase, gpThetaBase, trainPool, ref, cfg)
    fprintf('  running Fig.10-style sensitivity studies...\n');

    sizes = [200 400 600 800];
    nAvail = size(trainPool.X_alpha,1);
    sizes = sizes(sizes <= nAvail);
    if isempty(sizes)
        sizes = nAvail;
    end

    fig10 = struct();
    fig10.sizes = sizes;
    fig10.errBySize = cell(numel(sizes),1);

    for i = 1:numel(sizes)
        fprintf('    retraining with %d points...\n', sizes(i));

        subData = subsampleTrainingPool(trainPool, sizes(i));
        [da, dt] = buildTrainValSets(subData, cfg);

        gpA = fitGpModel(da.X_train, da.y_train, cfg, sprintf('GP_alpha_%d', sizes(i)));
        gpT = fitGpModel(dt.X_train, dt.y_train, cfg, sprintf('GP_theta_%d', sizes(i)));

        optsRun = struct('replan_every', cfg.mpc_replan_every, 'tag', sprintf('10a-%d', sizes(i)));
        run = runClosedLoopGpMpc(params, ctrl, robust, gpA, gpT, ref, cfg, optsRun);
        fig10.errBySize{i} = [abs(run.e_theta(:)), abs(run.e_alpha(:))];
    end

    nuVals = [0 10 40 60];
    fig10.nuVals = nuVals;
    fig10.errByNu = cell(numel(nuVals),1);

    for i = 1:numel(nuVals)
        ctrl_i = ctrl;
        ctrl_i.nu = nuVals(i);
        optsRun = struct('replan_every', cfg.mpc_replan_every, 'tag', sprintf('10b-nu-%d', nuVals(i)));
        run = runClosedLoopGpMpc(params, ctrl_i, robust, gpAlphaBase, gpThetaBase, ref, cfg, optsRun);
        fig10.errByNu{i} = [abs(run.e_theta(:)), abs(run.e_alpha(:))];
    end

    figure('Name','Fig10-style studies','Position',[120 120 1200 500]);
    subplot(1,2,1); hold on;
    for i = 1:numel(sizes)
        E = fig10.errBySize{i};
        plot(convexHullX(E(:,1), E(:,2)), convexHullY(E(:,1), E(:,2)), 'LineWidth', 1.2);
    end
    xlabel('||e_theta|| (rad)'); ylabel('||e_alpha|| (rad)'); grid on;
    legend(arrayfun(@(x) sprintf('%d points', x), sizes, 'UniformOutput', false), 'Location', 'best');
    title('Fig.10(a)-style');

    subplot(1,2,2); hold on;
    for i = 1:numel(nuVals)
        E = fig10.errByNu{i};
        plot(convexHullX(E(:,1), E(:,2)), convexHullY(E(:,1), E(:,2)), 'LineWidth', 1.2);
    end
    xlabel('||e_theta|| (rad)'); ylabel('||e_alpha|| (rad)'); grid on;
    legend(arrayfun(@(x) sprintf('nu = %d', x), nuVals, 'UniformOutput', false), 'Location', 'best');
    title('Fig.10(b)-style');

    saveas(gcf, 'Fig10_style_sensitivity.png');
end

function sub = subsampleTrainingPool(trainPool, n)
    n = min(n, size(trainPool.X_alpha,1));
    idx = randperm(size(trainPool.X_alpha,1), n);
    sub = struct();
    sub.X_alpha = trainPool.X_alpha(idx,:);
    sub.y_alpha = trainPool.y_alpha(idx,:);
    sub.X_theta = trainPool.X_theta(idx,:);
    sub.y_theta = trainPool.y_theta(idx,:);
end

function xh = convexHullX(x, y)
    k = convhull(x, y);
    xh = x(k);
end

function yh = convexHullY(x, y)
    k = convhull(x, y);
    yh = y(k);
end

function u = saturateVoltage(u, umax)
    u = max(-umax, min(umax, u));
end

function [theta_dot_next, alpha_dot_next, theta_next, alpha_next, theta_ddot, alpha_ddot] = ...
    furutaDynamicsVoltageQuanser(theta, alpha, theta_dot, alpha_dot, Vm, dt, p)

    tau = p.Kt_load * (Vm - p.Ke_load * theta_dot);

    l = p.lp;
    m = p.mp;
    r = p.lr;
    Jr = p.Jr;
    Jp = p.Jp;
    dr = p.dr;
    dp = p.dp;
    g  = p.g;

    s = sin(alpha);
    c = cos(alpha);

    D11 = Jr + m * r^2 + m * l^2 * s^2;
    D12 = -m * r * l * c;
    D21 = D12;
    D22 = Jp + m * l^2;

    H1 = m * l^2 * theta_dot * alpha_dot * s * c + m * r * l * alpha_dot^2 * s + dr * theta_dot;
    H2 = -m * l^2 * theta_dot^2 * s * c + dp * alpha_dot - m * g * l * s;

    Dmat = [D11, D12; D21, D22];
    rhs  = [tau - H1; -H2];
    qdd  = Dmat \ rhs;

    theta_ddot = qdd(1);
    alpha_ddot = qdd(2);

    theta_dot_next = theta_dot + dt * theta_ddot;
    alpha_dot_next = alpha_dot + dt * alpha_ddot;

    theta_next = theta + dt * theta_dot_next;
    alpha_next = wrapToPi(alpha + dt * alpha_dot_next);
end

function y = wrapToPi(x)
    y = mod(x + pi, 2*pi) - pi;
end

function r = localRms(x)
    r = sqrt(mean(x(:).^2));
end

function out = ternary(cond, a, b)
    if cond
        out = a;
    else
        out = b;
    end
end
