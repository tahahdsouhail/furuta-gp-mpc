%% Furuta GP-MPC on corrected Quanser plant (patched internal input normalization)
% Key patch versus previous version:
%   alpha_ddot = f_alpha(x) + b_alpha(x) * V_m
% We define ubar = b_alpha(x) * V_m so that:
%   alpha_ddot + kappa_alpha(x) = ubar
% Then GP_alpha learns kappa_alpha(x) = ubar - alpha_ddot
% and the controller computes ubar_cmd = v + r + kappa_hat,
% followed by V_m = ubar_cmd / b_alpha(x).
%
% This usually fixes the major failure mode where GP_alpha was trained on
% the wrong target scale.

clear; clc; close all;
rng(42);

fprintf('\n============================================================\n');
fprintf(' Furuta GP-MPC on corrected Quanser plant (ubar patch)\n');
fprintf('============================================================\n');
fprintf('Start time: %s\n\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));

%% ==================== 1) SETTINGS ====================
cfg = struct();
cfg.fast_demo = true;

cfg.dt_train = 0.010;
cfg.T_train_trial = 16.0;
cfg.max_train_trials = 80;

cfg.dt_ctrl = 0.020;

if cfg.fast_demo
    cfg.T_single = 8.0;
    cfg.n_multi = 3;
    cfg.train_target = 400;
    cfg.hyperopt_subset = 180;
    cfg.gp_support = 90;
    cfg.max_gp_iters = 28;
    cfg.mpc_replan_every = 2;
else
    cfg.T_single = 20.0;
    cfg.n_multi = 5;
    cfg.train_target = 800;
    cfg.hyperopt_subset = 260;
    cfg.gp_support = 120;
    cfg.max_gp_iters = 40;
    cfg.mpc_replan_every = 1;
end

cfg.train_split = 0.80;
cfg.u_sat = 5.0;
cfg.validation_plots = true;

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
ctrl.nu = 10;
ctrl.beta = 3.0;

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

%% ==================== 2) PLANT ====================
params = getQuanserParams();
fprintf('[2/9] Corrected Quanser parameters loaded.\n');
disp(params);

%% ==================== 3) REFERENCES ====================
refSet = buildReferenceSet(cfg.T_single, cfg.dt_ctrl);
fprintf('[3/9] Reference trajectories prepared.\n');
fprintf('  single-run samples  = %d\n\n', numel(refSet.t));

%% ==================== 4) TRAINING DATA ====================
fprintf('[4/9] Collecting paper-style open-loop training data...\n');
trainPool = collectTrainingDataUbar(params, cfg);
fprintf('  training pool size  = %d samples\n\n', size(trainPool.X_alpha,1));

%% ==================== 5) GP FITTING ====================
fprintf('[5/9] Splitting data and fitting GP models...\n');
[dataAlpha, dataTheta] = buildTrainValSets(trainPool, cfg);

gpAlpha = fitGpModel(dataAlpha.X_train, dataAlpha.y_train, cfg, 'GP_alpha');
gpTheta = fitGpModel(dataTheta.X_train, dataTheta.y_train, cfg, 'GP_theta');

fprintf('  GP_alpha support    = %d\n', size(gpAlpha.Xs,1));
fprintf('  GP_theta support    = %d\n', size(gpTheta.Xs,1));
fprintf('  GP_alpha nlml       = %.6f\n', gpAlpha.nlml);
fprintf('  GP_theta nlml       = %.6f\n\n', gpTheta.nlml);

%% ==================== 6) GP VALIDATION ====================
fprintf('[6/9] Validating learned GP models on held-out data...\n');
valAlpha = evaluateGpDataset(gpAlpha, dataAlpha.X_val, dataAlpha.y_val);
valTheta = evaluateGpDataset(gpTheta, dataTheta.X_val, dataTheta.y_val);

fprintf('  GP_alpha RMSE       = %.6f\n', valAlpha.rmse);
fprintf('  GP_alpha MAE        = %.6f\n', valAlpha.mae);
fprintf('  GP_theta RMSE       = %.6f\n', valTheta.rmse);
fprintf('  GP_theta MAE        = %.6f\n\n', valTheta.mae);

if cfg.validation_plots
    plotValidationFigures(valAlpha, valTheta);
end

%% ==================== 7) ROBUST MATRICES ====================
fprintf('[7/9] Building robust-control matrices...\n');
robust = buildRobustMatrices(ctrl);
fprintf('  lambda1             = %.6f\n', robust.lambda1);
fprintf('  lambda2             = %.6f\n\n', robust.lambda2);

%% ==================== 8) SINGLE RUNS ====================
fprintf('[8/9] Running single-run GP-MPC studies...\n');

optsRun = struct();
optsRun.replan_every = cfg.mpc_replan_every;
optsRun.tag = 'single-composite';
singleComposite = runClosedLoopGpMpcUbar(params, ctrl, robust, gpAlpha, gpTheta, refSet.composite, cfg, optsRun);

optsRun.tag = 'single-square';
singleSquare = runClosedLoopGpMpcUbar(params, ctrl, robust, gpAlpha, gpTheta, refSet.square, cfg, optsRun);

plotSingleRunFigures(singleComposite, singleSquare, refSet);
fprintf('  single-run composite RMSE theta = %.6f rad\n', localRms(singleComposite.e_theta));
fprintf('  single-run composite RMSE alpha = %.6f rad\n', localRms(singleComposite.e_alpha));
fprintf('  single-run square    RMSE theta = %.6f rad\n', localRms(singleSquare.e_theta));
fprintf('  single-run square    RMSE alpha = %.6f rad\n\n', localRms(singleSquare.e_alpha));

%% ==================== 9) MULTI RUNS ====================
fprintf('[9/9] Running multi-run statistics...\n');
multiComposite = runMultiRunStudyUbar(params, ctrl, robust, gpAlpha, gpTheta, refSet.composite, cfg, 'composite');
multiSquare    = runMultiRunStudyUbar(params, ctrl, robust, gpAlpha, gpTheta, refSet.square, cfg, 'square');

plotMultiRunFigures(multiComposite, multiSquare, refSet);

save('furuta_gpmpc_quanser_ubar_patch_results.mat', ...
     'params','cfg','ctrl','gpAlpha','gpTheta','dataAlpha','dataTheta', ...
     'valAlpha','valTheta','singleComposite','singleSquare','multiComposite','multiSquare');

fprintf('\nSaved results to furuta_gpmpc_quanser_ubar_patch_results.mat\n');
fprintf('All done.\n');

%% ========================================================================
%% FUNCTIONS
%% ========================================================================

function params = getQuanserParams()
    params = struct();
    params.Rm    = 2.6;
    params.kt    = 0.00767;
    params.km    = 0.00767;
    params.Kg    = 70;
    params.eta_g = 0.90;
    params.eta_m = 0.69;
    params.g     = 9.81;

    params.lr = 0.2159;
    params.Jr = 9.98291e-4;

    params.mp = 0.127;
    params.Lp = 0.33655;
    params.lp = 0.155575;
    params.Jp = 1.19873e-3;

    params.dr = 0.015;
    params.dp = 0.0024;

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

function trainPool = collectTrainingDataUbar(params, cfg)
    X_alpha_all = [];
    y_alpha_all = [];
    X_theta_all = [];
    y_theta_all = [];

    trial = 0;
    while size(X_alpha_all,1) < cfg.train_target && trial < cfg.max_train_trials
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

        Vm = zeros(1,N-1);
        ubar = zeros(1,N-1);
        theta_dd = zeros(1,N-1);
        alpha_dd = zeros(1,N-1);

        for k = 1:N-1
            if abs(alpha(k)) <= pi/3
                vk = 3.0 * sin(8.0 * t(k)) + 1.5 * sin(40.0 * t(k));
            else
                vk = 0.0;
            end
            vk = saturateVoltage(vk, 5.0);
            Vm(k) = vk;

            gainA = alphaVoltageGain(theta(k), alpha(k), params);
            ubar(k) = gainA * vk;

            [theta_dot(k+1), alpha_dot(k+1), theta(k+1), alpha(k+1), theta_dd(k), alpha_dd(k)] = ...
                furutaDynamicsVoltageQuanser(theta(k), alpha(k), theta_dot(k), alpha_dot(k), vk, cfg.dt_train, params);
        end

        mask = abs(alpha(1:end-1)) <= pi/3;

        X_alpha = [theta(1:end-1)', theta_dot(1:end-1)', alpha(1:end-1)', alpha_dot(1:end-1)'];
        y_alpha = ubar(:) - alpha_dd(:);

        X_theta = [theta(1:end-1)', theta_dot(1:end-1)', alpha(1:end-1)', alpha_dot(1:end-1)', ubar(:)];
        y_theta = theta_dd(:);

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

        fprintf('    -> cumulative valid samples: %d / %d\n', size(X_alpha_all,1), cfg.train_target);
    end

    nKeep = min(cfg.train_target, size(X_alpha_all,1));
    idx = randperm(size(X_alpha_all,1), nKeep);

    trainPool = struct();
    trainPool.X_alpha = X_alpha_all(idx,:);
    trainPool.y_alpha = y_alpha_all(idx,:);
    trainPool.X_theta = X_theta_all(idx,:);
    trainPool.y_theta = y_theta_all(idx,:);
end

function gain = alphaVoltageGain(theta, alpha, p) %#ok<INUSD>
    l = p.lp; m = p.mp; r = p.lr; Jr = p.Jr; Jp = p.Jp;
    s = sin(alpha); c = cos(alpha);

    D11 = Jr + m*r^2 + m*l^2*s^2;
    D12 = -m*r*l*c;
    D22 = Jp + m*l^2;
    detD = D11*D22 - D12^2;

    gain = (-D12 / detD) * p.Kt_load;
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

    dataAlpha = struct('X_train', trainPool.X_alpha(trA,:), 'y_train', trainPool.y_alpha(trA,:), ...
                       'X_val', trainPool.X_alpha(vaA,:),   'y_val', trainPool.y_alpha(vaA,:));
    dataTheta = struct('X_train', trainPool.X_theta(trT,:), 'y_train', trainPool.y_theta(trT,:), ...
                       'X_val', trainPool.X_theta(vaT,:),   'y_val', trainPool.y_theta(vaT,:));
end

function gp = fitGpModel(X, y, cfg, modelName)
    fprintf('  fitting %s with %d samples and %d features...\n', modelName, size(X,1), size(X,2));

    [Xn, muX, sigX] = normalizeMatrix(X);
    [yn, muy, sigy] = normalizeVector(y);

    nHyper = min(cfg.hyperopt_subset, size(Xn,1));
    idxHyper = selectSupportIndices(Xn, nHyper, 1);
    Xh = Xn(idxHyper,:);
    yh = yn(idxHyper);

    fprintf('    hyperopt subset = %d samples\n', size(Xh,1));

    d = size(Xn,2);
    theta0 = [0; zeros(d,1); log(0.1)];

    opt = optimoptions('fminunc', ...
        'Algorithm', 'trust-region', ...
        'SpecifyObjectiveGradient', true, ...
        'Display', 'iter', ...
        'MaxIterations', cfg.max_gp_iters, ...
        'OptimalityTolerance', 1e-4);

    [thetaOpt, fval] = fminunc(@(th) gpNegLogLikArdSe(th, Xh, yh), theta0, opt);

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
        rem = setdiff((1:n)', idx, 'stable');
        idx = [idx; rem(1:(m-numel(idx)))];
    end
end

function [val, grad] = gpNegLogLikArdSe(theta, X, y)
    [K, L, alpha, Ksig] = gpPrecompute(X, y, theta); %#ok<ASGLU>

    n = size(X,1);
    val = 0.5*(y' * alpha) + sum(log(diag(L))) + 0.5*n*log(2*pi);

    invK = L' \ (L \ eye(n));
    W = invK - alpha * alpha';

    sf2 = exp(2*theta(1));
    ell = exp(theta(2:end-1));
    sn2 = exp(2*theta(end)); %#ok<NASGU>

    d = size(X,2);
    grad = zeros(size(theta));

    dK = 2 * Ksig;
    grad(1) = 0.5 * sum(sum(W .* dK));

    for j = 1:d
        Dj = bsxfun(@minus, X(:,j), X(:,j)').^2 / (ell(j)^2);
        dK = Ksig .* Dj;
        grad(1+j) = 0.5 * sum(sum(W .* dK));
    end

    dK = 2 * exp(2*theta(end)) * eye(n);
    grad(end) = 0.5 * sum(sum(W .* dK));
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
        [L, p] = chol(K + jitter*eye(size(K,1)), 'lower');
        if p == 0
            ok = true;
            break;
        end
        jitter = 10 * jitter;
    end
    if ~ok
        error('Cholesky failed.');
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
        [mu(i), varp(i)] = gpPredictSingle(gp, X(i,:), false); %#ok<AGROW>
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

    xn = (x(:)' - gp.muX) ./ gp.sigX;

    sf2 = exp(2 * gp.theta(1));
    ell = exp(gp.theta(2:end-1));

    k = gpKernelArdSe(gp.Xs, xn, sf2, ell);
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
    grad_n = (dk_dx' * gp.alpha)';
    grad = gp.sigy * (grad_n ./ gp.sigX);
end

function robust = buildRobustMatrices(ctrl)
    kp = ctrl.kp; kd = ctrl.kd; epsv = ctrl.epsilon;
    A = [0 1; -kp/epsv^2, -kd/epsv];
    [V, D] = eig(A);

    lambda1 = real(D(1,1));
    lambda2 = real(D(2,2));

    P_alpha = diag([-1/(2*lambda1), -1/(2*lambda2)]);
    P = (V' \ P_alpha) / V;
    P = (P + P') / 2;

    robust = struct();
    robust.P = P;
    robust.B = [0; 1];
    robust.lambda1 = lambda1;
    robust.lambda2 = lambda2;
end

function run = runClosedLoopGpMpcUbar(params, ctrl, robust, gpAlpha, gpTheta, ref, cfg, optsRun)
    dt = cfg.dt_ctrl;
    N = numel(ref.t);
    H = ctrl.H;

    x = zeros(4, N);
    x(:,1) = [0; 0.10; 0; 0];

    alpha_d = zeros(2, N);
    Vm_hist = zeros(1, N-1);
    ubar_hist = zeros(1, N-1);
    w_hist = zeros(1, N-1);
    sigma_a_hist = zeros(1, N-1);

    alpha_d_state = [0; 0];
    w_plan = zeros(H,1);

    Fm = [1 dt; 0 1];
    Gm = [0; dt];

    lb = [-0.5; -10; -10*ones(H,1)];
    ub = [ 0.5;  10;  10*ones(H,1)];

    optsFmin = optimoptions('fmincon', ...
        'Display', 'off', ...
        'Algorithm', 'sqp', ...
        'MaxIterations', ternary(cfg.fast_demo, 20, 40), ...
        'OptimalityTolerance', 1e-3);

    for k = 1:N-1
        if mod(k-1, max(1, floor((N-1)/6))) == 0 || k == N-1
            fprintf('  [%s] step %4d / %4d | theta = %+ .3f | alpha = %+ .3f\n', ...
                    optsRun.tag, k, N-1, x(1,k), x(2,k));
        end

        Hk = min(H, N-k);
        refSeg = struct('theta_d', ref.theta_d(:, k:(k+Hk)));

        if k == 1 || mod(k-1, optsRun.replan_every) == 0
            z0 = [alpha_d_state; w_plan];
            try
                zOpt = fmincon(@(z) mpcCostUbar(z, x(:,k), refSeg, gpAlpha, gpTheta, ctrl, cfg, Hk), ...
                               z0, [], [], [], [], lb, ub, [], optsFmin);
            catch
                zOpt = z0;
            end
            alpha_d_state = zOpt(1:2);
            w_plan = zOpt(3:end);
        end

        alpha_d(:,k) = alpha_d_state;
        w_now = w_plan(1);

        Xa = [x(1,k), x(3,k), x(2,k), x(4,k)];
        [kappa_hat, sig_a] = gpPredictSingle(gpAlpha, Xa, false);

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

        ubar_cmd = kappa_hat + v + r;

        gainA = alphaVoltageGain(x(1,k), x(2,k), params);
        gainA = sign(gainA) * max(abs(gainA), 1e-3);
        Vm = saturateVoltage(ubar_cmd / gainA, cfg.u_sat);
        ubar_applied = gainA * Vm;

        Vm_hist(k) = Vm;
        ubar_hist(k) = ubar_applied;
        w_hist(k) = w_now;
        sigma_a_hist(k) = sqrt(max(sig_a, 0));

        [theta_dot_next, alpha_dot_next, theta_next, alpha_next] = ...
            furutaDynamicsVoltageQuanser(x(1,k), x(2,k), x(3,k), x(4,k), Vm, dt, params);

        x(:,k+1) = [theta_next; alpha_next; theta_dot_next; alpha_dot_next];

        alpha_d_state = Fm * alpha_d_state + Gm * w_now;
        w_plan = [w_plan(2:end); w_plan(end)];
    end

    alpha_d(:,N) = alpha_d_state;

    run = struct();
    run.t = ref.t;
    run.x = x;
    run.alpha_d = alpha_d;
    run.Vm = Vm_hist;
    run.ubar = ubar_hist;
    run.w = w_hist;
    run.sigma_alpha = sigma_a_hist;
    run.e_theta = x(1,:) - ref.theta_d(1,:);
    run.e_alpha = wrapToPi(x(2,:) - alpha_d(1,:));
    run.ref = ref;
end

function J = mpcCostUbar(z, xk, refSeg, gpAlpha, gpTheta, ctrl, cfg, Hk)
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
        [kappa_hat, sig_a] = gpPredictSingle(gpAlpha, Xa, false);

        ubar_pred = kappa_hat + w(i);

        Xt = [theta_mu(1), theta_mu(2), alpha_d(1), alpha_d(2), ubar_pred];
        [mu_th, sig_th, grad_th] = gpPredictSingle(gpTheta, Xt, true);

        theta_next = Fm * theta_mu + Gm * mu_th;

        Acl = Fm;
        Acl(:,1) = Acl(:,1) + Gm * grad_th(1);
        Acl(:,2) = Acl(:,2) + Gm * grad_th(2);

        Sigma = Acl * Sigma * Acl' + Gm * sig_th * Gm';
        Sigma = (Sigma + Sigma') / 2;

        e = theta_next - refSeg.theta_d(:,i+1);
        J = J + e' * ctrl.Q1 * e + trace(ctrl.Q1 * Sigma) + ctrl.R * (w(i)^2);

        if i == 1
            J = J + ctrl.nu * sqrt(max(sig_a, 1e-9));
        end

        alpha_d = Fm * alpha_d + Gm * w(i);
        theta_mu = theta_next;
    end

    eT = theta_mu - refSeg.theta_d(:,Hk+1);
    J = J + eT' * ctrl.Q3 * eT + trace(ctrl.Q3 * Sigma);

    if ~isfinite(J)
        J = 1e12;
    end
end

function multi = runMultiRunStudyUbar(params, ctrl, robust, gpAlpha, gpTheta, ref, cfg, tag)
    fprintf('  multi-run study: %s | runs = %d\n', tag, cfg.n_multi);

    N = numel(ref.t);
    e_theta_all = zeros(cfg.n_multi, N);
    e_alpha_all = zeros(cfg.n_multi, N);

    for r = 1:cfg.n_multi
        fprintf('    run %d / %d\n', r, cfg.n_multi);
        optsRun = struct();
        optsRun.replan_every = cfg.mpc_replan_every;
        optsRun.tag = sprintf('%s-%d', tag, r);

        run = runClosedLoopGpMpcUbar(params, ctrl, robust, gpAlpha, gpTheta, ref, cfg, optsRun);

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

function plotValidationFigures(valAlpha, valTheta)
    figure('Name','GP validation','Position',[80 80 1100 800]);

    subplot(2,2,1);
    plot(valAlpha.y, valAlpha.mu, '.');
    grid on; xlabel('true'); ylabel('pred');
    title(sprintf('GP_alpha val, RMSE = %.4f', valAlpha.rmse));

    subplot(2,2,2);
    plot(valTheta.y, valTheta.mu, '.');
    grid on; xlabel('true'); ylabel('pred');
    title(sprintf('GP_theta val, RMSE = %.4f', valTheta.rmse));

    subplot(2,2,3);
    plot(valAlpha.y - valAlpha.mu, 'LineWidth', 1);
    grid on; xlabel('sample'); ylabel('error');
    title('GP_alpha residuals');

    subplot(2,2,4);
    plot(valTheta.y - valTheta.mu, 'LineWidth', 1);
    grid on; xlabel('sample'); ylabel('error');
    title('GP_theta residuals');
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
    grid on; xlabel('Time (s)'); ylabel('e_theta (rad)'); title('Composite: tracking error');

    subplot(2,3,4);
    plot(t, singleComposite.e_alpha, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('e_alpha (rad)'); title('Composite: balance error');

    subplot(2,3,5);
    plot(t(1:end-1), singleComposite.Vm, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('V_m (V)'); title('Composite: control voltage');

    subplot(2,3,6);
    plot(t(1:end-1), singleComposite.w, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('w'); title('Composite: MPC solution');

    saveas(gcf, 'Fig6_style_single_composite_ubar.png');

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
    grid on; xlabel('Time (s)'); ylabel('e_theta (rad)'); title('Square: tracking error');

    subplot(2,3,4);
    plot(t, singleSquare.e_alpha, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('e_alpha (rad)'); title('Square: balance error');

    subplot(2,3,5);
    plot(t(1:end-1), singleSquare.Vm, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('V_m (V)'); title('Square: control voltage');

    subplot(2,3,6);
    plot(t(1:end-1), singleSquare.w, 'LineWidth', 1.2);
    grid on; xlabel('Time (s)'); ylabel('w'); title('Square: MPC solution');

    saveas(gcf, 'Fig6_style_single_square_ubar.png');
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

    saveas(gcf, 'Fig7_style_multi_runs_ubar.png');
end

function fillBand(t, mu, sigma)
    X = [t, fliplr(t)];
    Y = [mu + sigma, fliplr(mu - sigma)];
    fill(X, Y, [0.85 0.85 1.0], 'EdgeColor', 'none'); hold on;
    plot(t, mu, 'b-', 'LineWidth', 1.5);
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

    D11 = Jr + m*r^2 + m*l^2*s^2;
    D12 = -m*r*l*c;
    D21 = D12;
    D22 = Jp + m*l^2;

    H1 = m*l^2*theta_dot*alpha_dot*s*c + m*r*l*alpha_dot^2*s + dr*theta_dot;
    H2 = -m*l^2*theta_dot^2*s*c + dp*alpha_dot - m*g*l*s;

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
