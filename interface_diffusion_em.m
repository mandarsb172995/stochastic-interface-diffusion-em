%% 1D Stochastic Diffusion Across a Discontinuous Interface (Euler-Maruyama)
% Compares standard (naive) Euler-Maruyama against skew-Brownian interface-corrected
% Euler-Maruyama (Bokil, Gibson et al., JCAM, 2020) for Fickian diffusion:
%   du/dt = d/dx ( D(x) du/dx ),   D(x) = D1 for x < 0.5, D2 for x > 0.5,
% with reflecting Neumann boundaries at x = 0 and x = 1.
%
% Compatible with MATLAB and GNU Octave.

clear; clc; close all;

D1 = 0.2;
D2 = 1.0;
T_final = 2.0;

%% 1. Interface Flux & Stationary Mean Verification (Exact Fickian E[X] = 0.5)
fprintf('=== 1. Interface Flux & Stationary Mean Verification (Exact E[X] = 0.5) ===\n');
dts = [0.02, 0.01, 0.005, 0.0025];
skew_means = zeros(size(dts));
naive_means = zeros(size(dts));

for idx = 1:length(dts)
    dt = dts(idx);
    Xs = simulate_interface_diffusion(200000, dt, T_final, 0.25, D1, D2, 'skew', 42);
    Xn = simulate_interface_diffusion(200000, dt, T_final, 0.25, D1, D2, 'naive', 42);
    skew_means(idx) = mean(Xs);
    naive_means(idx) = mean(Xn);
    fprintf('dt = %.4f | Skew-EM Mean = %.5f (Err = %.4e) | Naive-EM Mean = %.5f (Err = %.4e)\n', ...
            dt, skew_means(idx), abs(skew_means(idx) - 0.5), naive_means(idx), abs(naive_means(idx) - 0.5));
end

%% 2. Monte Carlo O(1/sqrt(N)) Sampling Convergence
fprintf('\n=== 2. Monte Carlo O(1/sqrt(N)) Sampling Error Decay (dt = 0.0025) ===\n');
Ns = [1000, 4000, 16000, 64000, 256000];
mc_se = zeros(size(Ns));

for idx = 1:length(Ns)
    N = Ns(idx);
    Xs = simulate_interface_diffusion(N, 0.0025, T_final, 0.25, D1, D2, 'skew', 123);
    mc_se(idx) = std(Xs) / sqrt(N);
    fprintf('N = %7d | Sample Mean = %.5f | MC Std Error = %.5e\n', N, mean(Xs), mc_se(idx));
end

%% 3. Generate 3-Panel Verification Figure
X_skew_hist  = simulate_interface_diffusion(250000, 0.0025, T_final, 0.25, D1, D2, 'skew', 7);
X_naive_hist = simulate_interface_diffusion(250000, 0.0025, T_final, 0.25, D1, D2, 'naive', 7);

fig = figure('Position', [100, 100, 1380, 390], 'Color', 'w');

% Panel 1: Stationary Density Histogram
subplot(1, 3, 1);
edges = linspace(0, 1, 51);
histogram(X_skew_hist, edges, 'Normalization', 'pdf', 'FaceColor', [0 0.5 0.5], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'DisplayName', 'Skew-EM (Flux-Conserving)'); hold on;
histogram(X_naive_hist, edges, 'Normalization', 'pdf', 'FaceColor', [0.9 0.45 0.3], 'FaceAlpha', 0.45, 'EdgeColor', 'none', 'DisplayName', 'Naive EM (Ito Jump)');
yline(1.0, 'k--', 'LineWidth', 1.3, 'DisplayName', 'Exact Fickian Density u(x)=1');
xline(0.5, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', 1.3, 'DisplayName', 'Interface x=0.5');
xlabel('Position x'); ylabel('Stationary Density u(x)');
title('Stationary Density Across Interface');
ylim([0, 2.2]); grid on; legend('Location', 'northeast');

% Panel 2: Stationary Mean Bias vs dt
subplot(1, 3, 2);
semilogx(dts, skew_means, 'o-', 'Color', [0 0.5 0.5], 'LineWidth', 1.5, 'DisplayName', 'Skew-EM E[X_T]'); hold on;
semilogx(dts, naive_means, 's-', 'Color', [0.9 0.45 0.3], 'LineWidth', 1.5, 'DisplayName', 'Naive EM E[X_T]');
yline(0.5, 'k--', 'LineWidth', 1.3, 'DisplayName', 'Exact Stationary Mean 0.5');
xlabel('Time Step \Deltat'); ylabel('Ensemble Mean E[X_T]');
title('Interface Flux Bias Elimination');
ylim([0.25, 0.60]); grid on; legend('Location', 'east');

% Panel 3: Monte Carlo O(1/sqrt(N)) Decay
subplot(1, 3, 3);
loglog(Ns, mc_se, 'o-', 'Color', [0 0 0.5], 'LineWidth', 1.5, 'DisplayName', 'Empirical MC Std Error'); hold on;
ref_mc = mc_se(1) * sqrt(Ns(1) ./ Ns);
loglog(Ns, ref_mc, '--', 'Color', [0.4 0.4 0.4], 'LineWidth', 1.3, 'DisplayName', 'O(1/\sqrt{N}) Reference');
xlabel('Number of Trajectories N'); ylabel('Standard Error \sigma / \sqrt{N}');
title('Monte Carlo Sampling Convergence');
grid on; legend('Location', 'southwest');

print(fig, 'interface_diffusion_verification_matlab.png', '-dpng', '-r200');
fprintf('\nSaved verification figure to interface_diffusion_verification_matlab.png\n');

%% Local SDE Simulator Function
function X = simulate_interface_diffusion(N_paths, dt, T_final, x0, D1, D2, mode, seed)
    rng(seed);
    Nt = round(T_final / dt);
    X = x0 * ones(N_paths, 1);
    s1 = sqrt(D1);
    s2 = sqrt(D2);
    alpha = s2 / (s1 + s2);

    for n = 1:Nt
        D_curr = D1 * (X < 0.5) + D2 * (X >= 0.5);
        dW = sqrt(dt) * randn(N_paths, 1);
        X_trial = X + sqrt(2.0 * D_curr) .* dW;

        if strcmp(mode, 'skew')
            crossed = ((X < 0.5) & (X_trial >= 0.5)) | ((X > 0.5) & (X_trial <= 0.5));
            idx = find(crossed);
            if ~isempty(idx)
                dist_to_if = abs(0.5 - X(idx));
                step_len = abs(X_trial(idx) - X(idx));
                rem_frac = min(max(1.0 - dist_to_if ./ max(step_len, 1e-15), 0.0), 1.0);
                go_right = rand(length(idx), 1) < alpha;
                D_new = D2 * go_right + D1 * (~go_right);
                sign_dir = 1.0 * go_right - 1.0 * (~go_right);
                X_trial(idx) = 0.5 + sign_dir .* sqrt(2.0 * D_new .* rem_frac * dt) .* abs(randn(length(idx), 1));
            end
        end

        % Reflecting boundaries at x = 0 and x = 1
        X = abs(X_trial);
        over = X > 1.0;
        X(over) = 2.0 - X(over);
    end
end
