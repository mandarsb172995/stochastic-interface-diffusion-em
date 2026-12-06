import numpy as np
import matplotlib.pyplot as plt


def simulate_interface_diffusion(
    N_paths: int,
    dt: float,
    T_final: float = 2.0,
    x0: float = 0.25,
    D1: float = 0.2,
    D2: float = 1.0,
    mode: str = "skew",
    seed: int = 42,
):
    """
    Simulate 1D Fickian diffusion across a discontinuous interface at x = 0.5:
        du/dt = d/dx ( D(x) du/dx ),   D(x) = D1 for x < 0.5, D2 for x > 0.5,
    with reflecting Neumann boundaries at x = 0 and x = 1.

    Modes:
      - 'naive': standard Euler-Maruyama (violates flux continuity; converges to
                 non-uniform Ito stationary density proportional to 1 / D(x)).
      - 'skew':  interface-corrected Euler-Maruyama with skew-Brownian transmission
                 probability alpha = sqrt(D2) / (sqrt(D1) + sqrt(D2)) upon crossing
                 x = 0.5 (Bokil, Gibson et al., JCAM, 2020), preserving flux continuity
                 and the exact uniform stationary density u_stat(x) = 1.
    """
    rng = np.random.default_rng(seed)
    Nt = int(round(T_final / dt))
    X = np.full(N_paths, x0, dtype=np.float64)
    s1, s2 = np.sqrt(D1), np.sqrt(D2)
    alpha = s2 / (s1 + s2)  # Skew-Brownian transmission probability into x > 0.5

    for _ in range(Nt):
        D_curr = np.where(X < 0.5, D1, D2)
        dW = np.sqrt(dt) * rng.standard_normal(N_paths)
        X_trial = X + np.sqrt(2.0 * D_curr) * dW

        if mode == "skew":
            crossed = ((X < 0.5) & (X_trial >= 0.5)) | ((X > 0.5) & (X_trial <= 0.5))
            n_cross = int(np.sum(crossed))
            if n_cross > 0:
                idx = np.where(crossed)[0]
                dist_to_if = np.abs(0.5 - X[idx])
                step_len = np.abs(X_trial[idx] - X[idx])
                rem_frac = np.clip(1.0 - dist_to_if / np.maximum(step_len, 1e-15), 0.0, 1.0)
                go_right = rng.random(n_cross) < alpha
                D_new = np.where(go_right, D2, D1)
                sign_dir = np.where(go_right, 1.0, -1.0)
                X_trial[idx] = 0.5 + sign_dir * np.sqrt(
                    2.0 * D_new * rem_frac * dt
                ) * np.abs(rng.standard_normal(n_cross))

        # Reflecting boundaries at x = 0 and x = 1
        X = np.where(X_trial < 0.0, -X_trial, X_trial)
        X = np.where(X > 1.0, 2.0 - X, X)

    return X


def main():
    D1, D2 = 0.2, 1.0
    T_final = 2.0

    # 1. Interface Flux & Stationary Mean Verification (Exact Fickian E[X] = 0.500000)
    print("=== 1. Interface Flux & Stationary Mean Verification (Exact E[X] = 0.5) ===")
    dts = [0.02, 0.01, 0.005, 0.0025]
    skew_means, naive_means = [], []
    for dt in dts:
        Xs = simulate_interface_diffusion(200_000, dt, T_final=T_final, D1=D1, D2=D2, mode="skew")
        Xn = simulate_interface_diffusion(200_000, dt, T_final=T_final, D1=D1, D2=D2, mode="naive")
        skew_means.append(np.mean(Xs))
        naive_means.append(np.mean(Xn))
        print(
            f"dt = {dt:.4f} | Skew-EM Mean = {skew_means[-1]:.5f} (Err = {abs(skew_means[-1] - 0.5):.4e}) | "
            f"Naive-EM Mean = {naive_means[-1]:.5f} (Err = {abs(naive_means[-1] - 0.5):.4e})"
        )

    # 2. Monte Carlo O(1/sqrt(N)) Sampling Convergence
    print("\n=== 2. Monte Carlo O(1/sqrt(N)) Sampling Error Decay (dt = 0.0025) ===")
    Ns = [1000, 4000, 16000, 64000, 256000]
    mc_se = []
    for N in Ns:
        Xs = simulate_interface_diffusion(N, 0.0025, T_final=T_final, D1=D1, D2=D2, mode="skew", seed=123)
        se = np.std(Xs, ddof=1) / np.sqrt(N)
        mc_se.append(se)
        print(f"N = {N:7d} | Sample Mean = {np.mean(Xs):.5f} | MC Std Error = {se:.5e}")

    # 3. Stationary Density Comparison (dt = 0.0025, N = 250,000)
    X_skew_hist = simulate_interface_diffusion(250_000, 0.0025, T_final=T_final, D1=D1, D2=D2, mode="skew", seed=7)
    X_naive_hist = simulate_interface_diffusion(250_000, 0.0025, T_final=T_final, D1=D1, D2=D2, mode="naive", seed=7)

    # Generate 3-panel verification figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    # Panel 1: Stationary Density Histogram across Discontinuous Interface x = 0.5
    bins = np.linspace(0.0, 1.0, 51)
    axes[0].hist(X_skew_hist, bins=bins, density=True, alpha=0.65, color="teal", label="Skew-EM (Flux-Conserving)")
    axes[0].hist(X_naive_hist, bins=bins, density=True, alpha=0.45, color="coral", label="Naive EM (Ito Jump)")
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.3, label="Exact Fickian Density $u(x)=1$")
    axes[0].axvline(0.5, color="gray", linestyle=":", linewidth=1.3, label="Interface $x=0.5$")
    axes[0].set_xlabel("Position $x$")
    axes[0].set_ylabel("Stationary Density $u(x)$")
    axes[0].set_title("Stationary Density Across Interface")
    axes[0].set_ylim(0, 2.2)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Stationary Mean Bias vs Step Size dt
    axes[1].semilogx(dts, skew_means, "o-", color="teal", label="Skew-EM $\\mathbb{E}[X_T]$")
    axes[1].semilogx(dts, naive_means, "s-", color="coral", label="Naive EM $\\mathbb{E}[X_T]$")
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1.3, label="Exact Stationary Mean $0.5$")
    axes[1].set_xlabel("Time Step $\\Delta t$")
    axes[1].set_ylabel("Ensemble Mean $\\mathbb{E}[X_T]$")
    axes[1].set_title("Interface Flux Bias Elimination")
    axes[1].set_ylim(0.25, 0.60)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, which="both", linestyle=":", alpha=0.5)

    # Panel 3: Monte Carlo O(1/sqrt(N)) Decay
    axes[2].loglog(Ns, mc_se, "o-", color="navy", label="Empirical MC Std Error")
    ref_mc = [mc_se[0] * np.sqrt(Ns[0] / n) for n in Ns]
    axes[2].loglog(Ns, ref_mc, "--", color="gray", label="$O(1/\\sqrt{N})$ Reference")
    axes[2].set_xlabel("Number of Trajectories $N$")
    axes[2].set_ylabel("Standard Error $\\sigma / \\sqrt{N}$")
    axes[2].set_title("Monte Carlo Sampling Convergence")
    axes[2].legend(fontsize=8.5)
    axes[2].grid(True, which="both", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig("interface_diffusion_verification.png", dpi=200)
    print("\nSaved verification figure to interface_diffusion_verification.png")


if __name__ == "__main__":
    main()
