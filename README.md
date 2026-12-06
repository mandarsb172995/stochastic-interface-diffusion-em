# Stochastic Diffusion Across Discontinuous Interfaces (Euler–Maruyama)

Numerical verification of interface-corrected **Euler–Maruyama** schemes for 1D Fickian diffusion across a discontinuous diffusivity interface at $x = 0.5$ on $\Omega = [0, 1]$ with reflecting Neumann boundary conditions.

Both **Python (`NumPy` / `Matplotlib`)** and **MATLAB / GNU Octave** implementations are provided to demonstrate and verify two fundamental analytical properties of stochastic interface discretizations:

1. **Interface Flux Continuity & Bias Elimination:** Demonstrating why standard (naive) Euler–Maruyama converges to a spurious Itô jump density ($u(x) \propto 1/D(x)$), whereas skew-Brownian interface reflection/transmission preserves continuous flux $D_1 u_x(0.5^-) = D_2 u_x(0.5^+)$ and recovers the exact uniform stationary invariant density $u_{\text{stat}}(x) = 1$.

2. **Monte Carlo Sampling Convergence:** Empirical $O(1/\sqrt{N})$ standard error decay across $N \in [10^3, 2.56 \times 10^5]$ stochastic trajectories.

## Key Mathematical Definitions & Concepts

* **Stochastic Diffusion:** A continuous-time Markov process $X_t$ driven by Brownian motion (Wiener process $W_t$) whose macroscopic probability density $u(x,t)$ evolves according to a second-order parabolic partial differential equation (the Fokker–Planck or Fickian diffusion equation). It models random particle transport driven by thermal fluctuations or heterogeneous medium dispersion.

* **Discontinuous Interface:** An internal boundary $x = x^*$ (here $x^* = 0.5$) separating two distinct physical media or layers where material parameters—such as the diffusion coefficient $D(x)$, permeability, or dielectric permittivity—undergo a finite jump discontinuity ($D(x^{*-}) \neq D(x^{*+})$).

* **Flux Continuity (Fickian Transmission Condition):** The physical conservation law requiring that the probability current $J(x,t) = -D(x)\frac{\partial u}{\partial x}$ remains continuous across the interface ($D_1 u_x(0.5^-) = D_2 u_x(0.5^+)$) alongside continuity of concentration ($u(0.5^-, t) = u(0.5^+, t)$), ensuring no mass is artificially created or destroyed at $x = 0.5$.

* **Skew Brownian Motion:** A generalized one-dimensional diffusion process that behaves like standard Brownian motion away from an interface $x^*$ but exhibits asymmetric reflection/transmission probabilities ($\alpha$ vs. $1-\alpha$) whenever it hits $x^*$, governed by the symmetric local time $L_t^{x^*}(X)$. It provides the exact probabilistic representation of divergence-form PDEs with discontinuous coefficients.

* **Euler–Maruyama Method:** The foundational explicit time-stepping discretization for stochastic differential equations (analogous to the forward Euler method for ODEs), advancing trajectories over step size $\Delta t$ via Gaussian increments $\Delta W_n \sim \mathcal{N}(0, \Delta t)$. Standard Euler–Maruyama fails near discontinuous interfaces because it ignores local-time transmission, requiring an explicit skew-reflection correction upon interface crossings.

## Mathematical Formulation

Consider 1D Fickian diffusion with piecewise-constant diffusivity $D(x)$ jumping across a sharp interface at $x = 0.5$:

$$
\frac{\partial u}{\partial t} = \frac{\partial}{\partial x}\!\left(D(x)\frac{\partial u}{\partial x}\right), \qquad D(x) = \begin{cases} D_1 = 0.2, & x \in [0, 0.5), \\ D_2 = 1.0, & x \in (0.5, 1], \end{cases}
$$

subject to zero-flux reflecting boundaries $\frac{\partial u}{\partial x}(0, t) = \frac{\partial u}{\partial x}(1, t) = 0$ and physical interface transmission conditions:

$$
u(0.5^-, t) = u(0.5^+, t), \qquad D_1 \frac{\partial u}{\partial x}(0.5^-, t) = D_2 \frac{\partial u}{\partial x}(0.5^+, t).
$$

The exact probabilistic representation of this divergence-form PDE is **Skew Brownian Motion** governed by the stochastic differential equation with local time:

$$
dX_t = \sqrt{2 D(X_t)}\,dW_t + \frac{\sqrt{D_2} - \sqrt{D_1}}{\sqrt{D_2} + \sqrt{D_1}}\,dL_t^{0.5}(X),
$$

where $L_t^{0.5}(X)$ denotes the symmetric local time of the process at the interface $x = 0.5$. In discrete time, whenever an Euler–Maruyama trial step crosses $x = 0.5$, the particle is transmitted into $(0.5, 1]$ with probability

$$
\alpha = \frac{\sqrt{D_2}}{\sqrt{D_1} + \sqrt{D_2}} \approx 0.69098
$$

and reflected into $[0, 0.5)$ with probability $1 - \alpha \approx 0.30902$, rescaled by the remaining step diffusivity $\sqrt{2 D_{\text{new}} \Delta t_{\text{rem}}}$.

## Numerical Verification Results

### 1. Interface Flux & Stationary Mean Convergence ($T = 2.0$, $N = 200{,}000$, Exact $\mathbb{E}[X_\infty] = 0.5$)

Starting all trajectories at $X_0 = 0.25$ and integrating to $T = 2.0$ confirms that the skew-corrected Euler–Maruyama scheme eliminates the $O(1)$ interface bias of the naive discretization:

| Time Step ($\Delta t$) | Skew-EM Mean | Skew-EM Error | Naive EM Mean | Naive EM Bias | 
| ----- | ----- | ----- | ----- | ----- | 
| 0.0200 | 0.49816 | $1.8387 \times 10^{-3}$ | 0.32880 | $1.7120 \times 10^{-1}$ | 
| 0.0100 | 0.49782 | $2.1782 \times 10^{-3}$ | 0.32802 | $1.7198 \times 10^{-1}$ | 
| 0.0050 | 0.49948 | $5.1595 \times 10^{-4}$ | 0.32941 | $1.7059 \times 10^{-1}$ | 
| 0.0025 | 0.49840 | $1.5967 \times 10^{-3}$ | 0.32934 | $1.7066 \times 10^{-1}$ | 

### 2. Monte Carlo $O(1/\sqrt{N})$ Sampling Error Decay ($\Delta t = 0.0025$, $T = 2.0$)

Quadrupling the ensemble size $N$ halves the Monte Carlo standard error $\sigma / \sqrt{N}$, matching the theoretical $O(1/\sqrt{N})$ convergence rate:

| Trajectories ($N$) | Sample Mean | Monte Carlo Standard Error ($\sigma / \sqrt{N}$) | Decay Ratio (vs. $4\times$ fewer paths) | 
| ----- | ----- | ----- | ----- | 
| 1,000 | 0.49893 | $9.06138 \times 10^{-3}$ | — | 
| 4,000 | 0.49466 | $4.57561 \times 10^{-3}$ | **1.980** | 
| 16,000 | 0.49844 | $2.27066 \times 10^{-3}$ | **2.015** | 
| 64,000 | 0.49941 | $1.13518 \times 10^{-3}$ | **2.000** | 
| 256,000 | 0.49811 | $5.68901 \times 10^{-4}$ | **1.995** | 

![Verification Plots](interface_diffusion_verification.png)

## Repository Structure & Execution

* `interface_diffusion_em.py` — Standalone Python solver and plotting script (`NumPy`, `Matplotlib`).

* `interface_diffusion_em.m` — Equivalent MATLAB and GNU Octave implementation.

* `interface_diffusion_verification.png` — Three-panel diagnostic figure showing stationary density across $x = 0.5$, interface bias elimination, and $O(1/\sqrt{N})$ convergence.

### Running in Python

```bash
pip install numpy matplotlib
python interface_diffusion_em.py
```

### Running in MATLAB or GNU Octave

```matlab
run('interface_diffusion_em.m')
```

## References

 1. **Bokil, V. A., Gibson, N. L., Nguyen, S. L., Thomann, E. A., & Waymire, E. C. (2020).** An Euler–Maruyama method for diffusion equations with discontinuous coefficients and a symmetric interface condition. *Journal of Computational and Applied Mathematics*, 368, 112545.

 2. **Appuhamillage, T., Bokil, V., Thomann, E., Waymire, E., & Wood, B. (2011).** Occupation and local times for skew Brownian motion with applications to dispersion across an interface. *The Annals of Applied Probability*, 21(1), 183–214.

 3. **Lejay, A. (2006).** On the constructions of the skew Brownian motion. *Probability Surveys*, 3, 413–466.

 4. **Harrison, J. M., & Shepp, L. A. (1981).** On skew Brownian motion. *The Annals of Probability*, 9(2), 309–313.

 5. **Ramirez, J. M., Thomann, E. A., Waymire, E. C., Haggerty, R., & Wood, B. (2006).** A generalized Taylor–Aris formula and skew diffusion. *Multiscale Modeling & Simulation*, 5(3), 786–801.

 6. **Kloeden, P. E., & Platen, E. (1992).** *Numerical Solution of Stochastic Differential Equations*. Springer.

 7. **Higham, D. J. (2001).** An algorithmic introduction to numerical simulation of stochastic differential equations. *SIAM Review*, 43(3), 525–546.

 8. **Peszynska, M., & Showalter, R. E. (2007).** Multiscale elliptic-parabolic systems for flow and transport. *Electronic Journal of Differential Equations*, 2007(147), 1–30.

 9. **Lejay, A., & Martinez, M. (2006).** A scheme for simulating one-dimensional diffusion processes with discontinuous coefficients. *The Annals of Applied Probability*, 16(1), 107–139.

10. **Glasserman, P. (2003).** *Monte Carlo Methods in Financial Engineering*. Springer.
