"""
SMIB as a full DAE — BDF1 + Newton Iteration  (Didactic)
=========================================================
This script is a **teaching example**.  It takes the SMIB Classical model
from ps_smib_classical.py and reformulates it as a semi-explicit index-1 DAE,
then solves it from scratch using BDF1 (Backward Differentiation Formula of
order 1, also called Implicit Euler) with hand-coded Newton iteration.

The same model is solved three ways and the results are compared:

  1. ODE–RK4      — Pe substituted analytically, explicit 4th-order
                    Runge-Kutta (as in ps_smib_classical.py).
  2. DAE–BDF1     — Pe kept as an algebraic variable; BDF1 discretisation
                    solved by Newton iteration at every time step.
  3. Linearised   — exact matrix-exponential solution of the 2×2 A matrix
                    (valid only for small perturbations near equilibrium).

Why keep Pe as an algebraic variable?
--------------------------------------
In higher-order models (3rd order and above) and multi-machine networks
the algebraic constraints (stator currents, network bus voltages, controller
outputs) CANNOT be substituted analytically.  The system is then a genuine
DAE that must be solved with an implicit integrator.  BDF is the industry
standard — used by PSS/E, DIgSILENT PowerFactory, and scipy's
solve_ivp(method='BDF').  This script builds the DAE–BDF1–Newton workflow
from scratch so it can later be applied to more complex models.

DAE Formulation (semi-explicit, index 1)
-----------------------------------------
State vector:  x = [δ, Δω, Pe]ᵀ
               δ and Δω are differential;  Pe is algebraic.

Mass matrix:  M_dae = diag(1, 1, 0)    (0 in the Pe row = algebraic)

Equations:
  dδ/dt  = Δω                                              ...(1)
  dΔω/dt = (ωs / 2H) · (Pm − Pe − D · Δω / ωs)           ...(2)
  0      = Pe − (E′·V / Xs_eff) · sin(δ)                  ...(3)

BDF1 Discretisation  (step  n → n+1, step size h)
---------------------------------------------------
Find x_{n+1} such that  F(x_{n+1}) = 0:

  F₁ = (δ − δₙ)/h − Δω                                    = 0
  F₂ = (Δω − Δωₙ)/h − (ωs/2H)·(Pm − Pe − D·Δω/ωs)        = 0
  F₃ = Pe − (E′V/Xs_eff)·sin(δ)                            = 0

Analytical Jacobian  J = ∂F/∂x_{n+1}  at  x = [δ, Δω, Pe]:

  J = [ 1/h,                        −1,          0        ]
      [ 0,          1/h + D/(2H),    ωs/(2H)              ]
      [ −(E′V/Xs_eff)·cos(δ),        0,          1        ]

Newton iteration  (solves F(x_{n+1}) = 0):
  x⁽⁰⁾   = xₙ                        (initial guess = previous step)
  x⁽ᵏ⁺¹⁾ = x⁽ᵏ⁾ − J(x⁽ᵏ⁾)⁻¹ · F(x⁽ᵏ⁾)
  Stop when ‖F‖₂ < tol = 1e-10

For this well-conditioned index-1 problem Newton converges in 2–4 iterations.

A-stability — why BDF1 tolerates larger step sizes than RK4
-------------------------------------------------------------
The SMIB A matrix (default params, D=2) has eigenvalues
    λ₁ ≈ −0.52 rad/s  (slow electromechanical mode)
    λ₂ ≈ −62.3 rad/s  (fast mode from D/M damping term)

RK4 stability for real eigenvalues:  h · |λ| ≤ 2.785
  → h_max = 2.785 / 62.3 ≈ 0.045 s

BDF1 is A-stable — unconditionally stable for ALL h > 0 in the left
half-plane (at the cost of first-order accuracy).
Figure 4 demonstrates this: at h = 1.2 · h_max the RK4 solution diverges
while BDF1 remains bounded.

Parameters
----------
Same DEFAULT_PARAMS as ps_smib_classical.py (D = 2 → overdamped system).

Usage
-----
  cd python_scripts
  python ps_smib_dae_bdf1.py

Produces
--------
  Console: eigenvalues, RK4 stability limit, Newton iteration counts,
           Jacobian structure, max error DAE vs RK4.
  Figures:
    1. δ(t) and Δω(t): DAE-BDF1 vs ODE-RK4 vs Linearised
    2. Algebraic Pe(t): explicit from DAE vs post-computed from ODE δ(t)
    3. Newton convergence: iterations per step + residual decay
    4. Stability demo: h below and above RK4 stability limit
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm, eigvals

# ── Default parameters (identical to ps_smib_classical.py) ───────────────────
DEFAULT_PARAMS = dict(
    H=5.0,        # inertia constant [s]
    D=2.0,        # damping coefficient [p.u.]
    Xs=0.8,       # total reactance [p.u.]
    E_prime=1.05, # internal voltage behind Xs [p.u.]
    V=1.0,        # infinite bus voltage [p.u.]
    Pm=0.8,       # mechanical power [p.u.]
    f0=50.0,      # nominal frequency [Hz]
)


# ── Model helpers ─────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def inertia_M(H, f0):
    return 2.0 * H / omega_s(f0)


def equilibrium(Pm, E_prime, V, Xs):
    Pmax = E_prime * V / Xs
    if Pm >= Pmax:
        raise ValueError(f"No equilibrium: Pm={Pm:.3f} > Pmax={Pmax:.3f}")
    delta0 = np.arcsin(Pm / Pmax)
    return delta0, np.pi - delta0   # (stable, unstable)


def linearise(p):
    delta0, _ = equilibrium(p['Pm'], p['E_prime'], p['V'], p['Xs'])
    Ks = (p['E_prime'] * p['V'] / p['Xs']) * np.cos(delta0)
    M  = inertia_M(p['H'], p['f0'])
    A  = np.array([[0.0, 1.0], [-Ks / M, -p['D'] / M]])
    return A, delta0, Ks, M


# ── DAE residual and analytical Jacobian ──────────────────────────────────────

def dae_residual(x, x_prev, h, p, Xs_eff):
    """
    BDF1 residual  F(x_{n+1}) = 0.

    Parameters
    ----------
    x      : [δ, Δω, Pe]  — candidate solution at t_{n+1}
    x_prev : [δ, Δω, Pe]  — accepted solution at t_n
    h      : step size [s]
    p      : parameter dict
    Xs_eff : effective reactance (changes during fault) [p.u.]
    """
    delta,  domega,  Pe    = x
    delta0, domega0, _     = x_prev
    ws = omega_s(p['f0'])

    F1 = (delta  - delta0)  / h  -  domega
    F2 = (domega - domega0) / h  -  (ws / (2*p['H'])) * (p['Pm'] - Pe - p['D'] * domega / ws)
    F3 = Pe  -  (p['E_prime'] * p['V'] / Xs_eff) * np.sin(delta)
    return np.array([F1, F2, F3])


def dae_jacobian(x, h, p, Xs_eff):
    """
    Analytical Jacobian  J = ∂F/∂x_{n+1}.

    Rows → [F₁, F₂, F₃]     Cols → [δ, Δω, Pe]
    """
    delta = x[0]
    ws    = omega_s(p['f0'])

    J = np.array([
        [1/h,
         -1,
         0],
        [0,
         1/h + p['D'] / (2*p['H']),
         ws / (2*p['H'])],
        [-(p['E_prime'] * p['V'] / Xs_eff) * np.cos(delta),
         0,
         1],
    ])
    return J


# ── Newton iteration ──────────────────────────────────────────────────────────

def newton_solve(x_guess, x_prev, h, p, Xs_eff, tol=1e-10, max_iter=20):
    """
    Solve  F(x) = 0  by Newton–Raphson iteration.

    Uses the analytical Jacobian J = ∂F/∂x.

    Returns
    -------
    x       : converged solution
    k       : number of iterations taken
    history : list of ‖F‖₂ per iteration (for plotting convergence)
    """
    x = x_guess.copy()
    history = []

    for k in range(max_iter):
        F      = dae_residual(x, x_prev, h, p, Xs_eff)
        norm_F = np.linalg.norm(F)
        history.append(norm_F)

        if norm_F < tol:
            return x, k, history          # converged at iteration k

        J  = dae_jacobian(x, h, p, Xs_eff)
        dx = np.linalg.solve(J, -F)       # Newton direction: −J⁻¹F
        x  = x + dx

    raise RuntimeError(
        f"Newton did not converge in {max_iter} iterations; last ‖F‖={norm_F:.3e}"
    )


# ── BDF1 time integrator ──────────────────────────────────────────────────────

def simulate_dae_bdf1(p, delta0, clear_time=None, t_end=5.0, h=1e-3):
    """
    Integrate the SMIB DAE with BDF1 + Newton iteration.

    State: x = [δ, Δω, Pe]  (three components; Pe is algebraic).

    Parameters
    ----------
    p          : parameter dict
    delta0     : equilibrium angle [rad]
    clear_time : fault clearing time [s]; None = no fault
    t_end      : simulation end [s]
    h          : fixed step size [s]

    Returns
    -------
    t_arr    : (N,) time array
    X_arr    : (N, 3) state array — columns [δ, Δω, Pe]
    iter_arr : (N,) Newton iterations per step
    hist_arr : list of per-step residual histories  (list of lists)
    """
    # Consistent initial condition: Pe₀ satisfies the algebraic constraint
    Pe0 = (p['E_prime'] * p['V'] / p['Xs']) * np.sin(delta0)
    x   = np.array([delta0, 0.0, Pe0])

    t_arr, X_arr, iter_arr, hist_arr = [], [], [], []
    t = 0.0

    while t <= t_end + h / 2:
        t_arr.append(t)
        X_arr.append(x.copy())

        # Effective reactance (1e9 ≈ open circuit during three-phase fault)
        Xs_eff = 1e9 if (clear_time is not None and t < clear_time) else p['Xs']

        # Solve nonlinear system F(x_{n+1}) = 0 by Newton iteration
        x_new, niters, hist = newton_solve(x, x, h, p, Xs_eff)

        iter_arr.append(niters)
        hist_arr.append(hist)
        x = x_new
        t += h

    return (np.array(t_arr), np.array(X_arr),
            np.array(iter_arr), hist_arr)


# ── ODE–RK4 integrator (for comparison) ──────────────────────────────────────

def _ode_rhs(t, x, p, clear_time):
    """Right-hand side of the SMIB ODE (Pe substituted analytically)."""
    delta, domega = x
    ws     = omega_s(p['f0'])
    Xs_eff = 1e9 if (clear_time is not None and t < clear_time) else p['Xs']
    Pe     = (p['E_prime'] * p['V'] / Xs_eff) * np.sin(delta)
    ddelta  = domega
    ddomega = (ws / (2*p['H'])) * (p['Pm'] - Pe - p['D'] * domega / ws)
    return np.array([ddelta, ddomega])


def simulate_ode_rk4(p, delta0, clear_time=None, t_end=5.0, h=1e-3):
    """Fixed-step RK4 on the 2-state SMIB ODE."""
    x = np.array([delta0, 0.0])
    t_arr, X_arr = [0.0], [x.copy()]
    t = 0.0

    while t < t_end - h / 2:
        k1 = _ode_rhs(t,         x,               p, clear_time)
        k2 = _ode_rhs(t + h/2,   x + h/2 * k1,   p, clear_time)
        k3 = _ode_rhs(t + h/2,   x + h/2 * k2,   p, clear_time)
        k4 = _ode_rhs(t + h,     x + h   * k3,   p, clear_time)
        x  = x + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
        t  += h
        t_arr.append(t)
        X_arr.append(x.copy())

    return np.array(t_arr), np.array(X_arr)


# ── Linearised solution — matrix exponential ──────────────────────────────────

def simulate_linear(p, delta0, delta_perturb, t_end=5.0, h=1e-3):
    """
    Exact solution of the linearised 2×2 system via the matrix exponential.

    Valid only for small perturbations  Δx = x − x_eq  near equilibrium.
    """
    A, _, _, _ = linearise(p)
    x0 = np.array([delta_perturb, 0.0])   # deviation from equilibrium
    t_arr = np.arange(0.0, t_end + h / 2, h)
    X_arr = np.array(
        [expm(A * t) @ x0 + np.array([delta0, 0.0]) for t in t_arr]
    )
    return t_arr, X_arr


# ── Stability demonstration helpers ───────────────────────────────────────────

def _rk4_free_decay(p, delta_ic, h, t_end=2.0, clip=1e4):
    """Fixed-step RK4 free-decay from a small perturbation (no fault)."""
    x = np.array([delta_ic, 0.0])
    t_arr, delta_arr = [0.0], [x[0]]
    t = 0.0
    while t < t_end - h / 2:
        k1 = _ode_rhs(t,       x,             p, clear_time=None)
        k2 = _ode_rhs(t+h/2,   x + h/2*k1,   p, clear_time=None)
        k3 = _ode_rhs(t+h/2,   x + h/2*k2,   p, clear_time=None)
        k4 = _ode_rhs(t+h,     x + h*k3,      p, clear_time=None)
        x  = x + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)
        t  += h
        t_arr.append(t)
        delta_arr.append(x[0])
        if np.any(np.abs(x) > clip):      # stop on numerical blow-up
            break
    return np.array(t_arr), np.array(delta_arr)


def _bdf1_free_decay(p, delta_ic, h, t_end=2.0):
    """BDF1+Newton free-decay from a small perturbation (no fault)."""
    Pe0 = (p['E_prime'] * p['V'] / p['Xs']) * np.sin(delta_ic)
    x   = np.array([delta_ic, 0.0, Pe0])
    t_arr, delta_arr = [0.0], [x[0]]
    t = 0.0
    while t < t_end - h / 2:
        x, _, _ = newton_solve(x, x, h, p, p['Xs'])
        t += h
        t_arr.append(t)
        delta_arr.append(x[0])
    return np.array(t_arr), np.array(delta_arr)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_comparison(t_dae, X_dae, t_rk4, X_rk4, t_lin, X_lin,
                    delta0, clear_time, title):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(t_lin,  np.degrees(X_lin[:, 0]),  'g--',  lw=1.5, label='Linearised (matrix exp)')
    ax1.plot(t_rk4,  np.degrees(X_rk4[:, 0]),  'b-',   lw=2.0, label='ODE–RK4',               alpha=0.8)
    ax1.plot(t_dae,  np.degrees(X_dae[:, 0]),  'r--',  lw=1.5, label='DAE–BDF1+Newton',        alpha=0.9)
    ax1.axhline(np.degrees(delta0), color='k', ls=':', lw=0.8, label='Equilibrium δ₀')
    if clear_time is not None:
        ax1.axvline(clear_time, color='orange', ls=':', lw=1.2, label=f'Fault cleared t={clear_time}s')
    ax1.set_ylabel('Rotor angle δ [°]')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, alpha=0.3)

    ax2.plot(t_lin,  X_lin[:, 1],  'g--', lw=1.5)
    ax2.plot(t_rk4,  X_rk4[:, 1],  'b-',  lw=2.0, alpha=0.8)
    ax2.plot(t_dae,  X_dae[:, 1],  'r--', lw=1.5, alpha=0.9)
    ax2.axhline(0, color='k', ls=':', lw=0.8)
    if clear_time is not None:
        ax2.axvline(clear_time, color='orange', ls=':', lw=1.2)
    ax2.set_ylabel('Speed deviation Δω [rad/s]')
    ax2.set_xlabel('Time [s]')
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    return fig


def plot_algebraic_variable(t_dae, X_dae, t_rk4, X_rk4, p):
    """
    Compare Pe(t) from the two approaches:
      - DAE: Pe is an explicit algebraic state in X_dae[:, 2].
      - ODE: Pe must be post-computed from δ(t) via the power equation.
    The two curves should be numerically identical (up to integrator error).
    """
    Pe_ode = (p['E_prime'] * p['V'] / p['Xs']) * np.sin(X_rk4[:, 0])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t_dae, X_dae[:, 2], 'r-',  lw=2,   label='Pe — DAE algebraic state (explicit)')
    ax.plot(t_rk4, Pe_ode,       'b--', lw=1.5, label='Pe — post-computed from ODE δ(t)')
    ax.set_ylabel('Electrical power Pe [p.u.]')
    ax.set_xlabel('Time [s]')
    ax.set_title('Algebraic variable Pe(t): DAE (explicit) vs ODE (post-computed)\n'
                 'In higher-order models Pe cannot be post-computed — it must be a DAE state.')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_newton_convergence(iter_arr, hist_arr, t_arr, n_detail=6):
    """
    Two panels:
      Left  — bar chart of Newton iterations per BDF1 time step.
      Right — residual ‖F‖₂ decay per Newton iteration for the first few steps.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    width = (t_arr[1] - t_arr[0]) * 0.9 if len(t_arr) > 1 else 1e-3
    ax1.bar(t_arr[:len(iter_arr)], iter_arr,
            color='steelblue', width=width, align='edge')
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel('Newton iterations')
    ax1.set_title('Newton iterations per BDF1 step\n'
                  '(2–4 iterations is typical for a well-conditioned index-1 DAE)')
    ax1.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax1.grid(True, alpha=0.3, axis='y')

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_detail))
    for i, col in enumerate(colors):
        if i >= len(hist_arr):
            break
        hist = hist_arr[i]
        ax2.semilogy(range(len(hist)), hist, 'o-', color=col,
                     label=f't = {t_arr[i]:.4f} s', lw=1.5, ms=5)
    ax2.set_xlabel('Newton iteration k')
    ax2.set_ylabel('‖F(x⁽ᵏ⁾)‖₂')
    ax2.set_title('Newton residual ‖F‖ decay (first few BDF1 steps)\n'
                  'Quadratic convergence confirms the Jacobian is correct.')
    ax2.legend(fontsize=8)
    ax2.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    return fig


def plot_stability_demo(p, delta0, h_max_rk4):
    """
    Show that BDF1 is A-stable while RK4 is only conditionally stable.

    Uses a small perturbation (no fault) and compares both integrators at:
      h = 0.8 · h_max  → both should be stable (response decays to δ₀)
      h = 1.2 · h_max  → RK4 should diverge; BDF1 remains bounded
    """
    delta_ic  = delta0 + 0.05   # 0.05 rad perturbation from equilibrium
    step_cases = [
        (0.80 * h_max_rk4, 'below stability limit → both stable'),
        (1.20 * h_max_rk4, 'above stability limit → RK4 diverges, BDF1 bounded'),
    ]

    fig, axes = plt.subplots(len(step_cases), 1, figsize=(10, 5 * len(step_cases)))

    for ax, (h, subtitle) in zip(axes, step_cases):
        t_rk4,  d_rk4  = _rk4_free_decay(p, delta_ic, h, t_end=2.0)
        t_bdf1, d_bdf1 = _bdf1_free_decay(p, delta_ic, h, t_end=2.0)

        ax.plot(t_bdf1, np.degrees(d_bdf1), 'r-',  lw=2,   label='DAE–BDF1  (A-stable)')
        ax.plot(t_rk4,  np.degrees(d_rk4),  'b--', lw=1.5, label='ODE–RK4   (conditionally stable)')
        ax.axhline(np.degrees(delta0), color='k', ls=':', lw=0.8, label='Equilibrium δ₀')
        ax.set_title(f'h = {h:.5f} s    ({subtitle})', fontsize=10)
        ax.set_ylabel('δ [°]')
        ax.set_xlabel('Time [s]')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        f'A-stability demonstration\n'
        f'RK4 stability limit: h · |λ_max| ≤ 2.785  →  h_max ≈ {h_max_rk4:.5f} s\n'
        f'BDF1 is A-stable: unconditionally stable for all h > 0 in the left half-plane',
        fontsize=10,
    )
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = {**DEFAULT_PARAMS, **(params or {})}

    print("=" * 64)
    print("SMIB as full DAE — BDF1 + Newton Iteration  (Didactic)")
    print("=" * 64)

    # ── Model summary ─────────────────────────────────────────────
    A, delta0, Ks, M = linearise(p)
    lam     = eigvals(A)
    lam_sorted = sorted(lam, key=lambda l: l.real, reverse=True)   # slow first
    lam_max_abs = max(abs(l.real) for l in lam)
    h_max_rk4   = 2.785 / lam_max_abs

    print(f"\nParameters:  H={p['H']} s, D={p['D']}, Xs={p['Xs']}, "
          f"E′={p['E_prime']}, Pm={p['Pm']}, f0={p['f0']} Hz")
    print(f"Equilibrium: δ₀ = {np.degrees(delta0):.3f}°,  "
          f"Ks = {Ks:.4f} p.u./rad,  M = {M:.6f} s²/rad")
    print(f"\nLinearised A matrix:")
    print(f"  [[ 0,          1        ],")
    print(f"   [ {-Ks/M:.4f},   {-p['D']/M:.4f} ]]")
    print(f"\nEigenvalues: λ₁ = {lam_sorted[0]:.5f},  λ₂ = {lam_sorted[1]:.5f}")
    print(f"             max|Re(λ)| = {lam_max_abs:.4f} rad/s")
    print(f"\nRK4 stability limit:  h ≤ 2.785 / {lam_max_abs:.3f} = {h_max_rk4:.5f} s")
    print(f"BDF1 stability:       A-stable (any h > 0)")

    print(f"\nAnalytical Jacobian J at equilibrium:")
    x_eq  = np.array([delta0, 0.0, p['Pm']])
    J_eq  = dae_jacobian(x_eq, h=1e-3, p=p, Xs_eff=p['Xs'])
    print(f"  [[ {J_eq[0,0]:.1f},      {J_eq[0,1]:.1f},   {J_eq[0,2]:.1f}  ],")
    print(f"   [  {J_eq[1,0]:.1f},    {J_eq[1,1]:.4f},  {J_eq[1,2]:.4f} ],")
    print(f"   [  {J_eq[2,0]:.4f},    {J_eq[2,1]:.1f},    {J_eq[2,2]:.1f}  ]]")
    print(f"  (with h = 1e-3 s)")

    # ── Simulation 1: small perturbation — compare all three methods ──
    PERTURB = 0.12    # 0.12 rad ≈ 6.9° — small enough for linearisation to hold
    h       = 1e-3
    t_end   = 6.0

    print(f"\n[1] Small-perturbation simulation")
    print(f"    Δδ₀ = {np.degrees(PERTURB):.1f}°,  h = {h} s,  t_end = {t_end} s")

    t_dae, X_dae, iter_arr, hist_arr = simulate_dae_bdf1(
        p, delta0 + PERTURB, clear_time=None, t_end=t_end, h=h)
    t_rk4, X_rk4 = simulate_ode_rk4(
        p, delta0 + PERTURB, clear_time=None, t_end=t_end, h=h)
    t_lin, X_lin = simulate_linear(
        p, delta0, PERTURB, t_end=t_end, h=h)

    # Align lengths for error computation
    n = min(len(t_dae), len(t_rk4))
    err_delta = np.max(np.abs(X_dae[:n, 0] - X_rk4[:n, 0]))

    print(f"    DAE–BDF1: mean Newton iters = {np.mean(iter_arr):.2f}, "
          f"max = {int(np.max(iter_arr))}")
    print(f"    Max |δ_DAE − δ_RK4|  = {np.degrees(err_delta)*1e3:.4f} m° "
          f"  (should be ≪ 1° — both solving the same physics)")

    fig1 = plot_comparison(
        t_dae, X_dae, t_rk4[:n], X_rk4[:n], t_lin, X_lin,
        delta0, clear_time=None,
        title='SMIB: DAE–BDF1+Newton vs ODE–RK4 vs Linearised\n'
              '(small perturbation — all three methods should agree)')

    # ── Figure 2: algebraic variable Pe ───────────────────────────
    fig2 = plot_algebraic_variable(t_dae, X_dae, t_rk4[:n], X_rk4[:n], p)

    # ── Figure 3: Newton convergence ──────────────────────────────
    print(f"\n[2] Newton convergence diagnostics (first 6 steps)")
    for i, hist in enumerate(hist_arr[:4]):
        iters_str = ', '.join(f'{v:.2e}' for v in hist)
        print(f"    step {i}: {len(hist)} iters, ‖F‖ = [{iters_str}]")

    fig3 = plot_newton_convergence(iter_arr, hist_arr, t_dae)

    # ── Figure 4: stability demonstration ─────────────────────────
    print(f"\n[3] Stability demonstration")
    print(f"    h_max_RK4 = {h_max_rk4:.5f} s")
    print(f"    Case A: h = {0.8*h_max_rk4:.5f} s  (RK4 stable)")
    print(f"    Case B: h = {1.2*h_max_rk4:.5f} s  (RK4 unstable, BDF1 bounded)")

    fig4 = plot_stability_demo(p, delta0, h_max_rk4)

    # ── Fault-clearing simulation (full nonlinear) ─────────────────
    CLEAR = 0.10
    print(f"\n[4] Fault-clearing simulation  (t_clear = {CLEAR} s)")

    t_dae_f, X_dae_f, iter_f, _ = simulate_dae_bdf1(
        p, delta0, clear_time=CLEAR, t_end=5.0, h=h)
    t_rk4_f, X_rk4_f = simulate_ode_rk4(
        p, delta0, clear_time=CLEAR, t_end=5.0, h=h)

    nf = min(len(t_dae_f), len(t_rk4_f))
    print(f"    DAE–BDF1: mean Newton iters during fault = "
          f"{np.mean(iter_f[:int(CLEAR/h)]):.2f}  (Pe≈0 → fast convergence)")

    # Linearised is invalid for the large fault swing; reuse the DAE trajectory
    # as a stand-in so the plot function signature is satisfied
    fig5 = plot_comparison(
        t_dae_f, X_dae_f, t_rk4_f[:nf], X_rk4_f[:nf],
        t_dae_f, X_dae_f[:, :2],
        delta0, clear_time=CLEAR,
        title='SMIB Fault-Clearing: DAE–BDF1+Newton vs ODE–RK4\n'
              '(Linearised solution omitted — large swing violates small-signal assumption)')

    plt.show()


if __name__ == '__main__':
    main()
