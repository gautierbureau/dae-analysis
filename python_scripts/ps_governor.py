"""
Phase 4 — SMIB + Governor (TGOV1 simplified)
=============================================
Adds a simple steam turbine governor (TGOV1 reduced form) to the
classical 2nd order SMIB model.  The governor regulates mechanical
power in response to speed deviation.

State variables
---------------
  x1 = delta   : rotor angle [rad]
  x2 = domega  : rotor speed deviation [rad/s]
  x3 = Pm      : mechanical power (governor output) [p.u.]

Governor model (simplified TGOV1 — single lag):
------------------------------------------------
  Pm_ref = Pm0 - (1/R) * (domega / omega_s)   [speed-droop law]
  dPm/dt = (Pm_ref - Pm) / Tg                  [first-order lag]

where:
  R   = droop constant (typical 0.04 = 4%)
  Tg  = governor + valve time constant [s]
  Pm0 = mechanical power setpoint [p.u.]

Full ODEs
---------
  ddelta/dt  = domega
  ddomega/dt = (omega_s/(2H)) * (Pm - Pe - D*domega/omega_s)
  dPm/dt     = (Pm0 - (1/R)*(domega/omega_s) - Pm) / Tg

Linearised A matrix (3x3)
--------------------------
  A = [  0,                      1,              0    ]
      [ -Ks/M,                  -D/M,            1/M  ]
      [  0,              -1/(R*Tg*omega_s),     -1/Tg ]

where M = 2H/omega_s, Ks = synchronising coefficient.

Key effects
-----------
  - Without governor: Pm = const → 2 states
  - With governor: adds mechanical dynamics at timescale Tg (~few seconds)
  - Droop R determines steady-state frequency error after load change
  - Tg adds a real pole near s = -1/Tg (slow mechanical mode)
  - Small Tg → fast governor → can interact with electromechanical mode

Parameters
----------
  H    : inertia constant [s]
  D    : damping [p.u.]
  Xs   : total reactance [p.u.]
  E'   : internal voltage [p.u.]
  V    : infinite bus voltage [p.u.]
  Pm0  : power setpoint [p.u.]
  R    : droop [p.u./p.u.] (e.g. 0.04)
  Tg   : governor time constant [s]
  f0   : nominal frequency [Hz]

Usage
-----
  python ps_governor.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals

# ── Default parameters ────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    H=5.0,
    D=2.0,
    Xs=0.8,
    E_prime=1.05,
    V=1.0,
    Pm0=0.8,
    R=0.05,     # 5% droop
    Tg=0.5,     # governor time constant [s]
    f0=50.0,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def equilibrium_gov(p):
    """Equilibrium: delta0 = arcsin(Pm0*Xs/(E'*V)), Pm=Pm0, domega=0."""
    from ps_smib_classical import equilibrium
    delta0, _ = equilibrium(p['Pm0'], p['E_prime'], p['V'], p['Xs'])
    return np.array([delta0, 0.0, p['Pm0']])


def linearise_gov(p):
    """Build 3x3 A matrix for SMIB + governor."""
    from ps_smib_classical import equilibrium, synchronising_coeff, inertia_M
    delta0, _ = equilibrium(p['Pm0'], p['E_prime'], p['V'], p['Xs'])
    Ks = synchronising_coeff(delta0, p['E_prime'], p['V'], p['Xs'])
    M  = inertia_M(p['H'], p['f0'])
    ws = omega_s(p['f0'])
    D  = p['D']
    R  = p['R']
    Tg = p['Tg']

    A = np.array([
        [0.0,       1.0,                  0.0   ],
        [-Ks/M,    -D/M,                  1.0/M ],
        [0.0,      -1.0/(R * Tg * ws),   -1.0/Tg],
    ])
    return A, delta0, Ks, M


def smib_gov_ode(t, x, p, load_step=None):
    """SMIB + governor ODE."""
    delta, domega, Pm = x
    ws = omega_s(p['f0'])
    M  = 2.0 * p['H'] / ws
    D  = p['D']
    Xs = p['Xs']
    Ep = p['E_prime']
    V  = p['V']
    Pm0 = p['Pm0']
    R  = p['R']
    Tg = p['Tg']

    # Load step: increase in load at time t_step
    if load_step is not None and t >= load_step['time']:
        Pm0_eff = Pm0 - load_step['delta_PL']
    else:
        Pm0_eff = Pm0

    Pe = (Ep * V / Xs) * np.sin(delta)
    Pm_ref = Pm0_eff - (1.0/R) * (domega / ws)

    ddelta  = domega
    ddomega = (ws / (2.0*p['H'])) * (Pm - Pe - D * domega / ws)
    dPm     = (Pm_ref - Pm) / Tg

    return [ddelta, ddomega, dPm]


def rk4_step(f, t, x, dt, **kw):
    k1 = np.array(f(t, x, **kw))
    k2 = np.array(f(t + dt/2, x + dt/2*k1, **kw))
    k3 = np.array(f(t + dt/2, x + dt/2*k2, **kw))
    k4 = np.array(f(t + dt,   x + dt*k3,   **kw))
    return x + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)


def simulate_gov(t_span, x0, p, dt=1e-3, load_step=None):
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 3))
    X[0] = x0
    for i in range(1, len(t_arr)):
        X[i] = rk4_step(smib_gov_ode, t_arr[i-1], X[i-1], dt,
                         p=p, load_step=load_step)
    return t_arr, X


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_eigenvalue_gov(p):
    """Compare 2nd order (no gov) vs 3rd order (with gov) eigenvalues."""
    from ps_smib_classical import linearise as lin2, modal_params as mp2

    A2, delta0, Ks, M = lin2(
        H=p['H'], D=p['D'], Xs=p['Xs'], E_prime=p['E_prime'],
        V=p['V'], Pm=p['Pm0'], f0=p['f0']
    )
    lam2, wn2, z2, _ = mp2(A2)

    A3, _, _, _ = linearise_gov(p)
    lam3 = sorted(eigvals(A3), key=lambda l: abs(l.imag), reverse=True)
    lam3 = np.array(lam3)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)

    ax.scatter(lam2.real, lam2.imag, color='steelblue', s=120,
               label='No governor (2 states)', marker='o', zorder=5)
    ax.scatter(lam3.real, lam3.imag, color='tomato', s=120,
               label='With governor (3 states)', marker='x', linewidths=2.5, zorder=5)

    for l in lam2:
        ax.annotate(f' {l:.3f}', (l.real, l.imag), color='steelblue', fontsize=8)
    for l in lam3:
        ax.annotate(f' {l:.3f}', (l.real, l.imag), color='tomato', fontsize=8)

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('SMIB + Governor: Eigenvalue Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_tg_sweep(p):
    """Root locus as Tg varies."""
    Tg_vals = np.linspace(0.1, 5.0, 80)
    all_lam = []
    for Tg in Tg_vals:
        p2 = p.copy()
        p2['Tg'] = Tg
        A3, _, _, _ = linearise_gov(p2)
        lam = sorted(eigvals(A3), key=lambda l: abs(l.imag), reverse=True)
        all_lam.append(lam)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)

    cmap = plt.cm.viridis
    for i, (Tg, lam) in enumerate(zip(Tg_vals, all_lam)):
        alpha = 0.3 + 0.7 * i / len(Tg_vals)
        for l in lam:
            ax.scatter(l.real, l.imag, color=cmap(i/len(Tg_vals)),
                       alpha=0.8, s=15)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(Tg_vals[0], Tg_vals[-1]))
    plt.colorbar(sm, ax=ax, label='$T_g$ [s]')
    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('Root Locus vs Governor Time Constant $T_g$')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_droop_sweep(p):
    """Show how droop R affects steady-state frequency deviation."""
    R_vals = np.linspace(0.01, 0.1, 60)
    freq_dev = []
    zeta_em  = []
    for R in R_vals:
        p2 = p.copy()
        p2['R'] = R
        A3, _, Ks, M = linearise_gov(p2)
        lam = sorted(eigvals(A3), key=lambda l: abs(l.imag), reverse=True)
        l_em = lam[0]
        if abs(l_em.imag) > 1e-4:
            wn = abs(l_em)
            zeta_em.append(-l_em.real / wn)
        else:
            zeta_em.append(np.nan)
        # Steady-state freq deviation for 10% load step
        dPL = 0.1
        df_ss = -R * dPL / 1.0   # simplified: Δf_ss ≈ -R * ΔPL / (1 + R*D)
        freq_dev.append(df_ss * p['f0'])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(R_vals*100, freq_dev, color='tomato', lw=2)
    axes[0].set_xlabel('Droop R [%]')
    axes[0].set_ylabel('Steady-state freq. deviation [Hz]\n(for 10% load step)')
    axes[0].set_title('Droop vs Frequency Deviation')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(R_vals*100, zeta_em, color='steelblue', lw=2)
    axes[1].axhline(0.05, color='k', ls='--', lw=0.8, label='5% target')
    axes[1].set_xlabel('Droop R [%]')
    axes[1].set_ylabel('Damping ratio ζ (electromechanical mode)')
    axes[1].set_title('Droop vs Damping')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_load_step_response(p, t_end=20.0, dPL=0.05):
    """Time-domain response to a 5% load step."""
    x0 = equilibrium_gov(p)
    load_step = dict(time=1.0, delta_PL=dPL)
    t, X = simulate_gov([0, t_end], x0, p, load_step=load_step)

    ws = omega_s(p['f0'])
    freq = p['f0'] + X[:, 1] / (2*np.pi)   # frequency in Hz

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(t, np.degrees(X[:, 0]), color='steelblue', lw=1.5)
    axes[0].set_ylabel('Rotor angle δ [°]')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, freq, color='seagreen', lw=1.5)
    axes[1].axhline(p['f0'], color='k', ls='--', lw=0.8, label=f'{p["f0"]} Hz')
    axes[1].set_ylabel('Frequency [Hz]')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, X[:, 2], color='tomato', lw=1.5, label='Pm (governor output)')
    axes[2].axhline(p['Pm0'], color='k', ls='--', lw=0.8, label='Pm0 setpoint')
    axes[2].axvline(load_step['time'], color='orange', ls=':', lw=1, label='Load step')
    axes[2].set_ylabel('Mechanical power [p.u.]')
    axes[2].set_xlabel('Time [s]')
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f'SMIB + Governor: {dPL*100:.0f}% Load Step Response', fontsize=12)
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    print("=" * 60)
    print("SMIB + Governor (TGOV1 simplified)")
    print("=" * 60)
    print(f"  H    = {p['H']:.2f} s")
    print(f"  D    = {p['D']:.2f} p.u.")
    print(f"  Xs   = {p['Xs']:.3f} p.u.")
    print(f"  R    = {p['R']*100:.1f}%  (droop)")
    print(f"  Tg   = {p['Tg']:.3f} s")
    print(f"  Pm0  = {p['Pm0']:.3f} p.u.")

    A3, delta0, Ks, M = linearise_gov(p)
    lam3 = sorted(eigvals(A3), key=lambda l: abs(l.imag), reverse=True)
    lam3 = np.array(lam3)

    print(f"\nLinearised A (3x3):")
    for row in A3:
        print("  " + "  ".join(f"{v:9.4f}" for v in row))

    print(f"\nEigenvalues:")
    for i, l in enumerate(lam3):
        if abs(l.imag) > 1e-4:
            wn = abs(l)
            zeta = -l.real / wn
            print(f"  λ{i+1} = {l:.4f}   ωn={wn:.3f} rad/s, ζ={zeta:.3f}")
        else:
            print(f"  λ{i+1} = {l.real:.4f}  (real, τ={-1/l.real:.2f} s)")

    fig1 = plot_eigenvalue_gov(p)
    fig2 = plot_tg_sweep(p)
    fig3 = plot_droop_sweep(p)
    fig4 = plot_load_step_response(p)
    plt.show()
    return dict(A=A3, lam=lam3)


if __name__ == '__main__':
    main()
