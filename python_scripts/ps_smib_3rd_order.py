"""
Phase 2 — SMIB 3rd Order Model (+ field winding dynamics)
==========================================================
Extends the classical 2nd order model by adding the field circuit
differential equation for the transient EMF E'q.

State variables
---------------
  x1 = delta   : rotor angle [rad]
  x2 = domega  : rotor speed deviation [rad/s]
  x3 = E_q_p   : d-axis transient voltage (E'q) [p.u.]

Model ODEs (round-rotor, X'd = X'q approximation)
--------------------------------------------------
  d(delta)/dt  = domega
  d(domega)/dt = (omega_s / (2H)) * (Pm - Pe - D * domega / omega_s)
  d(E'q)/dt    = (Efd - E'q - (Xd - X'd) * Id) / T'd0

where (assuming round-rotor, no saliency for simplicity):
  Id  = (E'q - V*cos(delta)) / X'd        [d-axis current]
  Iq  = V*sin(delta) / X'd                [q-axis current]
  Pe  = E'q * Iq + (Xd - X'd) * Id * Iq  [or Pe = (E'q*V/X'd)*sin(delta)]

Simplified electrical equations (lossless, round-rotor):
  Pe  = (E'q * V / X'd) * sin(delta)
  Id  = (E'q - V*cos(delta)) / X'd

Linearised A matrix (3x3)
--------------------------
  A = [  0,            1,          0            ]
      [ -Ks/M,        -D/M,        Kq/M         ]
      [ -KE_d/T'd0,    0,         -1/T'd0       ]

where:
  Ks   = (E'q0*V/X'd)*cos(delta0)          [synchronising coeff]
  Kq   = (V/X'd)*sin(delta0)               [d(Pe)/d(E'q) at eq.]
  KE_d = -(Xd-X'd)*V*sin(delta0)/X'd      [d(-Id*(Xd-X'd))/d(delta)]

Parameters
----------
  H     : inertia constant [s]
  D     : damping [p.u.]
  X'd   : d-axis transient reactance [p.u.]
  Xd    : d-axis synchronous reactance [p.u.]
  V     : infinite bus voltage [p.u.]
  Efd   : field voltage (constant excitation) [p.u.]
  T'd0  : d-axis open-circuit transient time constant [s]
  Pm    : mechanical power [p.u.]
  f0    : nominal frequency [Hz]

Usage
-----
  python ps_smib_3rd_order.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals

# ── Default parameters ────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    H=5.0,      # inertia [s]
    D=2.0,      # damping [p.u.]
    Xd=1.8,     # d-axis synchronous reactance [p.u.]
    X_d_p=0.3,  # d-axis transient reactance X'd [p.u.]
    Xline=0.5,  # line reactance (X'd_total = X_d_p + Xline)
    V=1.0,      # infinite bus voltage [p.u.]
    Efd=1.5,    # field voltage [p.u.]
    Td0p=8.0,   # T'd0 open-circuit time constant [s]
    Pm=0.8,     # mechanical power [p.u.]
    f0=50.0,    # frequency [Hz]
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def equilibrium_3rd(params):
    """
    Find equilibrium (delta0, omega=0, E'q0) for 3rd order model.

    At equilibrium:
      d(E'q)/dt = 0  =>  Efd = E'q0 + (Xd - X'd_tot)*Id0
      Pe0 = Pm       =>  (E'q0*V/X'd_tot)*sin(delta0) = Pm
      Id0 = (E'q0 - V*cos(delta0)) / X'd_tot

    Solved iteratively (Newton or direct substitution).
    """
    p = params
    X_dp = p['X_d_p'] + p['Xline']   # total transient reactance
    V, Pm, Efd = p['V'], p['Pm'], p['Efd']
    Xd = p['Xd']

    # Iterate: start with E'q0 = Efd (no load approximation)
    Eq_p = Efd
    for _ in range(200):
        Pmax = Eq_p * V / X_dp
        if Pm > Pmax:
            raise ValueError(
                f"No equilibrium: Pm={Pm:.3f} > Pmax={Pmax:.3f} "
                f"(E'q={Eq_p:.3f}, X'd={X_dp:.3f})"
            )
        delta = np.arcsin(Pm / Pmax)
        Id = (Eq_p - V * np.cos(delta)) / X_dp
        Eq_p_new = Efd - (Xd - X_dp) * Id   # Xd - X'd_tot (field eq. at equil.)
        if abs(Eq_p_new - Eq_p) < 1e-9:
            break
        Eq_p = Eq_p_new

    return delta, 0.0, Eq_p


def linearise_3rd(params):
    """
    Build 3x3 A matrix for linearised 3rd order SMIB.

    Returns A, (delta0, omega0, Eq0), partial derivatives.
    """
    p = params
    X_dp = p['X_d_p'] + p['Xline']
    Xd   = p['Xd']
    V    = p['V']
    f0   = p['f0']
    H    = p['H']
    D    = p['D']
    Td0p = p['Td0p']

    delta0, _, Eq0 = equilibrium_3rd(p)

    ws = omega_s(f0)
    M  = 2.0 * H / ws

    # Partial derivatives of Pe = (E'q * V / X'_d) * sin(delta)
    dPe_ddelta = (Eq0 * V / X_dp) * np.cos(delta0)   # Ks
    dPe_dEq    = (V / X_dp) * np.sin(delta0)           # Kq (>0)

    # Partial derivatives of field equation's Id term:
    # d/dt(E'q) = (Efd - E'q - (Xd - X'_d)*Id) / Td0p
    # Id = (E'q - V*cos(delta)) / X'_d
    # d(Id)/d(delta) = V*sin(delta0) / X'_d  (partial wrt delta at fixed E'q)
    # d(Id)/d(E'q)   = 1 / X'_d

    dId_ddelta = V * np.sin(delta0) / X_dp
    dId_dEq    = 1.0 / X_dp

    # df3/ddelta = -(Xd - X'_d)*dId/ddelta / Td0p
    df3_ddelta = -(Xd - X_dp) * dId_ddelta / Td0p
    # df3/dE'q   = (-1 - (Xd - X'_d)*dId/dE'q) / Td0p
    df3_dEq    = (-1.0 - (Xd - X_dp) * dId_dEq) / Td0p

    A = np.array([
        [0.0,          1.0,         0.0      ],
        [-dPe_ddelta/M, -D/M,        dPe_dEq/M],  # note: +dPe_dEq/M is wrong!
        [df3_ddelta,   0.0,         df3_dEq  ],
    ])
    # Correct sign: ddomega/dt = -(Pe - Pm)/M, so ddelta-Pe gives -dPe/ddelta /M
    # and dE'q gives +dPe/dEq  WRONG direction:
    # ddomega/dt = (ws/2H)*(Pm - Pe - D*domega/ws)
    # linearised: dΔdomega = -(ws/2H)*dPe/ddelta * Δdelta
    #                       + (ws/2H)*dPe/dEq * ΔE'q  -- wait Pe increases → power increases → omega decreases
    # => A[1,0] = -dPe_ddelta/M  (negative — restoring)
    # => A[1,2] = -dPe_dEq/M    (negative — if E'q increases, more Pe, decelerates)
    # Let me recalculate:
    # f2 = (ws/(2H))*(Pm - Pe - D*domega/ws)
    # df2/ddelta = -(ws/(2H))*dPe_ddelta = -dPe_ddelta/M
    # df2/domega = -(ws/(2H))*(D/ws) = -D/M
    # df2/dEq   = -(ws/(2H))*dPe_dEq   = -dPe_dEq/M
    A[1, 2] = -dPe_dEq / M

    return A, (delta0, 0.0, Eq0)


def modal_analysis(A):
    """Return eigenvalues sorted by imaginary part (descending)."""
    lam = eigvals(A)
    lam = sorted(lam, key=lambda l: abs(l.imag), reverse=True)
    return np.array(lam)


# ── ODE ───────────────────────────────────────────────────────────────────────

def smib_3rd_ode(t, x, params, fault=None):
    delta, domega, Eq_p = x
    p = params
    X_dp = p['X_d_p'] + p['Xline']
    ws   = omega_s(p['f0'])
    H, D = p['H'], p['D']
    Xd   = p['Xd']
    V    = p['V']
    Efd  = p['Efd']
    Pm   = p['Pm']
    Td0p = p['Td0p']

    if fault is not None and t < fault['clear_time']:
        X_dp_eff = fault.get('X_dp_fault', 1e9)
    else:
        X_dp_eff = X_dp

    # Currents and power
    Iq   = V * np.sin(delta) / X_dp_eff
    Id   = (Eq_p - V * np.cos(delta)) / X_dp_eff
    Pe   = Eq_p * Iq + (Xd - X_dp) * Id * Iq  # salient-pole Pe

    # Fallback for faulted case (Iq,Id blow up) — use Pe=0 shortcut
    if fault is not None and t < fault['clear_time']:
        Pe = 0.0
        Id_field = (Eq_p - V * np.cos(delta)) / X_dp  # normal for field eq.
    else:
        Id_field = Id

    ddelta  = domega
    ddomega = (ws / (2.0 * H)) * (Pm - Pe - D * domega / ws)
    dEq_p   = (Efd - Eq_p - (Xd - X_dp) * Id_field) / Td0p

    return [ddelta, ddomega, dEq_p]


def rk4_step(f, t, x, dt, **kw):
    k1 = np.array(f(t, x, **kw))
    k2 = np.array(f(t + dt/2, x + dt/2*k1, **kw))
    k3 = np.array(f(t + dt/2, x + dt/2*k2, **kw))
    k4 = np.array(f(t + dt,   x + dt*k3,   **kw))
    return x + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)


def simulate_3rd(t_span, x0, params, dt=1e-3, fault=None):
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 3))
    X[0] = x0
    for i in range(1, len(t_arr)):
        X[i] = rk4_step(smib_3rd_ode, t_arr[i-1], X[i-1], dt,
                         params=params, fault=fault)
    return t_arr, X


# ── Comparison vs 2nd order ───────────────────────────────────────────────────

def compare_eigenvalues(params):
    """Compare eigenvalues of 2nd vs 3rd order model."""
    from ps_smib_classical import linearise as lin2, modal_params as mp2

    p = params
    X_dp_total = p['X_d_p'] + p['Xline']

    # 2nd order uses E_prime = Eq0 (from 3rd order equilibrium)
    _, _, Eq0 = equilibrium_3rd(p)
    A2, delta0_2, Ks2, M2 = lin2(
        H=p['H'], D=p['D'], Xs=X_dp_total,
        E_prime=Eq0, V=p['V'], Pm=p['Pm'], f0=p['f0']
    )
    lam2, wn2, z2, _ = mp2(A2)

    A3, eq3 = linearise_3rd(p)
    lam3 = modal_analysis(A3)

    return lam2, lam3, A2, A3


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_eigenvalue_comparison(lam2, lam3):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)

    ax.scatter(lam2.real, lam2.imag, color='steelblue', s=120, zorder=5,
               label='2nd order (classical)', marker='o')
    ax.scatter(lam3.real, lam3.imag, color='tomato', s=120, zorder=5,
               label='3rd order (+ E\'q)', marker='x', linewidths=2.5)

    for l in lam2:
        ax.annotate(f' {l:.3f}', (l.real, l.imag), color='steelblue', fontsize=8)
    for l in lam3:
        ax.annotate(f' {l:.3f}', (l.real, l.imag), color='tomato', fontsize=8)

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title("Eigenvalue Comparison: 2nd vs 3rd Order SMIB")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_time_domain_3rd(params, eq0, fault_clear=0.1, t_end=5.0):
    x0 = np.array(eq0)
    fault = dict(clear_time=fault_clear)
    t, X = simulate_3rd([0, t_end], x0, params, fault=fault)

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    labels = ['Rotor angle δ [°]', 'Speed dev Δω [rad/s]', "Transient EMF E'q [p.u.]"]
    colors = ['steelblue', 'seagreen', 'tomato']
    scales = [180/np.pi, 1, 1]

    for i, (ax, lbl, col, sc) in enumerate(zip(axes, labels, colors, scales)):
        ax.plot(t, X[:, i] * sc, color=col, lw=1.5)
        ax.axvline(fault_clear, color='r', ls=':', lw=1, label='Fault cleared' if i == 0 else '')
        ax.set_ylabel(lbl)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=8)

    axes[-1].set_xlabel('Time [s]')
    fig.suptitle('3rd Order SMIB — Fault-Clearing Response', fontsize=12)
    plt.tight_layout()
    return fig


def plot_Td0_sweep(params):
    """Show how T'd0 affects the electrical mode eigenvalue."""
    Td0p_vals = np.linspace(1.0, 15.0, 60)
    lam3_all = []
    for Td0p in Td0p_vals:
        p = params.copy()
        p['Td0p'] = Td0p
        try:
            A3, _ = linearise_3rd(p)
            lam3 = modal_analysis(A3)
            lam3_all.append(lam3)
        except ValueError:
            lam3_all.append([np.nan, np.nan, np.nan])

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)

    for i, (Td0p, lam3) in enumerate(zip(Td0p_vals, lam3_all)):
        alpha = 0.3 + 0.7 * i / len(Td0p_vals)
        for l in lam3:
            if not np.isnan(l):
                ax.scatter(l.real, l.imag, color='tomato', alpha=alpha, s=20)

    # Mark start and end
    ax.scatter(lam3_all[0][0].real, lam3_all[0][0].imag, color='blue', s=60,
               label=f"T'd0={Td0p_vals[0]:.1f}s", zorder=5)
    ax.scatter(lam3_all[-1][0].real, lam3_all[-1][0].imag, color='red', s=60,
               label=f"T'd0={Td0p_vals[-1]:.1f}s", zorder=5)

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title("3rd Order: Eigenvalue Locus vs T'd0")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    X_dp_total = p['X_d_p'] + p['Xline']
    print("=" * 60)
    print("SMIB 3rd Order Model (+ field winding)")
    print("=" * 60)
    print(f"  H      = {p['H']:.2f} s")
    print(f"  D      = {p['D']:.2f} p.u.")
    print(f"  Xd     = {p['Xd']:.3f} p.u.")
    print(f"  X'd    = {p['X_d_p']:.3f} p.u. (machine)")
    print(f"  X'd_tot= {X_dp_total:.3f} p.u. (machine + line)")
    print(f"  T'd0   = {p['Td0p']:.2f} s")
    print(f"  V      = {p['V']:.3f} p.u.")
    print(f"  Efd    = {p['Efd']:.3f} p.u.")
    print(f"  Pm     = {p['Pm']:.3f} p.u.")

    try:
        delta0, _, Eq0 = equilibrium_3rd(p)
    except ValueError as e:
        print(f"\nERROR: {e}")
        return

    print(f"\nEquilibrium:")
    print(f"  δ0    = {np.degrees(delta0):.2f}°")
    print(f"  E'q0  = {Eq0:.4f} p.u.")

    A3, eq3 = linearise_3rd(p)
    lam3 = modal_analysis(A3)

    print(f"\n3rd order A matrix:")
    for row in A3:
        print("  " + "  ".join(f"{v:9.4f}" for v in row))

    print(f"\nEigenvalues:")
    for i, l in enumerate(lam3):
        if abs(l.imag) > 1e-6:
            wn = abs(l)
            zeta = -l.real / wn
            print(f"  λ{i+1} = {l:.4f}   ωn={wn:.3f} rad/s,  ζ={zeta:.3f}")
        else:
            print(f"  λ{i+1} = {l.real:.4f}  (real mode, τ={-1/l.real:.2f} s)")

    # Comparison
    lam2, lam3_cmp, A2, _ = compare_eigenvalues(p)

    print(f"\n--- Comparison ---")
    print(f"  2nd order: {lam2[0]:.4f}")
    print(f"  3rd order: {lam3[0]:.4f}  (electromechanical)")
    print(f"  3rd order: {lam3[-1]:.4f}  (electrical/field mode)")

    fig1 = plot_eigenvalue_comparison(lam2, lam3_cmp)
    fig2 = plot_time_domain_3rd(p, eq3, fault_clear=0.1)
    fig3 = plot_Td0_sweep(p)

    plt.show()
    return dict(A=A3, lam=lam3, delta0=delta0, Eq0=Eq0)


if __name__ == '__main__':
    main()
