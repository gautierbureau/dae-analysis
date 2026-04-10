"""
Phase 3 — SMIB 6th Order Model (Anderson-Fouad)
================================================
Full salient-pole synchronous machine with transient and sub-transient
dynamics in both d and q axes.

State variables
---------------
  x1 = delta   : rotor angle [rad]
  x2 = domega  : rotor speed deviation from ωs [rad/s]
  x3 = E_q_p   : d-axis transient voltage E'q [p.u.]
  x4 = E_d_p   : q-axis transient voltage E'd [p.u.]
  x5 = psi_1d  : d-axis sub-transient flux linkage [p.u.]
  x6 = psi_2q  : q-axis sub-transient flux linkage [p.u.]

ODEs (Anderson-Fouad formulation)
----------------------------------
  ddelta/dt  = domega
  ddomega/dt = (omega_s/(2H)) * (Pm - Pe - D*domega/omega_s)

  dE'q/dt  = (-E'q + Efd - (Xd  - X'd )*(Id - (X'd  - X''d )*
              (psi_1d + (X'd  - X''d )*Id) / (X'd  - X''d )^2)) / T'd0
           = (-E'q - (Xd - X'd)*Id + Efd) / T'd0        [simplified]

  dE'd/dt  = (-E'd + (Xq - X'q)*Iq) / T'q0

  dpsi_1d/dt = (-psi_1d + E'q - (X'd  - X''d)*Id) / T''d0
  dpsi_2q/dt = (-psi_2q - E'd - (X'q  - X''q)*Iq) / T''q0

Algebraic (sub-transient currents):
  E''q = psi_1d + (X'd  - X''d)*Id    (or directly from state)
  E''d = psi_2q - (X'q  - X''q)*Iq   (sign convention dependent on ref.)

  V*sin(delta) = E''q*... — actually use:
  Vd = -X''q * Iq  + Ra*Id + E'd_pp  (approximately, Ra=0 here)
  Vq =  X''d * Id  + Ra*Iq + E'q_pp

  For lossless infinite bus (Ra=0):
    V*sin(delta) ≈ E''q - X''d * Id      [q component]
    V*cos(delta) ≈ E''d + X''q * Iq      [d component] (sign varies by convention)

Simplified voltage equations (Park, d-q aligned with rotor):
  Vd = V * sin(delta)  = -X''q * Iq + E''d_pp  (using E''d = psi_2q)
  Vq = V * cos(delta)  =  X''d * Id + E''q_pp  (using E''q = psi_1d)

  => Id = (psi_1d - V*cos(delta)) / X''d
     Iq = (psi_2q + V*sin(delta)) / X''q   [sign varies; see note]

  (Using convention: Vd = V sin(delta), Vq = V cos(delta))

  Pe = E''q * Iq + E''d * Id + (X''d - X''q)*Id*Iq
     = psi_1d*Iq - psi_2q*Id          [simplified with sub-transient values]

Note on sign convention
-----------------------
Different textbooks use different sign conventions for d-q alignment.
Here we follow: q-axis leads d-axis by 90°, field is on d-axis,
and V is expressed as:
  Vd = V sin(δ),  Vq = V cos(δ)

Parameters
----------
  H        : inertia constant [s]
  D        : damping [p.u.]
  Xd, X'd, X''d   : d-axis sync/transient/sub-transient reactance [p.u.]
  Xq, X'q, X''q   : q-axis sync/transient/sub-transient reactance [p.u.]
  T'd0, T'q0       : open-circuit transient time constants [s]
  T''d0, T''q0     : open-circuit sub-transient time constants [s]
  V        : infinite bus voltage [p.u.]
  Efd      : field voltage [p.u.]
  Pm       : mechanical power [p.u.]
  f0       : nominal frequency [Hz]
  Xline    : network reactance [p.u.]

Usage
-----
  python ps_smib_6th_order.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals

# ── Default parameters (round-rotor type machine) ─────────────────────────────
DEFAULT_PARAMS = dict(
    H=5.0,       # inertia [s]
    D=2.0,       # damping [p.u.]
    Xd=1.81,     # d-axis synchronous reactance [p.u.]
    Xdp=0.30,    # d-axis transient reactance [p.u.]
    Xdpp=0.23,   # d-axis sub-transient reactance [p.u.]
    Xq=1.76,     # q-axis synchronous reactance [p.u.]
    Xqp=0.65,    # q-axis transient reactance [p.u.]
    Xqpp=0.25,   # q-axis sub-transient reactance [p.u.]
    Xline=0.40,  # line + transformer reactance [p.u.]
    Td0p=8.0,    # d-axis open-circuit transient T.C. [s]
    Tq0p=1.0,    # q-axis open-circuit transient T.C. [s]
    Td0pp=0.03,  # d-axis open-circuit sub-transient T.C. [s]
    Tq0pp=0.07,  # q-axis open-circuit sub-transient T.C. [s]
    V=1.0,       # infinite bus voltage [p.u.]
    Efd=1.5,     # field voltage [p.u.]
    Pm=0.8,      # mechanical power [p.u.]
    f0=50.0,     # nominal frequency [Hz]
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def currents(delta, psi_1d, psi_2q, V, Xdpp_tot, Xqpp_tot):
    """
    Sub-transient currents from flux linkages and voltage.

    psi_1d ≈ E''q (d-axis sub-transient voltage behind X''d)
    psi_2q ≈ -E''d (q-axis sub-transient flux, sign as per convention used)

    Id = (psi_1d - V*cos(delta)) / Xdpp_tot
    Iq = (psi_2q + V*sin(delta)) / Xqpp_tot
       sign: Vd=V sin(δ) and Vq=V cos(δ) frame.
    """
    Id = (psi_1d - V * np.cos(delta)) / Xdpp_tot
    Iq = (psi_2q + V * np.sin(delta)) / Xqpp_tot
    return Id, Iq


def electrical_power(psi_1d, psi_2q, Id, Iq):
    """
    Electrical air-gap power.
    Pe = E''q*Iq + E''d*Id + (X''d - X''q)*Id*Iq
    With E''q=psi_1d, E''d=-psi_2q (sign convention):
    Pe ≈ psi_1d*Iq - psi_2q*Id
    """
    return psi_1d * Iq - psi_2q * Id


def equilibrium_6th(p):
    """
    Iterate to find 6-state equilibrium.

    At steady-state (d()/dt = 0):
      E'q  = Efd - (Xd - Xdp_tot)*Id0
      E'd  = (Xq - Xqp_tot)*Iq0      (using q-axis transient eq.)
      psi_1d = E'q - (Xdp_tot - Xdpp_tot)*Id0
      psi_2q = -E'd - (Xqp_tot - Xqpp_tot)*Iq0  (sign as in ODE)
             [or +E'd depending on convention]
    """
    Xdpp_tot = p['Xdpp'] + p['Xline']
    Xqpp_tot = p['Xqpp'] + p['Xline']
    Xdp_tot  = p['Xdp']  + p['Xline']
    Xqp_tot  = p['Xqp']  + p['Xline']
    Xd_tot   = p['Xd']
    Xq_tot   = p['Xq']

    V = p['V']
    Pm = p['Pm']
    Efd = p['Efd']

    # Starting guess: use 3rd order equilibrium with Xdp_tot
    Eq_p = Efd
    delta = 0.3
    for _ in range(300):
        Id, Iq = currents(delta, Eq_p, 0.0, V, Xdp_tot, Xqp_tot)
        Ed_p   = (Xq_tot - Xqp_tot) * Iq
        psi_1d_new = Eq_p - (Xdp_tot - Xdpp_tot) * Id
        psi_2q_new = -Ed_p - (Xqp_tot - Xqpp_tot) * Iq
        Id2, Iq2 = currents(delta, psi_1d_new, psi_2q_new, V, Xdpp_tot, Xqpp_tot)
        Pe = electrical_power(psi_1d_new, psi_2q_new, Id2, Iq2)
        Eq_p_new = Efd - (Xd_tot - Xdp_tot) * Id2
        # Update delta from power balance
        Pmax_approx = Eq_p_new * V / Xdp_tot
        if Pm / Pmax_approx > 1.0:
            Pmax_approx = Pm * 1.01
        delta_new = np.arcsin(np.clip(Pm / Pmax_approx, -1, 1))
        if (abs(Eq_p_new - Eq_p) + abs(delta_new - delta)) < 1e-8:
            break
        Eq_p  = 0.5*Eq_p  + 0.5*Eq_p_new
        delta = 0.5*delta + 0.5*delta_new

    Id, Iq = currents(delta, psi_1d_new, psi_2q_new, V, Xdpp_tot, Xqpp_tot)
    return np.array([delta, 0.0, Eq_p_new, Ed_p, psi_1d_new, psi_2q_new])


def smib_6th_ode(t, x, p, fault=None):
    """6th order SMIB ODE."""
    delta, domega, Eq_p, Ed_p, psi_1d, psi_2q = x
    ws = omega_s(p['f0'])
    H  = p['H']
    D  = p['D']
    Xd = p['Xd'];   Xdp = p['Xdp'];   Xdpp = p['Xdpp']
    Xq = p['Xq'];   Xqp = p['Xqp'];   Xqpp = p['Xqpp']
    Xline = p['Xline']
    Td0p  = p['Td0p'];  Tq0p  = p['Tq0p']
    Td0pp = p['Td0pp']; Tq0pp = p['Tq0pp']
    V = p['V'];  Efd = p['Efd'];  Pm = p['Pm']

    Xdpp_tot = Xdpp + Xline
    Xqpp_tot = Xqpp + Xline
    Xdp_tot  = Xdp  + Xline
    Xqp_tot  = Xqp  + Xline

    if fault is not None and t < fault['clear_time']:
        # Three-phase fault → Pe = 0 (infinite impedance to bus)
        Pe = 0.0
        Id = (Eq_p - V * np.cos(delta)) / Xdp_tot
        Iq = V * np.sin(delta) / Xqp_tot
    else:
        Id, Iq = currents(delta, psi_1d, psi_2q, V, Xdpp_tot, Xqpp_tot)
        Pe = electrical_power(psi_1d, psi_2q, Id, Iq)

    ddelta   = domega
    ddomega  = (ws / (2.0 * H)) * (Pm - Pe - D * domega / ws)
    dEq_p    = (-Eq_p - (Xd  - Xdp_tot) * Id + Efd)    / Td0p
    dEd_p    = (-Ed_p + (Xq  - Xqp_tot) * Iq)           / Tq0p
    dpsi_1d  = (-psi_1d + Eq_p - (Xdp_tot - Xdpp_tot) * Id) / Td0pp
    dpsi_2q  = (-psi_2q - Ed_p - (Xqp_tot - Xqpp_tot) * Iq) / Tq0pp

    return [ddelta, ddomega, dEq_p, dEd_p, dpsi_1d, dpsi_2q]


def rk4_step(f, t, x, dt, **kw):
    k1 = np.array(f(t, x, **kw))
    k2 = np.array(f(t + dt/2, x + dt/2*k1, **kw))
    k3 = np.array(f(t + dt/2, x + dt/2*k2, **kw))
    k4 = np.array(f(t + dt,   x + dt*k3,   **kw))
    return x + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)


def simulate_6th(t_span, x0, p, dt=5e-4, fault=None):
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 6))
    X[0] = x0
    for i in range(1, len(t_arr)):
        X[i] = rk4_step(smib_6th_ode, t_arr[i-1], X[i-1], dt, p=p, fault=fault)
    return t_arr, X


def linearise_6th(p, x0, eps=1e-6):
    """
    Numerically compute 6x6 Jacobian A = df/dx at equilibrium x0.
    """
    x0 = np.array(x0, dtype=float)
    n = len(x0)
    A = np.zeros((n, n))
    f0 = np.array(smib_6th_ode(0, x0, p))
    for j in range(n):
        xp = x0.copy()
        xp[j] += eps
        fp = np.array(smib_6th_ode(0, xp, p))
        A[:, j] = (fp - f0) / eps
    return A


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_eigenvalue_spectrum(lam2, lam3, lam6):
    """Compare eigenvalue spectra of 2nd, 3rd, 6th order models."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)

    styles = [
        (lam2, 'steelblue',  'o', '2nd order (2 states)'),
        (lam3, 'seagreen',   's', '3rd order (+E\'q)'),
        (lam6, 'tomato',     'x', '6th order (full)'),
    ]
    for lam, col, mk, lbl in styles:
        ax.scatter(lam.real, lam.imag, color=col, marker=mk,
                   s=100, zorder=5, label=lbl, linewidths=2)

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('Eigenvalue Spectrum: 2nd vs 3rd vs 6th Order SMIB')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_time_domain_6th(p, x0, fault_clear=0.05, t_end=3.0):
    """Time-domain response — 6 states."""
    fault = dict(clear_time=fault_clear)
    t, X = simulate_6th([0, t_end], x0, p, fault=fault)

    state_labels = [
        ('δ [°]',         180/np.pi),
        ('Δω [rad/s]',    1.0),
        ("E'q [p.u.]",    1.0),
        ("E'd [p.u.]",    1.0),
        ('ψ₁d [p.u.]',   1.0),
        ('ψ₂q [p.u.]',   1.0),
    ]
    colors = ['steelblue', 'seagreen', 'tomato', 'orange', 'purple', 'brown']

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()

    for i, (ax, (lbl, sc), col) in enumerate(zip(axes, state_labels, colors)):
        ax.plot(t, X[:, i] * sc, color=col, lw=1.5)
        ax.axvline(fault_clear, color='r', ls=':', lw=0.8)
        ax.set_ylabel(lbl)
        ax.grid(True, alpha=0.3)

    for ax in axes[4:]:
        ax.set_xlabel('Time [s]')

    fig.suptitle('6th Order SMIB — Fault Clearing (subtransient dynamics visible)',
                 fontsize=12)
    plt.tight_layout()
    return fig


def plot_mode_types(lam6):
    """Annotate eigenvalues by mode type."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)

    # Sort by imaginary part
    lam_sorted = sorted(lam6, key=lambda l: abs(l.imag))
    mode_names = []
    mode_colors = []
    for l in lam_sorted:
        fi = abs(l.imag) / (2 * np.pi)
        if fi < 3:
            mode_names.append(f'EM / Field\n({fi:.2f} Hz)')
            mode_colors.append('steelblue')
        elif fi < 20:
            mode_names.append(f'Electrical\n({fi:.1f} Hz)')
            mode_colors.append('seagreen')
        else:
            mode_names.append(f'Sub-transient\n({fi:.0f} Hz)')
            mode_colors.append('tomato')

    for l, name, col in zip(lam_sorted, mode_names, mode_colors):
        if l.imag >= 0:   # plot only upper half
            ax.scatter(l.real, l.imag, color=col, s=120, zorder=5)
            ax.annotate(name, (l.real, l.imag),
                        textcoords='offset points', xytext=(8, 4),
                        fontsize=8, color=col)

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('6th Order SMIB — Mode Types')
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0], color='steelblue', marker='o', ls='', label='Electromechanical / Field'),
               Line2D([0],[0], color='seagreen',  marker='o', ls='', label='Electrical (transient)'),
               Line2D([0],[0], color='tomato',    marker='o', ls='', label='Sub-transient')]
    ax.legend(handles=handles)
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    print("=" * 60)
    print("SMIB 6th Order Model (Anderson-Fouad)")
    print("=" * 60)

    try:
        x0 = equilibrium_6th(p)
    except Exception as e:
        print(f"ERROR computing equilibrium: {e}")
        raise

    delta0, _, Eq0, Ed0, psi1d0, psi2q0 = x0
    print(f"\nEquilibrium:")
    print(f"  δ0     = {np.degrees(delta0):.2f}°")
    print(f"  E'q0   = {Eq0:.4f} p.u.")
    print(f"  E'd0   = {Ed0:.4f} p.u.")
    print(f"  ψ1d0   = {psi1d0:.4f} p.u.")
    print(f"  ψ2q0   = {psi2q0:.4f} p.u.")

    # 6th order A matrix (numerical Jacobian)
    A6 = linearise_6th(p, x0)
    lam6 = eigvals(A6)
    lam6 = np.array(sorted(lam6, key=lambda l: abs(l.imag), reverse=True))

    print(f"\n6th order eigenvalues:")
    for i, l in enumerate(lam6):
        if abs(l.imag) > 1e-4:
            wn = abs(l)
            zeta = -l.real / wn if wn > 0 else 0
            fHz = abs(l.imag) / (2*np.pi)
            print(f"  λ{i+1} = {l:.4f}   ωn={wn:.3f} rad/s, "
                  f"f={fHz:.3f} Hz, ζ={zeta:.4f}")
        else:
            tc = -1.0/l.real if l.real < 0 else float('inf')
            print(f"  λ{i+1} = {l.real:.4f}  (real, τ={tc:.3f} s)")

    # Comparison with 2nd and 3rd order
    from ps_smib_classical import linearise as lin2, modal_params as mp2
    from ps_smib_3rd_order  import (linearise_3rd, modal_analysis as ma3,
                                     equilibrium_3rd, DEFAULT_PARAMS as DP3)

    # Build equivalent 2nd and 3rd order params
    p3 = DP3.copy()
    p3.update({k: p[k] for k in ['H','D','Xd','V','Efd','Td0p','Pm','f0','Xline']})
    p3['X_d_p'] = p['Xdp']
    p3['Xline'] = p['Xline']

    try:
        A2, _, _, _ = lin2(H=p['H'], D=p['D'], Xs=p['Xdpp']+p['Xline'],
                            E_prime=psi1d0, V=p['V'], Pm=p['Pm'], f0=p['f0'])
        lam2, _, _, _ = mp2(A2)

        A3, _ = linearise_3rd(p3)
        lam3 = ma3(A3)
    except Exception:
        lam2 = np.array([])
        lam3 = np.array([])

    # Plots
    if len(lam2) and len(lam3):
        fig1 = plot_eigenvalue_spectrum(lam2, lam3, lam6)
    fig2 = plot_time_domain_6th(p, x0)
    fig3 = plot_mode_types(lam6)

    plt.show()
    return dict(A=A6, lam=lam6, x0=x0)


if __name__ == '__main__':
    main()
