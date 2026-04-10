"""
Phase 1 — SMIB Classical Model (2nd order)
==========================================
Single Machine Infinite Bus with the classical (constant-flux) synchronous
machine model.  This is the simplest model that captures the
electromechanical oscillation mode.

State variables
---------------
  x1 = delta  : rotor angle deviation from synchronous reference [rad]
  x2 = domega : rotor speed deviation from synchronous speed [rad/s]

Nonlinear ODEs (per-unit, with omega_s = 2*pi*f0)
--------------------------------------------------
  d(delta)/dt  = domega
  d(domega)/dt = (omega_s / (2*H)) * (Pm - Pe - D * domega / omega_s)

  Pe = (E_prime * V / Xs) * sin(delta)   [electrical power, p.u.]

Linearised around equilibrium (delta0, domega=0)
------------------------------------------------
  A = [  0,         1     ]
      [ -Ks/M,    -D/M    ]

  M  = 2*H / omega_s      [inertia constant, s^2/rad]
  Ks = (E_prime*V/Xs)*cos(delta0)   [synchronising coefficient, p.u./rad]

  Eigenvalues:  lambda = -D/(2M) +/- j*sqrt(Ks/M - (D/(2M))^2)
  Natural freq: omega_n = sqrt(Ks/M)     [rad/s]
  Damping ratio: zeta   = D / (2*sqrt(Ks*M))

Parameters (all in p.u. unless stated)
---------------------------------------
  H        : inertia constant [s]
  D        : damping coefficient [p.u. torque / p.u. speed]
  Xs       : total reactance (X'd + X_line) [p.u.]
  E_prime  : machine internal voltage behind Xs [p.u.]
  V        : infinite bus voltage [p.u.]
  Pm       : mechanical power = Pe at equilibrium [p.u.]
  f0       : nominal frequency [Hz]  (50 or 60 Hz)

Usage
-----
  python ps_smib_classical.py

Produces
--------
  - Console output: equilibrium, A matrix, eigenvalues, ωn, ζ
  - Matplotlib figures:
      1. Power-angle curve with operating point
      2. Eigenvalue locus on complex plane
      3. Time-domain: fault-clearing simulation
      4. Parameter sweep: ωn and ζ vs H, D, Xs, Pe0
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eigvals

# ── Default parameters ────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    H=5.0,         # inertia constant [s]
    D=2.0,         # damping [p.u.]
    Xs=0.8,        # total reactance [p.u.]
    E_prime=1.05,  # internal voltage [p.u.]
    V=1.0,         # infinite bus voltage [p.u.]
    Pm=0.8,        # mechanical power (= Pe0 at equilibrium) [p.u.]
    f0=50.0,       # nominal frequency [Hz]
)


# ── Model helpers ─────────────────────────────────────────────────────────────

def omega_s(f0):
    """Synchronous angular speed [rad/s]."""
    return 2.0 * np.pi * f0


def inertia_M(H, f0):
    """Inertia coefficient M = 2H/omega_s [s^2/rad]."""
    return 2.0 * H / omega_s(f0)


def Pe_nonlinear(delta, E_prime, V, Xs):
    """Electrical power [p.u.] — nonlinear power-angle relationship."""
    return (E_prime * V / Xs) * np.sin(delta)


def equilibrium(Pm, E_prime, V, Xs):
    """
    Solve for equilibrium rotor angle delta0.

    Pe(delta0) = Pm  =>  delta0 = arcsin(Pm * Xs / (E_prime * V))

    Returns (delta0_stable, delta0_unstable) in radians.
    Raises ValueError if no equilibrium exists (Pm > Pmax).
    """
    Pmax = E_prime * V / Xs
    if Pm > Pmax:
        raise ValueError(
            f"No equilibrium: Pm={Pm:.3f} > Pmax={Pmax:.3f}. "
            "Reduce Pm or increase E_prime/V/Xs."
        )
    delta_stable   = np.arcsin(Pm / Pmax)            # 0 < delta0 < pi/2
    delta_unstable = np.pi - delta_stable             # pi/2 < delta0 < pi
    return delta_stable, delta_unstable


def synchronising_coeff(delta0, E_prime, V, Xs):
    """Ks = dPe/ddelta evaluated at delta0 [p.u./rad]."""
    return (E_prime * V / Xs) * np.cos(delta0)


def linearise(H, D, Xs, E_prime, V, Pm, f0):
    """
    Build the 2x2 A matrix for the linearised SMIB.

    Returns
    -------
    A       : (2,2) ndarray
    delta0  : equilibrium angle [rad]
    Ks      : synchronising coefficient [p.u./rad]
    M       : inertia coefficient [s^2/rad]
    """
    delta0, _ = equilibrium(Pm, E_prime, V, Xs)
    Ks = synchronising_coeff(delta0, E_prime, V, Xs)
    M  = inertia_M(H, f0)
    A = np.array([
        [0.0,    1.0   ],
        [-Ks/M, -D/M   ],
    ])
    return A, delta0, Ks, M


def modal_params(A):
    """
    Compute natural frequency and damping ratio from 2x2 A matrix.

    Returns
    -------
    lam     : complex eigenvalues (pair)
    omega_n : natural frequency [rad/s]
    zeta    : damping ratio
    freq_Hz : natural frequency [Hz]
    """
    lam = eigvals(A)
    # Sort so conjugate pair is first
    lam = sorted(lam, key=lambda l: abs(l.imag), reverse=True)
    lam = np.array(lam)
    sigma = -lam[0].real                    # should be positive for stable
    omega_d = abs(lam[0].imag)              # damped frequency
    omega_n = np.sqrt(sigma**2 + omega_d**2)
    zeta = sigma / omega_n if omega_n > 0 else 0.0
    freq_Hz = omega_n / (2.0 * np.pi)
    return lam, omega_n, zeta, freq_Hz


# ── Nonlinear time-domain simulation ─────────────────────────────────────────

def smib_ode(t, x, H, D, Xs, E_prime, V, Pm, f0, fault=None):
    """
    Nonlinear SMIB ODE.

    Parameters
    ----------
    fault : dict with keys 'Xs_fault' and 'clear_time', or None.
            During fault: Xs is replaced by Xs_fault (often inf => Pe=0).
    """
    delta, domega = x
    ws = omega_s(f0)
    M  = inertia_M(H, f0)

    if fault is not None and t < fault['clear_time']:
        Xs_eff = fault.get('Xs_fault', 1e9)   # faulted reactance
    else:
        Xs_eff = Xs

    Pe = Pe_nonlinear(delta, E_prime, V, Xs_eff)
    ddelta  = domega
    ddomega = (ws / (2.0 * H)) * (Pm - Pe - D * domega / ws)
    return [ddelta, ddomega]


def rk4_step(f, t, x, dt, **kwargs):
    k1 = np.array(f(t,           x,            **kwargs))
    k2 = np.array(f(t + dt/2,    x + dt/2*k1,  **kwargs))
    k3 = np.array(f(t + dt/2,    x + dt/2*k2,  **kwargs))
    k4 = np.array(f(t + dt,      x + dt*k3,    **kwargs))
    return x + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)


def simulate(t_span, x0, H, D, Xs, E_prime, V, Pm, f0,
             dt=1e-3, fault=None):
    """
    Integrate SMIB nonlinear ODE using RK4.

    Returns
    -------
    t : (N,) time array
    X : (N, 2) state array [delta, domega]
    """
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 2))
    X[0] = x0
    for i in range(1, len(t_arr)):
        X[i] = rk4_step(smib_ode, t_arr[i-1], X[i-1], dt,
                         H=H, D=D, Xs=Xs, E_prime=E_prime,
                         V=V, Pm=Pm, f0=f0, fault=fault)
    return t_arr, X


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_power_angle(p, delta0):
    """Figure 1: Power-angle curve with operating point marked."""
    Pmax = p['E_prime'] * p['V'] / p['Xs']
    delta_arr = np.linspace(0, np.pi, 500)
    Pe_arr    = Pmax * np.sin(delta_arr)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.degrees(delta_arr), Pe_arr, 'b-', lw=2, label='$P_e(\\delta)$')
    ax.axhline(p['Pm'], color='r', ls='--', label=f"$P_m$ = {p['Pm']:.2f} p.u.")
    ax.axvline(np.degrees(delta0), color='g', ls=':', label=f"$\\delta_0$ = {np.degrees(delta0):.1f}°")
    ax.scatter([np.degrees(delta0)], [p['Pm']], color='k', zorder=5, s=80)
    ax.set_xlabel('Rotor angle δ [degrees]')
    ax.set_ylabel('Power [p.u.]')
    ax.set_title('SMIB Power-Angle Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 180)
    ax.set_ylim(0, Pmax * 1.1)
    plt.tight_layout()
    return fig


def plot_eigenvalue(lam, omega_n, zeta):
    """Figure 2: Eigenvalue pair on complex plane with ωn circle."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axhline(0, color='k', lw=0.8)
    ax.axvline(0, color='k', lw=0.8)

    # Constant-ωn circle
    theta = np.linspace(0, 2*np.pi, 300)
    ax.plot(omega_n*np.cos(theta), omega_n*np.sin(theta),
            'b--', lw=1, alpha=0.4, label=f'$\\omega_n$ = {omega_n:.3f} rad/s')

    # Eigenvalues
    ax.scatter(lam.real, lam.imag, color='r', s=100, zorder=5,
               label=f'Eigenvalues\n$\\zeta$={zeta:.3f}')
    for l in lam:
        ax.annotate(f'  {l:.3f}', (l.real, l.imag), fontsize=8)

    ax.set_xlabel('Real part $\\sigma$ [rad/s]')
    ax.set_ylabel('Imaginary part $j\\omega$ [rad/s]')
    ax.set_title('Electromechanical Mode — Pole Map')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout()
    return fig


def plot_time_domain(p, delta0, fault_clear=0.1, t_end=5.0):
    """Figure 3: Fault-clearing simulation — delta and speed deviation."""
    fault = dict(Xs_fault=1e9, clear_time=fault_clear)
    x0 = np.array([delta0, 0.0])

    t, X = simulate([0, t_end], x0,
                    p['H'], p['D'], p['Xs'],
                    p['E_prime'], p['V'], p['Pm'], p['f0'],
                    fault=fault)

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].plot(t, np.degrees(X[:, 0]), 'b-')
    axes[0].axhline(np.degrees(delta0), color='k', ls='--', lw=0.8, label='$\\delta_0$')
    axes[0].axvline(fault_clear, color='r', ls=':', lw=1, label='Fault cleared')
    axes[0].set_ylabel('Rotor angle δ [°]')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, X[:, 1], 'g-')
    axes[1].axhline(0, color='k', ls='--', lw=0.8)
    axes[1].axvline(fault_clear, color='r', ls=':', lw=1)
    axes[1].set_ylabel('Speed deviation Δω [rad/s]')
    axes[1].set_xlabel('Time [s]')
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f'SMIB Fault-Clearing Simulation  '
                 f'(fault cleared at t={fault_clear} s)', fontsize=11)
    plt.tight_layout()
    return fig


def plot_parameter_sweep(p):
    """Figure 4: Sweep H, D, Xs, Pe0 — show effect on ωn and ζ."""
    def get_modal(H, D, Xs, Pm):
        try:
            A, _, _, _ = linearise(H, D, Xs, p['E_prime'], p['V'], Pm, p['f0'])
            _, omega_n, zeta, _ = modal_params(A)
            return omega_n, zeta
        except ValueError:
            return np.nan, np.nan

    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    axes = axes.reshape(2, 4)

    sweeps = [
        ('H [s]',         np.linspace(1, 15, 80),
         lambda v: get_modal(v, p['D'], p['Xs'], p['Pm'])),
        ('D [p.u.]',      np.linspace(0, 10, 80),
         lambda v: get_modal(p['H'], v, p['Xs'], p['Pm'])),
        ('Xs [p.u.]',     np.linspace(0.2, 2.0, 80),
         lambda v: get_modal(p['H'], p['D'], v, p['Pm'])),
        ('$P_{e0}$ [p.u.]', np.linspace(0.05, 0.95 * p['E_prime']*p['V']/p['Xs'], 80),
         lambda v: get_modal(p['H'], p['D'], p['Xs'], v)),
    ]

    colors = ['steelblue', 'tomato', 'seagreen', 'darkorange']
    for col, (xlabel, xarr, func) in enumerate(sweeps):
        results = [func(v) for v in xarr]
        wn_arr  = [r[0] for r in results]
        zeta_arr = [r[1] for r in results]

        ax_wn   = axes[0, col]
        ax_zeta = axes[1, col]

        ax_wn.plot(xarr, wn_arr, color=colors[col], lw=2)
        ax_wn.set_ylabel('$\\omega_n$ [rad/s]' if col == 0 else '')
        ax_wn.set_title(xlabel)
        ax_wn.grid(True, alpha=0.3)

        ax_zeta.plot(xarr, zeta_arr, color=colors[col], lw=2, ls='--')
        ax_zeta.axhline(0.05, color='k', ls=':', lw=0.8, label='5% target')
        ax_zeta.set_ylabel('Damping ratio ζ' if col == 0 else '')
        ax_zeta.set_xlabel(xlabel)
        ax_zeta.grid(True, alpha=0.3)
        if col == 0:
            ax_zeta.legend(fontsize=7)

    fig.suptitle('Electromechanical Mode: Parameter Influence on $\\omega_n$ and $\\zeta$',
                 fontsize=12)
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    print("=" * 60)
    print("SMIB Classical Model — 2nd Order")
    print("=" * 60)
    print(f"  H      = {p['H']:.2f} s")
    print(f"  D      = {p['D']:.2f} p.u.")
    print(f"  Xs     = {p['Xs']:.3f} p.u.")
    print(f"  E'     = {p['E_prime']:.3f} p.u.")
    print(f"  V      = {p['V']:.3f} p.u.")
    print(f"  Pm     = {p['Pm']:.3f} p.u.")
    print(f"  f0     = {p['f0']:.1f} Hz")

    Pmax = p['E_prime'] * p['V'] / p['Xs']
    print(f"\nDerived:")
    print(f"  Pmax   = {Pmax:.3f} p.u.")

    # Equilibrium
    try:
        delta0, delta_u = equilibrium(p['Pm'], p['E_prime'], p['V'], p['Xs'])
    except ValueError as e:
        print(f"\nERROR: {e}")
        return

    print(f"  δ0     = {np.degrees(delta0):.2f}° (stable)")
    print(f"  δu     = {np.degrees(delta_u):.2f}° (unstable)")

    # Linearisation
    A, _, Ks, M = linearise(**{k: p[k] for k in ['H','D','Xs','E_prime','V','Pm','f0']})
    print(f"\nLinearised A matrix:")
    print(f"  [[{A[0,0]:8.4f},  {A[0,1]:8.4f}],")
    print(f"   [{A[1,0]:8.4f},  {A[1,1]:8.4f}]]")
    print(f"  M  = {M:.5f} s²/rad")
    print(f"  Ks = {Ks:.5f} p.u./rad")

    # Modal parameters
    lam, omega_n, zeta, freq_Hz = modal_params(A)
    print(f"\nElectromechanical mode:")
    print(f"  λ      = {lam[0]:.4f} ,  {lam[1]:.4f}")
    print(f"  ωn     = {omega_n:.4f} rad/s  ({freq_Hz:.4f} Hz)")
    print(f"  ζ      = {zeta:.4f}")
    sigma = -lam[0].real
    print(f"  σ      = {sigma:.4f} rad/s  (decay rate)")
    print(f"  τ      = {1/sigma:.2f} s       (time constant)")

    stability = "STABLE" if all(l.real < 0 for l in lam) else "UNSTABLE"
    print(f"\n  System is {stability}")

    # Plots
    fig1 = plot_power_angle(p, delta0)
    fig2 = plot_eigenvalue(lam, omega_n, zeta)
    fig3 = plot_time_domain(p, delta0)
    fig4 = plot_parameter_sweep(p)

    plt.show()
    return dict(delta0=delta0, A=A, lam=lam, omega_n=omega_n, zeta=zeta,
                freq_Hz=freq_Hz, Ks=Ks, M=M)


if __name__ == '__main__':
    main()
