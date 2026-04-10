"""
Phase 5 — SMIB + 3rd Order Machine + SEXS Exciter / AVR
=========================================================
Adds an Automatic Voltage Regulator (AVR) using the SEXS (Simplified
Exciter) model to the 3rd order SMIB.  This demonstrates how high AVR
gain can destabilise the electromechanical mode — motivating the PSS.

State variables
---------------
  x1 = delta   : rotor angle [rad]
  x2 = domega  : rotor speed deviation [rad/s]
  x3 = E'q     : d-axis transient voltage [p.u.]
  x4 = Efd     : field voltage (exciter output) [p.u.]

Machine: 3rd order (delta, domega, E'q) as in ps_smib_3rd_order.py
Exciter: SEXS simplified model (single first-order lag)

SEXS Exciter model
------------------
  dEfd/dt = (Ka * (Vref - Vt) - Efd) / Te

  Vt  = terminal voltage magnitude [p.u.]
  Ka  = AVR gain
  Te  = exciter time constant [s]
  Vref = voltage reference (set to Vt0 at operating point)

Terminal voltage (lossless infinite bus, round-rotor approximation):
  Vt^2 = (V*cos(delta) + X'd*Iq)^2 + (V*sin(delta) - X'd*Id)^2
       ≈ (Ra=0, simplified)
  or directly:
  Vt ≈ sqrt((E'q - X'd*Id)^2 + (X'q*Iq)^2)  (in d-q frame)

  Simplified (for linearisation-friendly Vt):
  Vd_t = -X'q * Iq  (d-component of terminal voltage)
  Vq_t =  E'q - X'd * Id  (q-component)
  Vt   = sqrt(Vd_t^2 + Vq_t^2)

where:
  Id = (E'q - V*cos(delta)) / X'd_tot
  Iq = V*sin(delta) / X'd_tot          [round-rotor: X'q ≈ X'd]

Linearised A matrix (4x4)
--------------------------
  A = [ 0,    1,    0,        0       ]
      [-Ks/M, -D/M, -Kq/M,   1/M     ]  (Kq = -dPe/dEq > 0 → decel)
      [K3E,   0,    K3,      -1/T'd0  ]  ... field voltage drives E'q
      [K5/Te, 0,    K6/Te,  -1/Te    ]

  (K3, K5, K6 are linearisation constants from Phillips-Heffron)

Key insight
-----------
  - High Ka → pole shifts right (destabilises electromechanical mode)
  - This is why PSS is needed: it adds damping signal to counter AVR

Parameters
----------
  H, D, Xd, X'd, Xline, V, Td0p, Pm, f0  : machine params (see 3rd order)
  Ka    : AVR gain
  Te    : exciter time constant [s]

Usage
-----
  python ps_exciter_avr.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals

# ── Default parameters ────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    H=5.0,
    D=2.0,
    Xd=1.8,
    X_d_p=0.3,
    Xq=1.8,      # round-rotor: Xq ≈ Xd
    X_q_p=0.3,
    Xline=0.5,
    Td0p=8.0,
    V=1.0,
    Pm=0.8,
    f0=50.0,
    Ka=50.0,    # AVR gain
    Te=0.3,     # exciter time constant [s]
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def machine_currents(delta, Eq_p, V, Xdp_tot, Xqp_tot):
    Id = (Eq_p - V * np.cos(delta)) / Xdp_tot
    Iq = V * np.sin(delta) / Xqp_tot
    return Id, Iq


def terminal_voltage(delta, Eq_p, V, Xdp_tot, Xqp_tot, Xd_tot, Xq_tot):
    """Terminal voltage magnitude Vt."""
    Id, Iq = machine_currents(delta, Eq_p, V, Xdp_tot, Xqp_tot)
    # In d-q frame (approximation):
    Vd_t = -Xq_tot * Iq   # (use X'q for simplification when Ra=0, X'q=X'_d)
    Vq_t = Eq_p - Xd_tot * Id
    # More accurate: use Xd, Xq for no-load version
    Vq_t2 = V * np.cos(delta) + Xd_tot * Id   # ← alternative
    Vd_t2 = V * np.sin(delta) - Xq_tot * Iq
    return np.sqrt(Vd_t2**2 + Vq_t2**2)


def equilibrium_avr(p):
    """
    Equilibrium for SMIB + 3rd order + AVR.

    Same as 3rd order equilibrium, then compute:
      Vt0  = terminal voltage at operating point
      Vref = Vt0 (AVR is initially at steady state)
      Efd0 = from 3rd order equilibrium (field equation at d(E'q)/dt=0)
    """
    from ps_smib_3rd_order import equilibrium_3rd, DEFAULT_PARAMS as DP3
    p3 = DP3.copy()
    p3.update({k: p[k] for k in ['H','D','Xd','X_d_p','Xline','V','Td0p','Pm','f0']})
    p3['Efd'] = 1.5  # initial guess; will be overridden

    # Compute equilibrium iteratively with self-consistent Efd
    Xdp_tot  = p['X_d_p'] + p['Xline']
    Xqp_tot  = p['X_q_p'] + p['Xline']
    Xd_tot   = p['Xd']
    Xq_tot   = p['Xq']
    V, Pm = p['V'], p['Pm']

    # 3rd order equil with Efd iterated from AVR condition
    p3['Efd'] = 1.5
    from ps_smib_3rd_order import equilibrium_3rd
    try:
        delta0, _, Eq0 = equilibrium_3rd(p3)
    except ValueError:
        raise

    Efd0 = Eq0 + (Xd_tot - Xdp_tot) * machine_currents(delta0, Eq0, V, Xdp_tot, Xdp_tot)[0]
    Vt0  = terminal_voltage(delta0, Eq0, V, Xdp_tot, Xqp_tot, Xd_tot, Xq_tot)
    Vref = Vt0   # AVR set point

    return np.array([delta0, 0.0, Eq0, Efd0]), Vref


def smib_avr_ode(t, x, p, Vref):
    """SMIB + 3rd order machine + SEXS exciter ODE."""
    delta, domega, Eq_p, Efd = x
    ws = omega_s(p['f0'])
    H, D = p['H'], p['D']
    Xdp_tot = p['X_d_p'] + p['Xline']
    Xqp_tot = p['X_q_p'] + p['Xline']
    Xd_tot  = p['Xd']
    Xq_tot  = p['Xq']
    Td0p = p['Td0p']
    V    = p['V']
    Pm   = p['Pm']
    Ka   = p['Ka']
    Te   = p['Te']

    Id, Iq = machine_currents(delta, Eq_p, V, Xdp_tot, Xqp_tot)
    Pe     = Eq_p * Iq       # simplified round-rotor

    ddelta  = domega
    ddomega = (ws / (2.0*H)) * (Pm - Pe - D*domega/ws)
    dEq_p   = (-Eq_p - (Xd_tot - Xdp_tot)*Id + Efd) / Td0p

    Vt      = terminal_voltage(delta, Eq_p, V, Xdp_tot, Xqp_tot, Xd_tot, Xq_tot)
    dEfd    = (Ka * (Vref - Vt) - Efd) / Te

    return [ddelta, ddomega, dEq_p, dEfd]


def rk4_step(f, t, x, dt, **kw):
    k1 = np.array(f(t, x, **kw))
    k2 = np.array(f(t+dt/2, x+dt/2*k1, **kw))
    k3 = np.array(f(t+dt/2, x+dt/2*k2, **kw))
    k4 = np.array(f(t+dt,   x+dt*k3,   **kw))
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def simulate_avr(t_span, x0, p, Vref, dt=1e-3, fault=None):
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 4))
    X[0] = x0
    for i in range(1, len(t_arr)):
        x_cur = X[i-1].copy()
        if fault is not None and t_arr[i-1] < fault['clear_time']:
            # During fault: Pe=0 (override in ODE is handled by large Xs)
            x_cur_fault = x_cur.copy()
            X[i] = rk4_step(smib_avr_ode, t_arr[i-1], x_cur_fault, dt,
                             p=p, Vref=Vref)
        else:
            X[i] = rk4_step(smib_avr_ode, t_arr[i-1], x_cur, dt,
                             p=p, Vref=Vref)
    return t_arr, X


def linearise_avr_numerical(p, x0, Vref, eps=1e-6):
    """Numerical Jacobian of the 4-state system."""
    x0 = np.array(x0, dtype=float)
    n = len(x0)
    A = np.zeros((n, n))
    f0 = np.array(smib_avr_ode(0, x0, p, Vref))
    for j in range(n):
        xp = x0.copy()
        xp[j] += eps
        fp = np.array(smib_avr_ode(0, xp, p, Vref))
        A[:, j] = (fp - f0) / eps
    return A


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_ka_root_locus(p, x0, Vref):
    """Root locus as AVR gain Ka increases."""
    Ka_vals = np.linspace(0.1, 200, 100)
    all_lam = []
    for Ka in Ka_vals:
        p2 = p.copy()
        p2['Ka'] = Ka
        try:
            A = linearise_avr_numerical(p2, x0, Vref)
            lam = sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True)
            all_lam.append(lam)
        except Exception:
            all_lam.append([np.nan]*4)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(0, color='k', lw=0.8)
    ax.axvline(0, color='r', ls='--', lw=0.8, alpha=0.5, label='Stability boundary')

    cmap = plt.cm.plasma
    for i, (Ka, lam) in enumerate(zip(Ka_vals, all_lam)):
        col = cmap(i / len(Ka_vals))
        for l in lam:
            if not np.isnan(l) and l.imag >= 0:
                ax.scatter(l.real, l.imag, color=col, s=20, alpha=0.8)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(Ka_vals[0], Ka_vals[-1]))
    plt.colorbar(sm, ax=ax, label='AVR gain $K_a$')

    # Mark unstable crossings
    for i, (Ka, lam) in enumerate(zip(Ka_vals, all_lam)):
        for l in lam:
            if not np.isnan(l) and l.real > 0 and abs(l.imag) > 0.5:
                ax.scatter(l.real, l.imag, color='red', s=40, zorder=10,
                           marker='*')
                break

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('Root Locus vs AVR Gain $K_a$ (without PSS)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_avr_time_domain(p, x0, Vref, t_end=10.0):
    """Compare response: no AVR vs moderate AVR vs high-gain AVR."""
    fault = dict(clear_time=0.1)
    results = []
    labels  = []

    for Ka in [0.0, 20.0, p['Ka']]:
        p2 = p.copy()
        p2['Ka'] = Ka
        t, X = simulate_avr([0, t_end], x0, p2, Vref)
        results.append((t, X))
        labels.append(f"$K_a$ = {Ka:.0f}")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    colors = ['steelblue', 'seagreen', 'tomato']

    for (t, X), lbl, col in zip(results, labels, colors):
        axes[0].plot(t, np.degrees(X[:, 0]), color=col, lw=1.5, label=lbl)
        axes[1].plot(t, X[:, 2], color=col, lw=1.5, label=lbl)

    axes[0].set_ylabel('Rotor angle δ [°]')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[1].set_ylabel("Transient EMF E'q [p.u.]")
    axes[1].set_xlabel('Time [s]')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle('SMIB + AVR: Effect of Gain $K_a$ on Dynamics', fontsize=12)
    plt.tight_layout()
    return fig


def plot_eigenvalue_avr(p, x0, Vref):
    """Show eigenvalue shift: no AVR → with AVR."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='r', ls='--', lw=0.8, alpha=0.4)

    configs = [(0.0, 'steelblue', 'o', 'No AVR ($K_a=0$)'),
               (p['Ka'], 'tomato', 'x', f"With AVR ($K_a={p['Ka']:.0f}$)")]

    for Ka, col, mk, lbl in configs:
        p2 = p.copy()
        p2['Ka'] = Ka
        try:
            A = linearise_avr_numerical(p2, x0, Vref)
            lam = np.array(sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True))
            ax.scatter(lam.real, lam.imag, color=col, marker=mk, s=120,
                       zorder=5, label=lbl, linewidths=2.5)
            for l in lam:
                ax.annotate(f'  {l:.3f}', (l.real, l.imag), fontsize=8, color=col)
        except Exception:
            pass

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('SMIB + AVR: Eigenvalue Shift')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    print("=" * 60)
    print("SMIB + 3rd Order Machine + SEXS AVR")
    print("=" * 60)
    print(f"  Ka = {p['Ka']:.1f},  Te = {p['Te']:.3f} s")

    try:
        x0, Vref = equilibrium_avr(p)
    except Exception as e:
        print(f"ERROR: {e}")
        return

    delta0, _, Eq0, Efd0 = x0
    print(f"\nEquilibrium:")
    print(f"  δ0   = {np.degrees(delta0):.2f}°")
    print(f"  E'q0 = {Eq0:.4f} p.u.")
    print(f"  Efd0 = {Efd0:.4f} p.u.")
    print(f"  Vref = {Vref:.4f} p.u.")

    A = linearise_avr_numerical(p, x0, Vref)
    lam = np.array(sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True))

    print(f"\nEigenvalues (with AVR Ka={p['Ka']:.0f}):")
    for i, l in enumerate(lam):
        stable = "stable" if l.real < 0 else "UNSTABLE"
        if abs(l.imag) > 1e-4:
            wn = abs(l); zeta = -l.real/wn
            print(f"  λ{i+1} = {l:.4f}   ωn={wn:.3f} rad/s, ζ={zeta:.3f} [{stable}]")
        else:
            print(f"  λ{i+1} = {l.real:.4f}  [{stable}]")

    fig1 = plot_eigenvalue_avr(p, x0, Vref)
    fig2 = plot_ka_root_locus(p, x0, Vref)
    fig3 = plot_avr_time_domain(p, x0, Vref)
    plt.show()
    return dict(A=A, lam=lam, x0=x0, Vref=Vref)


if __name__ == '__main__':
    main()
