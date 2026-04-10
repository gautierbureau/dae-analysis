"""
Phase 6 — SMIB + AVR + PSS (Power System Stabilizer)
======================================================
Adds a Power System Stabilizer (PSS) to the SMIB + AVR system.
The PSS provides supplementary damping by sensing speed deviation
and injecting a phase-compensated signal into the AVR.

PSS structure (classic two-stage lead-lag + washout)
------------------------------------------------------
  Input:  u = Δω  (speed deviation)

  Stage 0 – Washout filter (high-pass, removes DC):
    x_w_dot = (Ks*u - x_w) / Tw
    y_w     = Ks*u - x_w          (output ≈ Ks*u for frequencies >> 1/Tw)

  Stage 1 – Lead-lag 1:
    x1_dot  = (y_w  - x1) / T2
    y1      = x1 + T1/T2*(y_w - x1) = (T1/T2 - 1)*x1 + T1/T2*y_w

  Stage 2 – Lead-lag 2:
    x2_dot  = (y1 - x2) / T4
    y2      = x2 + T3/T4*(y1 - x2)

  Output: VPSS = y2  (added to AVR Vref)

  PSS parameters:
    Ks : PSS gain
    Tw : washout time constant (typically 5–10 s)
    T1, T2 : lead-lag time constants (stage 1)
    T3, T4 : lead-lag time constants (stage 2)

Combined state vector (7 states total)
----------------------------------------
  Machine:   [delta, domega, E'q]        (3rd order)
  Exciter:   [Efd]                        (SEXS)
  PSS:       [x_w, x1, x2]              (washout + 2× lead-lag)

Total: 7 states

PSS tuning principle
--------------------
  The lead-lag compensators provide phase advance to counter the phase
  lag introduced by the machine + exciter around the electromechanical
  mode frequency ωem.

  Phase advance per stage: φ = arctan(T1*ωem) - arctan(T2*ωem)

  Choose T1/T2 such that total advance compensates the machine lag
  (typically 30–60° per stage).  Then increase Ks until target ζ > 5%.

Parameters
----------
  (Machine + AVR as in ps_exciter_avr.py)
  Ks : PSS gain
  Tw : washout time constant [s]
  T1, T2 : stage-1 lead-lag time constants [s]
  T3, T4 : stage-2 lead-lag time constants [s]

Usage
-----
  python ps_pss.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals

# ── Default parameters ────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    # Machine
    H=5.0, D=2.0,
    Xd=1.8, X_d_p=0.3, Xq=1.8, X_q_p=0.3,
    Xline=0.5, Td0p=8.0,
    V=1.0, Pm=0.8, f0=50.0,
    # AVR
    Ka=50.0, Te=0.3,
    # PSS
    Ks=5.0,   # PSS gain
    Tw=10.0,  # washout time constant [s]
    T1=0.15,  # lead-lag stage 1 — lead time constant [s]
    T2=0.04,  # lead-lag stage 1 — lag time constant [s]
    T3=0.15,  # lead-lag stage 2 — lead time constant [s]
    T4=0.04,  # lead-lag stage 2 — lag time constant [s]
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def get_avr_equilibrium(p):
    """Reuse AVR equilibrium computation."""
    from ps_exciter_avr import equilibrium_avr
    return equilibrium_avr(p)


def smib_pss_ode(t, x, p, Vref):
    """
    7-state ODE: SMIB 3rd order + SEXS AVR + 2-stage PSS.

    States: [delta, domega, Eq_p, Efd, x_w, x1, x2]
    """
    delta, domega, Eq_p, Efd, x_w, x1, x2 = x

    ws   = omega_s(p['f0'])
    H, D = p['H'], p['D']
    Xdp_tot = p['X_d_p'] + p['Xline']
    Xqp_tot = p['X_q_p'] + p['Xline']
    Xd_tot  = p['Xd']
    Xq_tot  = p['Xq']
    Td0p    = p['Td0p']
    V, Pm   = p['V'], p['Pm']
    Ka, Te  = p['Ka'], p['Te']
    Ks, Tw  = p['Ks'], p['Tw']
    T1, T2  = p['T1'], p['T2']
    T3, T4  = p['T3'], p['T4']

    # Machine
    Id = (Eq_p - V * np.cos(delta)) / Xdp_tot
    Iq = V * np.sin(delta) / Xqp_tot
    Pe = Eq_p * Iq

    ddelta  = domega
    ddomega = (ws / (2.0*H)) * (Pm - Pe - D*domega/ws)
    dEq_p   = (-Eq_p - (Xd_tot - Xdp_tot)*Id + Efd) / Td0p

    # Terminal voltage
    Vd_t = V * np.sin(delta) - Xq_tot * Iq
    Vq_t = V * np.cos(delta) + Xd_tot * Id
    Vt   = np.sqrt(Vd_t**2 + Vq_t**2)

    # PSS states
    u = domega                                # PSS input: speed deviation
    y_w   = Ks * u - x_w                     # washout output
    dx_w  = (Ks * u - x_w) / Tw

    y1    = x1 + (T1/T2) * (y_w - x1)        # = (1 - T2/T1)*x1 + (T1/T2)*y_w ... wait
    # Correct lead-lag output: y = (1 + sT1)/(1 + sT2) * input
    # State: x1_dot = (u_in - x1)/T2,  y1 = x1 + T1*(u_in - x1)/T2
    y1    = x1 * (1.0 - T1/T2) + (T1/T2) * y_w
    dx1   = (y_w - x1) / T2

    y2    = x2 * (1.0 - T3/T4) + (T3/T4) * y1
    dx2   = (y1 - x2) / T4

    VPSS  = y2   # PSS output added to AVR

    # Exciter with PSS
    dEfd  = (Ka * (Vref + VPSS - Vt) - Efd) / Te

    return [ddelta, ddomega, dEq_p, dEfd, dx_w, dx1, dx2]


def linearise_pss_numerical(p, x0, Vref, eps=1e-6):
    """Numerical 7x7 Jacobian."""
    x0 = np.array(x0, dtype=float)
    n  = len(x0)
    A  = np.zeros((n, n))
    f0 = np.array(smib_pss_ode(0, x0, p, Vref))
    for j in range(n):
        xp = x0.copy()
        xp[j] += eps
        fp = np.array(smib_pss_ode(0, xp, p, Vref))
        A[:, j] = (fp - f0) / eps
    return A


def rk4_step(f, t, x, dt, **kw):
    k1 = np.array(f(t, x, **kw))
    k2 = np.array(f(t+dt/2, x+dt/2*k1, **kw))
    k3 = np.array(f(t+dt/2, x+dt/2*k2, **kw))
    k4 = np.array(f(t+dt,   x+dt*k3,   **kw))
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def simulate_pss(t_span, x0_7, p, Vref, dt=1e-3):
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 7))
    X[0] = x0_7
    for i in range(1, len(t_arr)):
        X[i] = rk4_step(smib_pss_ode, t_arr[i-1], X[i-1], dt, p=p, Vref=Vref)
    return t_arr, X


def pss_phase_at_freq(p, omega_em):
    """
    Total phase advance of the PSS lead-lag network at ωem [rad/s].
    Used for tuning guidance.
    """
    T1, T2 = p['T1'], p['T2']
    T3, T4 = p['T3'], p['T4']
    phi1 = np.arctan(T1 * omega_em) - np.arctan(T2 * omega_em)
    phi2 = np.arctan(T3 * omega_em) - np.arctan(T4 * omega_em)
    return np.degrees(phi1 + phi2)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_eigenvalue_comparison(p):
    """Compare eigenvalues: no AVR / AVR only / AVR+PSS."""
    from ps_exciter_avr import equilibrium_avr, linearise_avr_numerical

    x0_4, Vref = equilibrium_avr(p)
    # Extended to 7 states for PSS (PSS states = 0 at equilibrium)
    x0_7 = np.concatenate([x0_4, [0.0, 0.0, 0.0]])

    configs = [
        ('No AVR',          dict(**p, Ka=0.0)),
        ('AVR, no PSS',     p),
        ('AVR + PSS',       p),   # will use 7-state for PSS
    ]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='r', ls='--', lw=0.8, alpha=0.4, label='Im. axis (stability boundary)')

    markers = ['o', 's', 'x']
    colors  = ['steelblue', 'seagreen', 'tomato']

    for (lbl, p_cfg), mk, col in zip(configs, markers, colors):
        try:
            if 'PSS' in lbl:
                A = linearise_pss_numerical(p_cfg, x0_7, Vref)
            else:
                x0_4_cfg, Vref_cfg = equilibrium_avr(p_cfg)
                A = linearise_avr_numerical(p_cfg, x0_4_cfg, Vref_cfg)
            lam = np.array(sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True))
            ax.scatter(lam.real, lam.imag, marker=mk, color=col, s=120,
                       linewidths=2.5, zorder=5, label=lbl)
            for l in lam:
                if abs(l.imag) > 0.5:
                    ax.annotate(f' {l:.3f}', (l.real, l.imag), fontsize=7, color=col)
        except Exception as e:
            print(f"  Warning ({lbl}): {e}")

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('Eigenvalue Comparison: No AVR / AVR / AVR+PSS')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_ks_root_locus(p, x0_7, Vref):
    """Root locus as PSS gain Ks increases."""
    Ks_vals = np.linspace(0.0, 30.0, 80)
    all_lam = []
    for Ks in Ks_vals:
        p2 = p.copy()
        p2['Ks'] = Ks
        try:
            A = linearise_pss_numerical(p2, x0_7, Vref)
            lam = sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True)
            all_lam.append(lam)
        except Exception:
            all_lam.append([np.nan]*7)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='r', ls='--', lw=0.8, alpha=0.4, label='Stability boundary')

    cmap = plt.cm.RdYlGn
    for i, (Ks, lam) in enumerate(zip(Ks_vals, all_lam)):
        col = cmap(i / len(Ks_vals))
        for l in lam:
            if not np.isnan(l) and abs(l.imag) > 0.1:
                ax.scatter(l.real, l.imag, color=col, s=20, alpha=0.8)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(Ks_vals[0], Ks_vals[-1]))
    plt.colorbar(sm, ax=ax, label='PSS gain $K_s$')
    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('Root Locus vs PSS Gain $K_s$')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_time_domain_pss(p, x0_7, Vref, t_end=10.0):
    """Compare: no PSS vs with PSS — step in Vref."""
    results = []
    labels  = []

    for Ks, lbl in [(0.0, 'No PSS'), (p['Ks'], f"PSS ($K_s={p['Ks']:.0f}$)")]:
        p2 = p.copy()
        p2['Ks'] = Ks
        # Small perturbation in Vref
        Vref_step = Vref + 0.02
        t, X = simulate_pss([0, t_end], x0_7, p2, Vref_step)
        results.append((t, X))
        labels.append(lbl)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    colors = ['tomato', 'steelblue']

    for (t, X), lbl, col in zip(results, labels, colors):
        axes[0].plot(t, np.degrees(X[:, 0]), color=col, lw=1.5, label=lbl)
        axes[1].plot(t, X[:, 1], color=col, lw=1.5, label=lbl)

    axes[0].set_ylabel('Rotor angle δ [°]')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_ylabel('Speed deviation Δω [rad/s]')
    axes[1].set_xlabel('Time [s]')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle('PSS Effect: Damping of Electromechanical Oscillations', fontsize=12)
    plt.tight_layout()
    return fig


def plot_pss_frequency_response(p):
    """Bode-style magnitude and phase of the PSS network."""
    omega = np.logspace(-1, 2, 500)
    Ks   = p['Ks']
    Tw   = p['Tw']
    T1, T2 = p['T1'], p['T2']
    T3, T4 = p['T3'], p['T4']

    s = 1j * omega
    H_washout = s * Tw / (1 + s*Tw)
    H_ll1 = (1 + s*T1) / (1 + s*T2)
    H_ll2 = (1 + s*T3) / (1 + s*T4)
    H_pss = Ks * H_washout * H_ll1 * H_ll2

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].semilogx(omega/(2*np.pi), 20*np.log10(abs(H_pss)), 'b-', lw=2)
    axes[0].set_ylabel('Magnitude [dB]')
    axes[0].set_title('PSS Frequency Response')
    axes[0].grid(True, which='both', alpha=0.3)

    axes[1].semilogx(omega/(2*np.pi), np.degrees(np.angle(H_pss)), 'r-', lw=2)
    axes[1].axhline(0, color='k', ls='--', lw=0.8)
    axes[1].set_ylabel('Phase [°]')
    axes[1].set_xlabel('Frequency [Hz]')
    axes[1].grid(True, which='both', alpha=0.3)

    # Mark electromechanical mode frequency
    from ps_smib_classical import linearise as lin2, modal_params as mp2
    try:
        A2, _, _, _ = lin2(H=p['H'], D=p['D'], Xs=p['X_d_p']+p['Xline'],
                            E_prime=1.0, V=p['V'], Pm=p['Pm'], f0=p['f0'])
        _, omega_n, _, freq_Hz = mp2(A2)
        for ax in axes:
            ax.axvline(freq_Hz, color='g', ls=':', lw=1.5,
                       label=f'EM mode {freq_Hz:.2f} Hz')
        axes[0].legend(fontsize=8)
    except Exception:
        pass

    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    print("=" * 60)
    print("SMIB + AVR + PSS (7-state system)")
    print("=" * 60)
    print(f"  PSS: Ks={p['Ks']:.1f}, Tw={p['Tw']:.1f}s, "
          f"T1/T2={p['T1']:.3f}/{p['T2']:.3f}s, "
          f"T3/T4={p['T3']:.3f}/{p['T4']:.3f}s")

    try:
        x0_4, Vref = get_avr_equilibrium(p)
    except Exception as e:
        print(f"ERROR: {e}")
        return

    x0_7 = np.concatenate([x0_4, [0.0, 0.0, 0.0]])

    A = linearise_pss_numerical(p, x0_7, Vref)
    lam = np.array(sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True))

    print(f"\nEigenvalues (7-state: SMIB + AVR + PSS):")
    for i, l in enumerate(lam):
        stable = "stable" if l.real < 0 else "UNSTABLE"
        if abs(l.imag) > 1e-4:
            wn = abs(l); zeta = -l.real/wn
            print(f"  λ{i+1} = {l:.4f}   ωn={wn:.3f} rad/s, ζ={zeta:.3f} [{stable}]")
        else:
            print(f"  λ{i+1} = {l.real:.4f}  [{stable}]")

    # PSS phase at EM mode
    from ps_smib_classical import linearise as lin2, modal_params as mp2
    try:
        A2, _, _, _ = lin2(H=p['H'], D=p['D'], Xs=p['X_d_p']+p['Xline'],
                            E_prime=1.0, V=p['V'], Pm=p['Pm'], f0=p['f0'])
        _, omega_n_em, _, freq_Hz_em = mp2(A2)
        phi = pss_phase_at_freq(p, omega_n_em)
        print(f"\nPSS phase advance at EM mode ({freq_Hz_em:.2f} Hz): {phi:.1f}°")
    except Exception:
        pass

    fig1 = plot_eigenvalue_comparison(p)
    fig2 = plot_ks_root_locus(p, x0_7, Vref)
    fig3 = plot_time_domain_pss(p, x0_7, Vref)
    fig4 = plot_pss_frequency_response(p)

    plt.show()
    return dict(A=A, lam=lam, x0=x0_7, Vref=Vref)


if __name__ == '__main__':
    main()
