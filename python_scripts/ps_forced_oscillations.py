"""
Phase 7 — Forced Oscillations on SMIB
=======================================
Demonstrates forced (driven) oscillations on a SMIB system and
contrasts them with natural (free) oscillations.

A sinusoidal disturbance is injected into the mechanical power
(or the electrical torque setpoint):

  Pm_forced(t) = Pm0 + Af * sin(Omega_f * t)

Key concepts
------------
  1. Natural vs forced oscillations:
     - Natural: system oscillates at its own ωn after a disturbance
     - Forced: system oscillates at the forcing frequency Ωf,
               amplitude depends on distance from resonance

  2. Resonance: when Ωf ≈ ωn, the amplitude is maximum.
     Peak amplitude ≈ Af / (2 * ζ * ωn²)   [for underdamped system]

  3. Frequency sweep: plotting steady-state amplitude vs Ωf gives
     the frequency-response curve — peaks reveal natural modes.

  4. Phase: at resonance, response lags forcing by exactly 90°.
     Below resonance: near 0°, above resonance: near 180°.

  5. Participation factors: which state contributes most to a mode.
     Computed from left/right eigenvectors: pk_i = (φ_ik * ψ_ki)

  6. Practical relevance:
     - Cyclic load disturbances (wind, inter-area tie-line oscillators)
     - Cyber attacks injecting false data at specific frequencies
     - Subsynchronous resonance (SSR) with turbine-shaft torsional modes

Analyses provided
-----------------
  A. Time-domain: free response vs forced at resonance vs off-resonance
  B. Frequency sweep: amplitude spectrum Δδ(Ωf), with resonance peak
  C. Phase response: phase of Δδ relative to forcing
  D. Waterfall plot: time-domain over frequency sweep (3D)
  E. Participation factors from linearised model

Parameters
----------
  (SMIB classical parameters as in ps_smib_classical.py)
  Af      : forcing amplitude [p.u. power]
  Omega_f : forcing angular frequency [rad/s]  (swept in analysis B)

Usage
-----
  python ps_forced_oscillations.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals, eig

# ── Default parameters ────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    H=5.0,
    D=2.0,
    Xs=0.8,
    E_prime=1.05,
    V=1.0,
    Pm0=0.8,
    f0=50.0,
    Af=0.02,      # forcing amplitude [p.u.]
    Omega_f=None,  # if None, will be set to ωn (resonance)
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def get_smib_modal(p):
    """Get linearised SMIB A matrix and modal parameters."""
    from ps_smib_classical import linearise, modal_params, equilibrium
    A, delta0, Ks, M = linearise(
        H=p['H'], D=p['D'], Xs=p['Xs'],
        E_prime=p['E_prime'], V=p['V'], Pm=p['Pm0'], f0=p['f0']
    )
    lam, omega_n, zeta, freq_Hz = modal_params(A)
    delta0, _ = equilibrium(p['Pm0'], p['E_prime'], p['V'], p['Xs'])
    return A, delta0, lam, omega_n, zeta, freq_Hz


def smib_forced_ode(t, x, p):
    """SMIB ODE with sinusoidal forcing in mechanical power."""
    delta, domega = x
    ws  = omega_s(p['f0'])
    H, D = p['H'], p['D']
    Xs  = p['Xs']
    Ep  = p['E_prime']
    V   = p['V']
    Pm0 = p['Pm0']
    Af  = p['Af']
    Of  = p['Omega_f']

    Pe = (Ep * V / Xs) * np.sin(delta)
    Pm = Pm0 + Af * np.sin(Of * t)

    ddelta  = domega
    ddomega = (ws / (2.0*H)) * (Pm - Pe - D*domega/ws)
    return [ddelta, ddomega]


def rk4_step(f, t, x, dt, **kw):
    k1 = np.array(f(t, x, **kw))
    k2 = np.array(f(t+dt/2, x+dt/2*k1, **kw))
    k3 = np.array(f(t+dt/2, x+dt/2*k2, **kw))
    k4 = np.array(f(t+dt,   x+dt*k3,   **kw))
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def simulate_forced(t_span, x0, p, dt=1e-3):
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 2))
    X[0] = x0
    for i in range(1, len(t_arr)):
        X[i] = rk4_step(smib_forced_ode, t_arr[i-1], X[i-1], dt, p=p)
    return t_arr, X


def steady_state_amplitude(omega_n, zeta, Af, Omega_f, M):
    """
    Steady-state amplitude of Δδ response to sinusoidal forcing.

    For linearised system:
      H(s) = 1/M / (s^2 + 2ζωn*s + ωn^2)
    Steady-state amplitude at Ω:
      |H(jΩ)| * Af / M
    """
    s = 1j * Omega_f
    denom = s**2 + 2*zeta*omega_n*s + omega_n**2
    H_ss  = (1.0 / M) / denom
    return abs(H_ss) * Af


def frequency_sweep(p, n_freqs=120):
    """
    Sweep forcing frequency Ωf and record steady-state amplitude of Δδ.
    Uses linearised transfer function for efficiency.
    """
    A, delta0, lam, omega_n, zeta, freq_Hz = get_smib_modal(p)
    M = 2.0 * p['H'] / omega_s(p['f0'])

    # Frequency sweep from 0.1 to 3× ωn
    Of_arr = np.linspace(0.1, 3.0 * omega_n, n_freqs)
    amp_arr  = np.zeros(n_freqs)
    phase_arr = np.zeros(n_freqs)

    for i, Of in enumerate(Of_arr):
        s = 1j * Of
        denom = s**2 + 2*zeta*omega_n*s + omega_n**2
        H = (1.0/M) / denom
        amp_arr[i]  = abs(H) * p['Af']
        phase_arr[i] = np.degrees(np.angle(H))

    return Of_arr, amp_arr, phase_arr, omega_n, zeta, freq_Hz


def participation_factors(A):
    """
    Compute participation factors (state-mode sensitivity).

    pf[i, k] = left_eig[k, i] * right_eig[i, k]
    Normalised so max per mode = 1.
    """
    lam_vals, right_vecs = eig(A)              # right eigenvectors (columns)
    lam_vals_L, left_vecs = eig(A.T)           # left eigenvectors (rows of A.T)

    # Match ordering of right and left eigenvectors
    n = len(lam_vals)
    pf = np.zeros((n, n), dtype=complex)
    for k in range(n):
        for i in range(n):
            pf[i, k] = left_vecs[i, k] * right_vecs[i, k]

    # Normalise per mode
    for k in range(n):
        col_sum = np.sum(pf[:, k])
        if abs(col_sum) > 1e-12:
            pf[:, k] /= col_sum

    return lam_vals, abs(pf)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_free_vs_forced(p, delta0, omega_n, t_end=20.0):
    """Fig 1: Side by side — free response vs forced at resonance."""
    x0 = np.array([delta0 + np.radians(5.0), 0.0])  # initial perturbation
    p_res = p.copy()
    p_res['Omega_f'] = omega_n     # resonance
    p_off = p.copy()
    p_off['Omega_f'] = 2.0 * omega_n  # off-resonance

    # Free response: no forcing
    p_free = p.copy()
    p_free['Af'] = 0.0
    p_free['Omega_f'] = omega_n   # irrelevant when Af=0

    t_f, X_free = simulate_forced([0, t_end], x0.copy(), p_free)
    t_r, X_res  = simulate_forced([0, t_end], np.array([delta0, 0.0]), p_res)
    t_o, X_off  = simulate_forced([0, t_end], np.array([delta0, 0.0]), p_off)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    configs = [
        (t_f, X_free, 'steelblue', 'Free response (no forcing)'),
        (t_r, X_res,  'tomato',    f'Forced at resonance (Ωf ≈ ωn = {omega_n:.2f} rad/s)'),
        (t_o, X_off,  'seagreen',  f'Forced off-resonance (Ωf = 2ωn)'),
    ]
    for ax, (t, X, col, lbl) in zip(axes, configs):
        ax.plot(t, np.degrees(X[:, 0] - delta0), color=col, lw=1.5, label=lbl)
        ax.set_ylabel('Δδ [°]')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Time [s]')
    fig.suptitle('Natural vs Forced Oscillations — SMIB', fontsize=12)
    plt.tight_layout()
    return fig


def plot_frequency_sweep(p):
    """Fig 2: Amplitude and phase vs forcing frequency."""
    Of_arr, amp_arr, phase_arr, omega_n, zeta, freq_Hz = frequency_sweep(p)
    f_arr = Of_arr / (2 * np.pi)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    axes[0].semilogy(f_arr, amp_arr * (180/np.pi), 'b-', lw=2)
    axes[0].axvline(freq_Hz, color='r', ls='--', lw=1,
                    label=f'Resonance ωn = {freq_Hz:.3f} Hz')
    axes[0].set_ylabel('|Δδ| peak amplitude [°]')
    axes[0].set_title('Frequency Sweep — Forced Response Amplitude')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, which='both', alpha=0.3)

    axes[1].plot(f_arr, phase_arr, 'r-', lw=2)
    axes[1].axvline(freq_Hz, color='r', ls='--', lw=1)
    axes[1].axhline(-90, color='k', ls=':', lw=0.8, label='-90° (resonance)')
    axes[1].set_ylabel('Phase of Δδ relative to forcing [°]')
    axes[1].set_xlabel('Forcing frequency [Hz]')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # Annotation: Q factor
    Q = 1.0 / (2.0 * zeta)
    axes[0].annotate(f'Q = 1/(2ζ) = {Q:.1f}\n(ζ = {zeta:.3f})',
                     xy=(freq_Hz, np.max(amp_arr)*(180/np.pi)),
                     xytext=(freq_Hz * 1.5, np.max(amp_arr)*(180/np.pi)),
                     fontsize=9, arrowprops=dict(arrowstyle='->'))

    plt.tight_layout()
    return fig


def plot_resonance_vs_damping(p):
    """Fig 3: Effect of damping D on resonance peak height."""
    D_vals = [0.5, 1.0, 2.0, 4.0, 8.0]
    colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(D_vals)))

    fig, ax = plt.subplots(figsize=(8, 5))

    for D, col in zip(D_vals, colors):
        p2 = p.copy()
        p2['D'] = D
        Of_arr, amp_arr, phase_arr, omega_n, zeta, freq_Hz = frequency_sweep(p2, n_freqs=200)
        f_arr = Of_arr / (2 * np.pi)
        ax.semilogy(f_arr, amp_arr * (180/np.pi), color=col, lw=2,
                    label=f'D={D:.1f} (ζ={zeta:.3f})')

    ax.set_xlabel('Forcing frequency [Hz]')
    ax.set_ylabel('|Δδ| peak amplitude [°]')
    ax.set_title('Resonance Peak vs Damping Level')
    ax.legend(fontsize=8)
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    return fig


def plot_participation_factors(A, state_names=None):
    """Fig 4: Participation factor matrix heatmap."""
    if state_names is None:
        state_names = [f'x{i+1}' for i in range(A.shape[0])]

    lam_vals, pf = participation_factors(A)
    n = len(lam_vals)

    fig, ax = plt.subplots(figsize=(max(4, n*1.2), max(3, n*0.8)))
    im = ax.imshow(pf, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='|Participation factor|')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f'λ{i+1}\n{lam_vals[i]:.2f}' for i in range(n)],
                       fontsize=7, rotation=0)
    ax.set_yticklabels(state_names, fontsize=9)
    ax.set_xlabel('Modes (eigenvalues)')
    ax.set_ylabel('States')
    ax.set_title('Participation Factor Matrix')

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{pf[i,j]:.2f}', ha='center', va='center',
                    fontsize=8, color='k' if pf[i,j] < 0.7 else 'w')

    plt.tight_layout()
    return fig


def plot_forcing_spectrum(p, delta0):
    """Fig 5: FFT of forced response — identify dominant frequency."""
    p_res = p.copy()
    if p_res['Omega_f'] is None:
        _, _, lam, omega_n, _, _ = get_smib_modal(p)
        p_res['Omega_f'] = omega_n

    t, X = simulate_forced([0, 60.0], np.array([delta0, 0.0]), p_res, dt=5e-3)
    # Use second half (steady state)
    half = len(t)//2
    signal = X[half:, 0] - delta0
    dt_sim = t[1] - t[0]

    freqs = np.fft.rfftfreq(len(signal), d=dt_sim)
    fft   = np.abs(np.fft.rfft(signal))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(freqs, fft / fft.max(), 'b-', lw=1.5)
    ax.axvline(p_res['Omega_f']/(2*np.pi), color='r', ls='--', lw=1,
               label=f'Forcing freq {p_res["Omega_f"]/(2*np.pi):.3f} Hz')
    ax.set_xlabel('Frequency [Hz]')
    ax.set_ylabel('Normalised amplitude')
    ax.set_title('FFT of Forced Response (steady-state segment)')
    ax.set_xlim(0, 5)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    A, delta0, lam, omega_n, zeta, freq_Hz = get_smib_modal(p)

    if p['Omega_f'] is None:
        p['Omega_f'] = omega_n   # default: at resonance

    M = 2.0 * p['H'] / omega_s(p['f0'])

    print("=" * 60)
    print("SMIB — Forced Oscillations Analysis")
    print("=" * 60)
    print(f"  Natural frequency: ωn = {omega_n:.4f} rad/s  ({freq_Hz:.4f} Hz)")
    print(f"  Damping ratio:     ζ  = {zeta:.4f}")
    print(f"  Forcing frequency: Ωf = {p['Omega_f']:.4f} rad/s "
          f"({p['Omega_f']/(2*np.pi):.4f} Hz)")
    print(f"  Forcing amplitude: Af = {p['Af']:.4f} p.u.")

    amp_res = steady_state_amplitude(omega_n, zeta, p['Af'], omega_n, M)
    amp_off = steady_state_amplitude(omega_n, zeta, p['Af'], 2*omega_n, M)
    print(f"\nSteady-state amplitude at resonance: {np.degrees(amp_res):.3f}°")
    print(f"Steady-state amplitude at 2×ωn:      {np.degrees(amp_off):.3f}°")
    print(f"Q-factor = 1/(2ζ) = {1/(2*zeta):.2f}")

    print("\nParticipation factors (2nd order SMIB):")
    lam_pf, pf = participation_factors(A)
    state_names = ['δ', 'Δω']
    for i, s in enumerate(state_names):
        row = "  ".join(f"{pf[i,k]:.3f}" for k in range(len(lam_pf)))
        print(f"  {s}: [{row}]")

    fig1 = plot_free_vs_forced(p, delta0, omega_n)
    fig2 = plot_frequency_sweep(p)
    fig3 = plot_resonance_vs_damping(p)
    fig4 = plot_participation_factors(A, state_names=['δ', 'Δω'])
    fig5 = plot_forcing_spectrum(p, delta0)

    plt.show()
    return dict(omega_n=omega_n, zeta=zeta, A=A, lam=lam)


if __name__ == '__main__':
    main()
