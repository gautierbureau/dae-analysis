"""
Oscillation Mode Demo — Torsional / Sub-Synchronous Resonance (5–50 Hz)
========================================================================
The multi-mass shaft of a turbine-generator set has natural torsional
frequencies in the range 5–50 Hz.  Normally well-damped by mechanical
friction, these modes can be excited to potentially destructive levels
when the electrical network contains series capacitor compensation (SSR).

Part 1 — Two-mass shaft (free torsional oscillation)
------------------------------------------------------
  States: [θ_TG, Δω_T, Δω_G]  (3 states)

    θ_TG  = δ_T − δ_G   : shaft twist angle [rad]
    Δω_T  = speed deviation of turbine mass
    Δω_G  = speed deviation of generator mass

  Equations of motion (per-unit on machine base):
    dθ_TG/dt  = Δω_T − Δω_G
    dΔω_T/dt  = (−K_sh·θ_TG − D_TG·(Δω_T−Δω_G)) / M_T
    dΔω_G/dt  = ( K_sh·θ_TG + D_TG·(Δω_T−Δω_G) − T_e) / M_G

    M_i = 2H_i / ωs        [inertia coefficients]
    K_sh = shaft stiffness  [p.u. torque/rad]
    D_TG = shaft damping    [p.u. torque / (p.u. speed)]
    T_e  = electrical torque perturbation [set to 0 for free oscillation]

  Torsional natural frequency:
    ωn_T = √[ K_sh · (1/M_T + 1/M_G) ]   [rad/s]

Part 2 — Series-capacitor SSR mechanism
-----------------------------------------
  Series capacitor compensation adds a capacitive reactance Xc to the line.
  The electrical network has a sub-synchronous resonance frequency:

    ωr_elec = ωs · √(Xc / (Xd' + Xline − Xc))   [rad/s]

  SSR occurs when:  ωs − ωr_elec  ≈  ωn_T
  i.e., the complement frequency of the electrical resonance matches
  a shaft torsional frequency.  The electrical subsystem then provides
  negative damping to the torsional mode.

  IEEE first benchmark model (simplified):
    Compensation level k = Xc / Xline   (typically 10–70%)
    Danger zone: k such that ωs − ωr_elec(k) ≈ ωn_T

Figures produced
----------------
  1. Pole map   — torsional eigenvalue (very lightly damped) on complex plane
  2. Time domain — shaft twist θ_TG(t) and Δω_T − Δω_G after perturbation
  3. Frequency   — FFT showing torsional peak; compare to EM mode
  4. SSR map     — torsional damping vs series compensation level k;
                   mark the SSR danger zone

Usage
-----
  python ps_osc_torsional.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eigvals

# ── Parameters ────────────────────────────────────────────────────────────────
P = dict(
    H_T  = 4.0,    # turbine inertia [s]
    H_G  = 1.0,    # generator inertia [s]
    K_sh = 20.0,   # shaft stiffness  [p.u. torque/rad]
    D_TG = 0.05,   # inter-mass damping [p.u.]
    f0   = 50.0,
)

# SSR electrical network parameters
NET = dict(
    Xdp  = 0.3,    # machine transient reactance [p.u.]
    Xline= 0.5,    # line reactance [p.u.]
    f0   = 50.0,
)

# ── Model ─────────────────────────────────────────────────────────────────────

def omega_s(f0): return 2*np.pi*f0

def shaft_A(p):
    """3x3 A matrix for two-mass shaft (Te perturbation = 0)."""
    ws = omega_s(p['f0'])
    M_T = 2*p['H_T']/ws
    M_G = 2*p['H_G']/ws
    K   = p['K_sh']
    D   = p['D_TG']
    # States: [θ_TG, Δω_T, Δω_G]
    A = np.array([
        [0,          1,              -1          ],
        [-K/M_T,  -D/M_T,            D/M_T      ],
        [ K/M_G,   D/M_G,           -D/M_G      ],
    ])
    return A

def torsional_fn(p):
    ws = omega_s(p['f0'])
    M_T = 2*p['H_T']/ws; M_G = 2*p['H_G']/ws
    return np.sqrt(p['K_sh']*(1/M_T + 1/M_G)) / (2*np.pi)

def ssr_elec_freq(k, net):
    """
    Electrical sub-synchronous resonance frequency vs compensation k = Xc/Xline.
    Returns the complement frequency (ωs - ωr) in Hz — this is what couples to torsional.
    """
    Xc = k * net['Xline']
    Xt = net['Xdp'] + net['Xline'] - Xc
    if Xt <= 0: return np.nan
    ws = omega_s(net['f0'])
    wr = ws * np.sqrt(Xc / (net['Xdp'] + net['Xline']))
    return (ws - wr) / (2*np.pi)

def ssr_damping(k, p, net, base_D_TG=None):
    """
    Approximate torsional damping with series compensation.
    Series capacitor adds negative resistance R_neg ∝ k² to the electrical circuit,
    which couples back as negative mechanical damping on the generator mass.

    Simplified model:  D_eff = D_TG − D_elec(k)
    D_elec ∝ k² / (distance between ωr_complement and ωn_T)

    This is qualitative — full SSR analysis requires the full EM-mechanical model.
    """
    if base_D_TG is None:
        base_D_TG = p['D_TG']
    fn_T  = torsional_fn(p)
    fn_sr = ssr_elec_freq(k, net)
    if np.isnan(fn_sr): return np.nan
    # Negative damping grows as |fn_T - fn_sr| → 0 (resonance condition)
    proximity = 1.0 / (abs(fn_T - fn_sr) + 0.3)   # qualitative
    D_neg = 0.4 * k**2 * proximity
    D_eff = base_D_TG - D_neg
    # Effective damping ratio from simplified 2nd-order equivalent
    ws  = omega_s(p['f0'])
    M_T = 2*p['H_T']/ws; M_G = 2*p['H_G']/ws
    M_eq= M_T*M_G/(M_T+M_G)   # reduced mass
    on  = 2*np.pi*fn_T
    zeta_eff = D_eff / (2*M_eq*on)
    return zeta_eff

def rk4(f, t, x, dt, **kw):
    k1 = np.array(f(t,       x,         **kw))
    k2 = np.array(f(t+dt/2,  x+dt/2*k1, **kw))
    k3 = np.array(f(t+dt/2,  x+dt/2*k2, **kw))
    k4 = np.array(f(t+dt,    x+dt*k3,   **kw))
    return x + dt/6*(k1+2*k2+2*k3+k4)

def shaft_ode(t, x, A):
    return list(A @ x)

def simulate(p, perturb_twist=0.01, tEnd=0.5, dt=2e-4):
    A = shaft_A(p)
    t = np.arange(0, tEnd, dt)
    X = np.zeros((len(t), 3))
    X[0] = [perturb_twist, 0, 0]   # initial shaft twist
    for i in range(1, len(t)):
        X[i] = rk4(shaft_ode, t[i-1], X[i-1], dt, A=A)
    return t, X

# ── Style ─────────────────────────────────────────────────────────────────────
DARK ='#0f1219'; CARD='#141720'; TEXT='#c8ccd8'; MUTED='#5a6580'
BLUE ='#5b9cf6'; GREEN='#4dde90'; AMBER='#f0c040'; RED='#f0606e'; PURPLE='#b87cf8'

def style_ax(ax, title=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values(): sp.set_color('#1c2030')
    ax.title.set_color(TEXT); ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    if title: ax.set_title(title, fontsize=9, pad=5)
    ax.grid(True, color='#161b28', lw=0.6)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    A   = shaft_A(P)
    lam = eigvals(A)
    # pick the oscillatory pair
    osc = sorted([l for l in lam if abs(l.imag) > 0.1], key=lambda l: abs(l.imag))
    lam_T = osc[0] if osc else lam[0]
    sigma_T  = -lam_T.real
    omegaD_T = abs(lam_T.imag)
    fn_T     = omegaD_T / (2*np.pi)
    zeta_T   = sigma_T / abs(lam_T)

    t, X = simulate(P, perturb_twist=0.01, tEnd=0.5)
    theta_TG = np.degrees(X[:,0])
    d_omega   = X[:,1] - X[:,2]   # Δω_T − Δω_G [p.u.]

    # FFT
    N   = len(theta_TG)
    dt  = t[1]-t[0]
    fft_mag  = np.abs(np.fft.rfft(theta_TG)) / N
    fft_freq = np.fft.rfftfreq(N, d=dt)

    # SSR: complement frequency and damping vs compensation level
    k_arr   = np.linspace(0.01, 0.70, 80)
    fn_comp = [ssr_elec_freq(k, NET) for k in k_arr]
    zeta_k  = [ssr_damping(k, P, NET) for k in k_arr]

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 9), facecolor=DARK)
    fig.suptitle(
        f'Torsional / SSR Mode  ·  Two-mass turbine-generator shaft  ·  '
        f'fn_T = {fn_T:.2f} Hz  ·  ζ = {zeta_T:.4f}',
        color=TEXT, fontsize=10, y=0.98)
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.32,
                           left=0.08, right=0.96, top=0.93, bottom=0.08)

    # ── A: Pole map ────────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, 'A  —  Torsional Eigenvalue (extremely lightly damped)')
    on  = abs(lam_T)
    theta_c = np.linspace(0, 2*np.pi, 300)
    ax.plot(on*np.cos(theta_c), on*np.sin(theta_c),
            color=MUTED, lw=0.7, ls='--', alpha=0.6, label=f'ωn = {on:.2f} rad/s')
    for l in [lam_T, lam_T.conjugate()]:
        ax.plot(l.real, l.imag, 'x', color=RED, ms=12, mew=2.5)
    # zoom: show how close to imaginary axis
    margin = max(abs(lam_T.real)*8, 0.5)
    ax.set_xlim(-margin, margin)
    ax.axvline(0, color=RED, lw=0.9, ls='--', alpha=0.7, label='Stability boundary')
    ax.axhline(0, color='#1c2030', lw=0.8)
    ax.axvspan(-margin, 0, alpha=0.04, color=GREEN)
    # ζ-angle lines
    ang = np.arccos(zeta_T)
    r   = on * 1.05
    for sgn in [1, -1]:
        ax.plot([0, -r*np.cos(np.pi-ang)], [0, sgn*r*np.sin(ang)],
                color=RED, lw=0.8, ls=':', alpha=0.5)
    ax.annotate(f'λ = {lam_T.real:.4f} ± j{omegaD_T:.2f}\n'
                f'fn = {fn_T:.2f} Hz\nζ = {zeta_T:.4f}  ← very small!',
                xy=(lam_T.real, lam_T.imag),
                xytext=(lam_T.real - margin*0.3, lam_T.imag + on*0.3),
                color=RED, fontsize=8, arrowprops=dict(arrowstyle='->', color=RED, lw=0.8))
    ax.set_xlabel('σ  [rad/s]'); ax.set_ylabel('jω  [rad/s]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)

    # ── B: Time domain ─────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, 'B  —  Shaft twist θ_TG(t) after 0.01 rad perturbation')
    ax.plot(t*1e3, theta_TG, color=RED,   lw=1.4, label='θ_TG  [degrees]')
    # Envelope
    env = np.degrees(0.01) * np.exp(-sigma_T * t)
    ax.fill_between(t*1e3, -env, env, color=RED, alpha=0.07)
    ax.axhline(0, color='#1c2030', lw=0.6)
    T_ms = 1e3/fn_T
    ax.annotate(f'T = {T_ms:.1f} ms\nfn = {fn_T:.2f} Hz',
                xy=(T_ms, max(theta_TG)*0.8), color=RED, fontsize=8)
    ax.set_xlabel('Time  [ms]'); ax.set_ylabel('Shaft twist  [degrees]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)
    ax.text(0.98, 0.05,
            f'τ (63%) = {1/sigma_T*1e3:.0f} ms\n'
            f'Very lightly damped —\n'
            f'shaft fatigue risk!',
            transform=ax.transAxes, fontsize=8, color=RED, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#1e0a0a', edgecolor=RED))

    # ── C: Frequency spectrum ──────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, 'C  —  Frequency Spectrum of θ_TG(t)')
    ax.plot(fft_freq, fft_mag, color=RED, lw=1.2)
    pk = np.argmax(fft_mag[1:]) + 1
    ax.axvline(fft_freq[pk], color=AMBER, lw=1, ls='--',
               label=f'torsional peak = {fft_freq[pk]:.2f} Hz')
    ax.axvspan(5, 50, alpha=0.08, color=RED, label='Torsional range (5–50 Hz)')
    ax.axvspan(0.8, 2.0, alpha=0.08, color=BLUE, label='EM range (0.8–2 Hz)')
    ax.set_xlim(0, min(fft_freq[-1], 80))
    ax.set_xlabel('Frequency  [Hz]'); ax.set_ylabel('|FFT(θ_TG)|')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)

    # ── D: SSR danger zone ─────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, 'D  —  SSR: Torsional Damping vs Series Compensation k = Xc/Xline')

    # Companion frequency plot
    ax_twin = ax.twinx()
    ax_twin.set_facecolor(CARD)
    valid_fc = [(k, f) for k, f in zip(k_arr, fn_comp) if not np.isnan(f)]
    if valid_fc:
        ax_twin.plot(*zip(*valid_fc), color=BLUE, lw=1.2, ls='--',
                     label='fn_complement  [Hz]')
    ax_twin.axhline(fn_T, color=RED, lw=0.8, ls=':', alpha=0.6)
    ax_twin.set_ylabel('Complement freq.  [Hz]', color=BLUE)
    ax_twin.tick_params(colors=MUTED, labelsize=8)
    ax_twin.spines['right'].set_color('#1c2030')
    ax_twin.yaxis.label.set_color(BLUE)

    valid_z = [(k, z) for k, z in zip(k_arr, zeta_k) if not np.isnan(z)]
    if valid_z:
        ax.plot(*zip(*valid_z), color=RED, lw=1.8, label='ζ_torsional  (qualitative)')
    ax.axhline(0, color=RED, lw=1, ls='--', alpha=0.8, label='ζ = 0  (SSR onset)')

    # Find SSR danger zone
    ssr_k = [k for k, f in zip(k_arr, fn_comp)
             if not np.isnan(f) and abs(f - fn_T) < 2.0]
    if ssr_k:
        ax.axvspan(min(ssr_k), max(ssr_k), alpha=0.15, color=RED,
                   label=f'SSR danger zone k≈{min(ssr_k):.2f}–{max(ssr_k):.2f}')

    ax.set_xlabel('Series compensation k = Xc / Xline')
    ax.set_ylabel('Torsional ζ  (qualitative)', color=RED)
    ax.tick_params(axis='y', colors=RED)
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax_twin.get_legend_handles_labels()
    ax.legend(lines1+lines2, labs1+labs2, fontsize=7, facecolor=DARK,
              edgecolor='#1c2030', labelcolor=TEXT)

    print(f"\n{'='*60}")
    print("TORSIONAL / SSR MODE  —  Two-mass shaft")
    print(f"{'='*60}")
    print(f"  H_T={P['H_T']} s  H_G={P['H_G']} s  K_sh={P['K_sh']} p.u./rad  D_TG={P['D_TG']}")
    ws = omega_s(P['f0'])
    M_T = 2*P['H_T']/ws; M_G = 2*P['H_G']/ws
    M_eq = M_T*M_G/(M_T+M_G)
    print(f"  M_T = {M_T:.4f} s²/rad  M_G = {M_G:.4f} s²/rad")
    print(f"  ωn_T = √(K·(1/M_T+1/M_G)) = {2*np.pi*fn_T:.3f} rad/s")
    print(f"  fn_T = {fn_T:.3f} Hz  ← torsional range 5–50 Hz ✓")
    print(f"  ζ    = {zeta_T:.4f}    ← extremely lightly damped")
    print(f"  λ    = {lam_T:.4f}")
    print(f"  τ    = {1/sigma_T:.3f} s  ({1/sigma_T*1e3:.0f} ms)")
    print(f"\n  SSR analysis (network: Xdp={NET['Xdp']}, Xline={NET['Xline']}):")
    for k_show in [0.2, 0.3, 0.4, 0.5]:
        f_c = ssr_elec_freq(k_show, NET)
        z_c = ssr_damping(k_show, P, NET)
        if not np.isnan(f_c):
            print(f"  k={k_show:.1f}: fn_complement={f_c:.2f} Hz  "
                  f"ζ_eff={z_c:.4f}  "
                  f"{'← SSR RISK' if z_c < 0 else ''}")

    fig.set_facecolor(DARK)
    plt.savefig('/tmp/ps_osc_torsional.png', dpi=130, facecolor=DARK, bbox_inches='tight')
    print("\n  Figure saved to /tmp/ps_osc_torsional.png")
    plt.show()


if __name__ == '__main__':
    main()
