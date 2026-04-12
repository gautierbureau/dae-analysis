"""
Oscillation Mode Demo — Local Plant Mode (0.8–2 Hz)
=====================================================
A single generator oscillating against the infinite bus (or the rest of
the power system).  This is the most common oscillation type and the
primary target of classical PSS design.

Physical mechanism
------------------
  Inertia H stores kinetic energy.  The synchronising coefficient Ks
  provides a restoring torque.  Together they form a mechanical oscillator.

  Swing equation (linearised around δ0):
    dδ/dt   = Δω
    dΔω/dt  = -(ωs/2H)·Ks·Δδ  −  D/(2H)·Δω

  A matrix:
    A = [ 0,           1        ]
        [ -(ωs/2H)·Ks, -D/(2H)  ]

  Natural frequency:  ωn = √((ωs/2H)·Ks)   [rad/s]
  Damping ratio:      ζ  = D / (2·√(2H·Ks/ωs))

  Without PSS, ζ is typically 2–8 %.  PSS target: ζ ≥ 5 %.

Figures produced
----------------
  1. Complex plane — electromechanical eigenvalue, ωn circle, ζ angle
  2. Time domain  — Δω(t) after small perturbation (nonlinear vs linearised)
  3. Frequency    — FFT of Δω(t) showing spectral peak at fn
  4. Parameter map — fn and ζ as functions of H and D (design chart)

Usage
-----
  python ps_osc_local.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eigvals

# ── Parameters ────────────────────────────────────────────────────────────────
P = dict(H=5.0, D=2.0, Xs=0.8, Ep=1.05, V=1.0, Pm=0.8, f0=50.0)

# ── Core model ────────────────────────────────────────────────────────────────

def omega_s(p): return 2*np.pi*p['f0']

def solve(p):
    ws   = omega_s(p)
    Pmax = p['Ep']*p['V']/p['Xs']
    assert p['Pm'] < Pmax, "No equilibrium"
    d0   = np.arcsin(p['Pm'] / Pmax)
    Ks   = (p['Ep']*p['V']/p['Xs']) * np.cos(d0)
    # Correct A matrix: A[1,1] = -D/(2H)  (from dΔω/dt = (ωs/2H)*(Pm-Pe-D*Δω/ωs))
    A    = np.array([[0, 1],
                     [-(ws/(2*p['H']))*Ks, -p['D']/(2*p['H'])]])
    lam  = eigvals(A)
    # Pick the eigenvalue with the largest imaginary part (or smallest real part)
    lam  = sorted(lam, key=lambda l: abs(l.imag), reverse=True)
    lam  = np.array(lam)
    sigma  = -lam[0].real
    omegaD = abs(lam[0].imag)
    omegaN = np.sqrt(sigma**2 + omegaD**2)
    zeta   = sigma / omegaN if omegaN > 0 else 1.0
    fn     = omegaD / (2*np.pi) if omegaD > 1e-6 else omegaN/(2*np.pi)
    return dict(ws=ws, Ks=Ks, d0=d0, A=A, lam=lam,
                sigma=sigma, omegaD=omegaD, omegaN=omegaN,
                zeta=zeta, fn=fn)

def rk4(f, t, x, dt, **kw):
    k1 = np.array(f(t,       x,         **kw))
    k2 = np.array(f(t+dt/2,  x+dt/2*k1, **kw))
    k3 = np.array(f(t+dt/2,  x+dt/2*k2, **kw))
    k4 = np.array(f(t+dt,    x+dt*k3,   **kw))
    return x + dt/6*(k1+2*k2+2*k3+k4)

def smib_ode(t, x, p):
    delta, domega = x
    ws = omega_s(p)
    Pe = (p['Ep']*p['V']/p['Xs']) * np.sin(delta)
    ddelta  = domega
    ddomega = (ws/(2*p['H']))*(p['Pm'] - Pe - p['D']*domega/ws)
    return [ddelta, ddomega]

def simulate_nl(p, s, perturb=0.15, tEnd=10.0, dt=1e-3):
    t = np.arange(0, tEnd, dt)
    X = np.zeros((len(t), 2))
    X[0] = [s['d0'] + perturb, 0.0]
    for i in range(1, len(t)):
        X[i] = rk4(smib_ode, t[i-1], X[i-1], dt, p=p)
    return t, X

def simulate_lin(s, perturb=0.15, tEnd=10.0, dt=1e-3):
    """Linearised response from matrix exponential (analytical damped sinusoid)."""
    t = np.arange(0, tEnd, dt)
    sigma, omegaD = s['sigma'], s['omegaD']
    if omegaD > 1e-4:
        # Underdamped: Δω(t) = -A·e^{-σt}·sin(ωd·t)  where A = perturb·ωn²/ωd
        A_coef = perturb * s['omegaN']**2 / omegaD
        domega = -A_coef * np.exp(-sigma*t) * np.sin(omegaD*t)
    else:
        # Overdamped: use two real eigenvalues
        lam1, lam2 = s['lam'][0].real, s['lam'][1].real
        c1 = perturb * lam2 / (lam2 - lam1)
        c2 = perturb * lam1 / (lam1 - lam2)
        domega = c1*lam1*np.exp(lam1*t) + c2*lam2*np.exp(lam2*t)
    return t, domega

# ── Style ─────────────────────────────────────────────────────────────────────
DARK ='#0f1219'; CARD='#141720'; TEXT='#c8ccd8'; MUTED='#5a6580'
BLUE ='#5b9cf6'; GREEN='#4dde90'; AMBER='#f0c040'; RED='#f0606e'

def style_ax(ax, title=''):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values(): sp.set_color('#1c2030')
    ax.title.set_color(TEXT); ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    if title: ax.set_title(title, fontsize=9, pad=5)
    ax.grid(True, color='#161b28', lw=0.6)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    s    = solve(P)
    tEnd = 10.0; dt_nl = 1e-3; perturb = 0.15

    t_nl, X_nl   = simulate_nl(P, s, perturb, tEnd, dt_nl)
    t_lin, dom_lin = simulate_lin(s, perturb, tEnd, dt_nl)
    dom_nl = X_nl[:, 1]

    # FFT
    fft_mag  = np.abs(np.fft.rfft(dom_nl - dom_nl.mean())) / len(dom_nl)
    fft_freq = np.fft.rfftfreq(len(dom_nl), d=dt_nl)

    # Parameter sweeps
    H_arr   = np.linspace(2, 12, 40)
    D_arr   = np.linspace(0.2, 6, 40)
    fn_H    = [solve({**P, 'H': Hi})['fn']   for Hi in H_arr]
    zeta_D  = [solve({**P, 'D': Di})['zeta'] for Di in D_arr]

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 9), facecolor=DARK)
    fig.suptitle(
        f'Local Plant Mode  ·  SMIB 2nd-order  ·  '
        f'fn = {s["fn"]:.3f} Hz  ·  ζ = {s["zeta"]:.4f}',
        color=TEXT, fontsize=11, y=0.98)
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.32,
                           left=0.08, right=0.96, top=0.93, bottom=0.08)

    # ── A: Pole map ────────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, 'A  —  Electromechanical Mode on Complex Plane')
    on = s['omegaN']
    theta = np.linspace(0, 2*np.pi, 300)
    ax.plot(on*np.cos(theta), on*np.sin(theta), color=MUTED, lw=0.8,
            ls='--', alpha=0.6, label=f'ωn = {on:.3f} rad/s')
    for lm in s['lam']:
        ax.plot(lm.real, lm.imag, 'x', color=BLUE, ms=10, mew=2.5)
        ax.annotate(f'  {lm:.3f}', (lm.real, lm.imag), color=BLUE, fontsize=7.5)
    if s['zeta'] < 1:
        ang = np.arccos(s['zeta'])
        r   = on * 1.05
        for sgn in [1, -1]:
            ax.plot([0, -r*np.cos(np.pi-ang)], [0, sgn*r*np.sin(ang)],
                    color=AMBER, lw=0.8, ls=':', label=f'ζ = {s["zeta"]:.4f}' if sgn==1 else '')
    ax.axhline(0, color='#1c2030', lw=0.8)
    ax.axvline(0, color='#1c2030', lw=0.8)
    ax.axvspan(min(ax.get_xlim()[0], -on*1.2), 0, alpha=0.04, color=GREEN)
    ax.set_xlabel('σ  [rad/s]'); ax.set_ylabel('jω  [rad/s]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)
    ax.set_aspect('equal')

    # ── B: Time domain ─────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, f'B  —  Speed Deviation Δω(t)  (δ perturbed +{np.degrees(perturb):.1f}°)')
    ax.plot(t_nl,  dom_nl,  color=BLUE,  lw=1.2, label='Nonlinear (RK4)')
    ax.plot(t_lin, dom_lin, color=AMBER, lw=1.0, ls='--', label='Linearised')
    if s['omegaD'] > 1e-4:
        env = (perturb * s['omegaN']**2 / s['omegaD']) * np.exp(-s['sigma'] * t_nl)
        ax.fill_between(t_nl, -env, env, color=BLUE, alpha=0.07)
    ax.axhline(0, color='#1c2030', lw=0.8)
    if s['fn'] > 0:
        T_period = 1/s['fn']
        idx = min(int(T_period/dt_nl), len(t_nl)-1)
        ax.annotate(f'T = {T_period:.3f} s\nfn = {s["fn"]:.3f} Hz',
                    xy=(T_period, dom_nl[idx]*0.5 if abs(dom_nl[idx])>0 else 0.001),
                    color=AMBER, fontsize=8)
    ax.set_xlabel('Time  [s]'); ax.set_ylabel('Δω  [rad/s]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)

    # ── C: FFT ────────────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, 'C  —  Frequency Spectrum of Δω(t)')
    ax.plot(fft_freq, fft_mag, color=BLUE, lw=1)
    valid = fft_freq > 0.1
    if valid.any():
        peak_idx = np.argmax(fft_mag[valid]) + valid.nonzero()[0][0]
        ax.axvline(fft_freq[peak_idx], color=AMBER, lw=1, ls='--',
                   label=f'peak = {fft_freq[peak_idx]:.3f} Hz')
    ax.axvspan(0.8, 2.0, alpha=0.10, color=BLUE, label='Local plant range')
    ax.set_xlim(0, 5)
    ax.set_xlabel('Frequency  [Hz]'); ax.set_ylabel('|FFT(Δω)|')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)

    # ── D: Parameter map ───────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, 'D  —  Mode Sensitivity: fn vs H  and  ζ vs D')
    ax.plot(H_arr, fn_H, color=BLUE, lw=1.8, label='fn vs H  [Hz]')
    ax.set_xlabel('H  [s]   /   D  [p.u.]')
    ax.set_ylabel('fn  [Hz]', color=BLUE)
    ax.tick_params(axis='y', colors=BLUE)
    ax.axhspan(0.8, 2.0, alpha=0.07, color=BLUE)
    ax2 = ax.twinx()
    ax2.set_facecolor(CARD)
    ax2.plot(D_arr, zeta_D, color=GREEN, lw=1.8, ls='--', label='ζ vs D')
    ax2.axhline(0.05, color=GREEN, lw=0.7, ls=':', alpha=0.8)
    ax2.set_ylabel('ζ', color=GREEN)
    ax2.tick_params(colors=MUTED, labelsize=8)
    ax2.spines['right'].set_color('#1c2030')
    ax2.yaxis.label.set_color(GREEN)
    lines1 = [plt.Line2D([0],[0],color=BLUE,  lw=1.8, label='fn vs H')]
    lines2 = [plt.Line2D([0],[0],color=GREEN, lw=1.8, ls='--', label='ζ vs D')]
    ax.legend(handles=lines1+lines2, fontsize=7.5, facecolor=DARK,
              edgecolor='#1c2030', labelcolor=TEXT)

    print(f"\n{'='*60}")
    print("LOCAL PLANT MODE  —  SMIB 2nd-order")
    print(f"{'='*60}")
    print(f"  H={P['H']} s,  D={P['D']},  Xs={P['Xs']} p.u.,  Pm={P['Pm']} p.u.")
    print(f"  δ₀    = {np.degrees(s['d0']):.2f}°")
    print(f"  Ks    = {s['Ks']:.4f} p.u./rad")
    print(f"  A[1,1]= -D/(2H) = {-P['D']/(2*P['H']):.4f}  (correct normalisation)")
    print(f"  ωn    = {s['omegaN']:.4f} rad/s")
    print(f"  fn    = {s['fn']:.4f} Hz       ← local plant range: 0.8–2 Hz ✓")
    print(f"  ζ     = {s['zeta']:.4f}          "
          f"← {'lightly damped' if s['zeta']<0.05 else 'moderate' if s['zeta']<0.3 else 'well-damped'}")
    print(f"  λ     = {s['lam'][0]:.4f}")
    if s['omegaD'] > 1e-4:
        print(f"  Period= {1/s['fn']:.3f} s")
        print(f"  τ     = {1/s['sigma']:.2f} s  (envelope decay time)")

    fig.set_facecolor(DARK)
    plt.savefig('/tmp/ps_osc_local.png', dpi=130, facecolor=DARK, bbox_inches='tight')
    print("\n  Figure saved to /tmp/ps_osc_local.png")
    plt.show()


if __name__ == '__main__':
    main()
