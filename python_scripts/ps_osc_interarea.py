"""
Oscillation Mode Demo — Inter-Area Mode (0.1–0.8 Hz)
======================================================
Two areas of generators swinging against each other across a
weak tie-line.  This is the most dangerous oscillation type: it
involves large fractions of the network, can grow slowly over many
cycles, and has caused several major blackouts (Western US 1996,
Brazil 2009).

Physical mechanism
------------------
  Each area is represented as an aggregated generator (high inertia H).
  The two areas are coupled only by the tie-line (no shared infinite bus).

  Tie-line synchronising coefficient:
    Ks = (E1·E2/Xtie)·cos(δ₁₂₀)

  Inter-area natural frequency:
    ωn_ia = √[Ks·(ωs/(2H1) + ωs/(2H2))]   [rad/s]
    fn_ia  = ωn_ia/(2π)                      [Hz, range 0.1–0.8]

  This is LOW because the tie-line coupling Ks/Xtie is much weaker
  than intra-area stiffness.  Typical local plant mode: 0.8–2 Hz.

Model
-----
  Pure two-machine model (no shared infinite bus):
    Area 1: H1, D1, E1, Pm1 (net mechanical surplus of area 1)
    Area 2: H2, D2, E2, Pm2 = −Pm1 (area 2 imports what area 1 exports)
    Tie:    Xtie

    Ptie = (E1·E2/Xtie)·sin(δ₁−δ₂)

    Machine 1: dΔω1/dt = (ωs/2H1)·(Pm1  − Ptie − D1·Δω1/ωs)
    Machine 2: dΔω2/dt = (ωs/2H2)·(−Pm1 + Ptie − D2·Δω2/ωs)

  4×4 linearised eigenvalues:
    • λ = 0          — COI angle (no absolute reference → marginally stable)
    • λ = −D/(2H)    — COI frequency decay (both areas drift together)
    • λ = σ ± jωn_ia — inter-area oscillatory mode

Figures produced
----------------
  1. Complex plane — 4 eigenvalues: zero, COI decay, inter-area pair
  2. Time domain  — δ₁₂(t) relative angle oscillation (RK4)
  3. Mode shapes  — inter-area eigenvector participation
  4. Parameter map — fn_ia vs Xtie (tie-line sensitivity)

Usage
-----
  python ps_osc_interarea.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eig

# ── Parameters ────────────────────────────────────────────────────────────────
P = dict(
    H1=8.0, D1=2.0, E1=1.05, Pm1=0.10,
    H2=6.0, D2=1.5, E2=1.02,
    Xtie=3.0, f0=50.0,
)

# ── Model ─────────────────────────────────────────────────────────────────────

def omega_s(f0): return 2*np.pi*f0

def equilibrium(p):
    """δ₁₂₀ = arcsin(Pm1·Xtie/(E1·E2)).  Returns (δ10, δ20, δ12_0)."""
    ratio = p['Pm1'] * p['Xtie'] / (p['E1']*p['E2'])
    assert abs(ratio) < 1, "No tie-line equilibrium"
    d12 = np.arcsin(ratio)
    return d12/2, -d12/2, d12    # symmetric reference frame

def Ptie_nl(d1, d2, p):
    return (p['E1']*p['E2']/p['Xtie']) * np.sin(d1-d2)

def linearise(p):
    d10, d20, d12_0 = equilibrium(p)
    ws = omega_s(p['f0'])
    Ks = (p['E1']*p['E2']/p['Xtie']) * np.cos(d12_0)   # synchronising coeff
    k1 = ws/(2*p['H1']) * Ks     # (ωs/2H1)·Ks
    k2 = ws/(2*p['H2']) * Ks     # (ωs/2H2)·Ks
    # State: [δ1, Δω1, δ2, Δω2]
    # dΔω1/dt = -k1·Δδ1 + k1·Δδ2 - D1/(2H1)·Δω1
    # dΔω2/dt = +k2·Δδ1 - k2·Δδ2 - D2/(2H2)·Δω2
    A = np.array([
        [0,    1,                      0,    0                     ],
        [-k1, -p['D1']/(2*p['H1']),   k1,   0                     ],
        [0,    0,                      0,    1                     ],
        [ k2,  0,                     -k2,  -p['D2']/(2*p['H2'])  ],
    ])
    lam, vr = eig(A)
    return A, lam, vr, d10, d20, d12_0, Ks

def identify_modes(lam):
    """Return list of (i, j, fn) pairs sorted by frequency.
    Real eigenvalues are returned as (i, i, 0)."""
    pairs = []
    used = set()
    for i, l in enumerate(lam):
        if i in used: continue
        if abs(l.imag) < 1e-4:            # real eigenvalue
            pairs.append((i, i, 0.0))
            used.add(i)
            continue
        # find complex conjugate: minimise |l - conj(lam[j])|
        cands = [(j, abs(l - lam[j].conjugate()))
                 for j in range(len(lam)) if j != i and j not in used]
        if not cands: continue
        j = min(cands, key=lambda x: x[1])[0]
        pairs.append((i, j, abs(l.imag)/(2*np.pi)))
        used |= {i, j}
    pairs.sort(key=lambda x: x[2])
    return pairs

def rk4(f, t, x, dt, p):
    k1 = np.array(f(t,       x,         p))
    k2 = np.array(f(t+dt/2,  x+dt/2*k1, p))
    k3 = np.array(f(t+dt/2,  x+dt/2*k2, p))
    k4 = np.array(f(t+dt,    x+dt*k3,   p))
    return x + dt/6*(k1+2*k2+2*k3+k4)

def ode_2area(t, x, p):
    d1, w1, d2, w2 = x
    ws = omega_s(p['f0'])
    M1 = 2*p['H1']/ws; M2 = 2*p['H2']/ws
    Pt = Ptie_nl(d1, d2, p)
    return [
        w1,
        ( p['Pm1'] - Pt - p['D1']*w1/ws) / M1,
        w2,
        (-p['Pm1'] + Pt - p['D2']*w2/ws) / M2,
    ]

def simulate(p, d10, d20, perturb=0.08, tEnd=40.0, dt=5e-3):
    t = np.arange(0, tEnd, dt)
    X = np.zeros((len(t), 4))
    X[0] = [d10+perturb, 0, d20-perturb, 0]   # anti-phase perturbation
    for i in range(1, len(t)):
        X[i] = rk4(ode_2area, t[i-1], X[i-1], dt, p)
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
    A, lam, vr, d10, d20, d12_0, Ks = linearise(P)
    pairs = identify_modes(lam)

    # Inter-area pair: the one complex conjugate pair
    ia_pairs = [(i, j, fn) for i, j, fn in pairs if fn > 0.01]
    assert ia_pairs, "No oscillatory eigenvalue found"
    ia_i, ia_j, fn_ia = ia_pairs[0]
    zeta_ia = -lam[ia_i].real / abs(lam[ia_i]) if abs(lam[ia_i]) > 0 else 0.0

    t, X = simulate(P, d10, d20, perturb=0.08, tEnd=50.0)
    d12_t = np.degrees(X[:,0] - X[:,2])

    # Xtie sweep (ensure Pm1 < E1*E2/Xtie for each point)
    Xtie_arr = np.linspace(0.5, 6.0, 50)
    fn_ia_arr = []
    for Xt in Xtie_arr:
        if P['Pm1'] * Xt >= P['E1']*P['E2']:
            fn_ia_arr.append(np.nan); continue
        try:
            _, lm, *_ = linearise({**P, 'Xtie': Xt})
            pr = identify_modes(lm)
            osc = [x for x in pr if x[2] > 0.01]
            fn_ia_arr.append(osc[0][2] if osc else np.nan)
        except Exception:
            fn_ia_arr.append(np.nan)

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 9), facecolor=DARK)
    fig.suptitle(
        f'Inter-Area Mode  ·  Pure two-machine  ·  '
        f'fn_ia = {fn_ia:.3f} Hz  ·  ζ_ia = {zeta_ia:.4f}  ·  '
        f'Xtie = {P["Xtie"]} p.u.',
        color=TEXT, fontsize=10, y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32,
                           left=0.08, right=0.96, top=0.93, bottom=0.08)

    # ── A: Pole map ────────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, 'A  —  Eigenvalues: COI zero, COI decay, inter-area pair')
    for i, l in enumerate(lam):
        if abs(l.imag) < 0.01:     # real
            col = RED if abs(l.real) < 1e-4 else GREEN
            ax.plot(l.real, l.imag, 'D', color=col, ms=9, zorder=5)
        else:
            ax.plot(l.real, l.imag, 'x', color=AMBER, ms=10, mew=2.5)
    # legend proxies
    ax.plot([], [], 'x', color=AMBER, ms=8, mew=2, label=f'inter-area  fn={fn_ia:.3f} Hz')
    ax.plot([], [], 'D', color=RED,   ms=7, label='zero  (COI angle)')
    ax.plot([], [], 'D', color=GREEN, ms=7, label='real  (COI freq decay)')
    ax.axhline(0, color='#1c2030', lw=0.8)
    ax.axvline(0, color='#1c2030', lw=0.8)
    ax.axvspan(-1.5, 0, alpha=0.04, color=GREEN)
    ax.set_xlabel('σ  [rad/s]'); ax.set_ylabel('jω  [rad/s]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)
    ax.text(0.97, 0.05,
            f'Two-machine model\nno shared infinite bus\nPm1={P["Pm1"]} p.u.',
            transform=ax.transAxes, fontsize=8, color=MUTED,
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=DARK, edgecolor='#1c2030'))

    # ── B: Time domain ─────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, f'B  —  Relative Angle δ₁₂(t)  (perturbed +{np.degrees(0.08):.1f}°)')
    ax.plot(t, d12_t, color=AMBER, lw=1.4)
    ax.axhline(np.degrees(d12_0), color=MUTED, lw=0.7, ls='--',
               label=f'δ₁₂₀ = {np.degrees(d12_0):.2f}°')
    T_ia = 1/fn_ia
    ax.annotate(f'T_ia = {T_ia:.2f} s\nfn_ia = {fn_ia:.3f} Hz',
                xy=(T_ia, d12_t[int(T_ia/5e-3)] if int(T_ia/5e-3) < len(d12_t) else d12_t[-1]),
                color=AMBER, fontsize=8)
    ax.set_xlabel('Time  [s]'); ax.set_ylabel('δ₁₂  [degrees]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)
    ax.text(0.97, 0.95,
            f'ζ = {zeta_ia:.4f}\nτ = {1/abs(lam[ia_i].real):.1f} s',
            transform=ax.transAxes, fontsize=8.5, color=MUTED,
            ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=DARK, edgecolor='#1c2030'))

    # ── C: Mode shapes ─────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, 'C  —  Inter-Area Mode Shape (right eigenvector)')
    labels = ['δ₁', 'Δω₁', 'δ₂', 'Δω₂']
    x_pos  = np.arange(4)
    ia_vec = vr[:, ia_i]
    magnitudes = np.abs(ia_vec)
    magnitudes /= magnitudes.max() + 1e-12
    phases = np.angle(ia_vec, deg=True)
    bars = ax.bar(x_pos, magnitudes, color=[AMBER, BLUE, AMBER, BLUE], alpha=0.85)
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, color=TEXT, fontsize=9)
    ax.set_ylabel('Normalised |eigenvector|')
    for k, (bar, ph) in enumerate(zip(bars, phases)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{ph:.0f}°', ha='center', va='bottom', fontsize=8, color=MUTED)
    ax.text(0.5, 0.90,
            'δ₁ and δ₂ are ≈180° out of phase\n→ areas swing against each other',
            transform=ax.transAxes, fontsize=8.5, color=AMBER,
            ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#1e1a08', edgecolor=AMBER, alpha=0.9))

    # ── D: fn_ia vs Xtie ──────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, 'D  —  Inter-Area Frequency vs Tie-Line Reactance')
    ax.plot(Xtie_arr, fn_ia_arr, color=AMBER, lw=1.8)
    ax.axvline(P['Xtie'], color=MUTED, lw=0.9, ls='--',
               label=f'current Xtie = {P["Xtie"]} p.u.')
    ax.axhspan(0.1, 0.8, alpha=0.10, color=AMBER, label='inter-area range  0.1–0.8 Hz')
    ax.set_xlabel('Tie-line reactance  Xtie  [p.u.]')
    ax.set_ylabel('fn_ia  [Hz]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)
    ax.text(0.97, 0.95,
            'Weaker tie (↑Xtie) → lower fn_ia\nmore dangerous, harder to damp',
            transform=ax.transAxes, fontsize=8, color=MUTED,
            ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=DARK, edgecolor='#1c2030'))

    # ── Console ───────────────────────────────────────────────────────────────
    ws = omega_s(P['f0'])
    print(f"\n{'='*60}")
    print("INTER-AREA MODE  —  Pure two-machine, no shared infinite bus")
    print(f"{'='*60}")
    print(f"  H1={P['H1']}s  H2={P['H2']}s  D1={P['D1']}  D2={P['D2']}")
    print(f"  E1={P['E1']}  E2={P['E2']}  Xtie={P['Xtie']} p.u.  Pm1={P['Pm1']} p.u.")
    print(f"  δ₁₂₀  = {np.degrees(d12_0):.2f}°")
    print(f"  Ks    = {Ks:.4f} p.u./rad  (tie-line synchronising coeff)")
    print(f"  Inter-area mode:")
    print(f"    fn_ia  = {fn_ia:.4f} Hz   ← range 0.1–0.8 Hz ✓")
    print(f"    ζ_ia   = {zeta_ia:.4f}     ← lightly damped")
    print(f"    λ_ia   = {lam[ia_i]:.4f}")
    print(f"    Period = {1/fn_ia:.2f} s")
    print(f"    τ      = {1/abs(lam[ia_i].real):.1f} s  (envelope decay)")
    print(f"  All eigenvalues:")
    for k, l in enumerate(lam):
        tag = "(inter-area)" if k in [ia_i, ia_j] else \
              "(COI zero)" if abs(l.real) < 1e-3 and abs(l.imag) < 1e-3 else \
              "(COI decay)"
        print(f"    λ[{k}] = {l:.4f}  {tag}")

    fig.set_facecolor(DARK)
    plt.savefig('/tmp/ps_osc_interarea.png', dpi=130, facecolor=DARK, bbox_inches='tight')
    print("\n  Figure saved to /tmp/ps_osc_interarea.png")
    plt.show()


if __name__ == '__main__':
    main()
