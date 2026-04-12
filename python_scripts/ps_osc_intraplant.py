"""
Oscillation Mode Demo — Intra-Plant Mode (1.5–4 Hz)
=====================================================
Two generating units at the same plant oscillating against each other
through the low-impedance plant bus.  The restoring force is the
inter-machine electrical coupling 1/Xp (plant bus reactance), which
is stronger than the tie-line coupling → higher frequency than
inter-area but lower than control modes.

Physical mechanism
------------------
  Anti-phase mode: unit 1 accelerates while unit 2 decelerates.
  Net terminal power of the plant is nearly constant — the oscillation
  is invisible at the external network boundary.  Only unit-level
  measurements (shaft speed, unit angle) reveal it.

  In-phase mode: both units swing together against the grid.  This is
  essentially the "local plant" mode of the combined plant.

  Approximate intra-plant (anti-phase) frequency:

    ωn_ip ≈ √[ (E1·E2/Xp) · (1/M1 + 1/M2) ]

  With typical Xp ≈ 0.1–0.2 p.u. (transformer) and similar H:
    fn_ip ≈ 1.5–4 Hz

Topology
--------
  Unit 1 ─[X_unit]─┐
                    ├─ Plant bus ─[X_ext]─ Infinite bus (V∠0)
  Unit 2 ─[X_unit]─┘

  The inter-machine reactance from unit 1 to unit 2 through the
  plant bus is  Xp = 2 × X_unit  (when both transformers are identical).

Model
-----
  Two classical 2nd-order machines.  Power equations (lossless network):

    Pe1 = (E1·V/Xext_1)·sin(δ1) + (E1·E2/Xp)·sin(δ1-δ2)
    Pe2 = (E2·V/Xext_2)·sin(δ2) - (E1·E2/Xp)·sin(δ1-δ2)

  where  Xext_i = X_unit_i + X_ext  (unit transformer + external line)

Figures produced
----------------
  1. Complex plane — in-phase (local) and anti-phase (intra-plant) modes
  2. Time domain  — δ₁₂(t) anti-phase oscillation vs δ_COI(t) in-phase
  3. Terminal power — Pe1+Pe2 (plant output) barely changes → invisible!
  4. Parameter map — fn_ip vs Xp and vs H (design / commissioning insight)

Usage
-----
  python ps_osc_intraplant.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eigvals, eig

# ── Parameters ────────────────────────────────────────────────────────────────
P = dict(
    H1=5.0, D1=1.0,
    H2=5.0, D2=1.0,
    X_unit=0.12,   # unit transformer reactance [p.u.]
    X_ext=0.60,    # external reactance plant bus → inf bus [p.u.]
    E1=1.05, E2=1.05,
    Pm1=0.8, Pm2=0.8,
    V=1.0, f0=50.0,
)
# Derived
def Xp(p):    return 2 * p['X_unit']           # inter-machine via plant bus
def Xext(p):  return p['X_unit'] + p['X_ext']  # unit i to infinite bus

# ── Model ─────────────────────────────────────────────────────────────────────

def omega_s(f0): return 2*np.pi*f0

def Pe_plant(d1, d2, p):
    Xe = Xext(p); Xpp = Xp(p)
    Pe1 = (p['E1']*p['V']/Xe)*np.sin(d1) + (p['E1']*p['E2']/Xpp)*np.sin(d1-d2)
    Pe2 = (p['E2']*p['V']/Xe)*np.sin(d2) - (p['E1']*p['E2']/Xpp)*np.sin(d1-d2)
    return Pe1, Pe2

def equilibrium(p):
    Xe = Xext(p)
    d1 = np.arcsin(p['Pm1']*Xe/(p['E1']*p['V']))
    d2 = np.arcsin(p['Pm2']*Xe/(p['E2']*p['V']))
    Xpp= Xp(p)
    for _ in range(500):
        Pe1, Pe2 = Pe_plant(d1, d2, p)
        c12 = p['E1']*p['E2']/Xpp * np.cos(d1-d2)
        J = np.array([
            [(p['E1']*p['V']/Xe)*np.cos(d1)+c12, -c12],
            [-c12, (p['E2']*p['V']/Xe)*np.cos(d2)+c12],
        ])
        dd = np.linalg.solve(J, [p['Pm1']-Pe1, p['Pm2']-Pe2])
        d1 += dd[0]; d2 += dd[1]
        if np.max(np.abs(dd)) < 1e-10: break
    return d1, d2

def linearise(p):
    d1, d2 = equilibrium(p)
    ws = omega_s(p['f0'])
    M1 = 2*p['H1']/ws; M2 = 2*p['H2']/ws
    Xe = Xext(p); Xpp = Xp(p)
    c12 = p['E1']*p['E2']/Xpp * np.cos(d1-d2)        # inter-machine coupling (always > 0)
    K11 = (p['E1']*p['V']/Xe)*np.cos(d1) + c12       # machine 1 self-stiffness
    K22 = (p['E2']*p['V']/Xe)*np.cos(d2) + c12       # machine 2 self-stiffness
    # Linearised A matrix from swing equations:
    #   dΔω1/dt = -K11/M1·Δδ1 + c12/M1·Δδ2 - D1/(2H1)·Δω1
    #   dΔω2/dt = +c12/M2·Δδ1 - K22/M2·Δδ2 - D2/(2H2)·Δω2
    A = np.array([
        [0,         1,                      0,         0                    ],
        [-K11/M1,  -p['D1']/(2*p['H1']),   c12/M1,    0                    ],
        [0,         0,                      0,         1                    ],
        [ c12/M2,   0,                     -K22/M2,  -p['D2']/(2*p['H2']) ],
    ])
    lam, vr = eig(A)
    return A, lam, vr, d1, d2, M1, M2

def identify_modes(lam):
    """Return (intra-plant idx, local idx) — intra-plant has higher freq."""
    pairs = []
    used  = set()
    for i, l in enumerate(lam):
        if i in used: continue
        # find conjugate: minimise |l - conj(lam[j])|  (zero when lam[j] = l*)
        cands = [(j, abs(l - lam[j].conjugate())) for j in range(len(lam))
                 if j != i and j not in used]
        if not cands: continue
        j = min(cands, key=lambda x: x[1])[0]
        pairs.append((i, j, abs(l.imag)/(2*np.pi)))
        used |= {i, j}
    pairs.sort(key=lambda x: x[2])
    return pairs   # [(i_low_fn, j_low_fn, fn_low), (i_high_fn, j_high_fn, fn_high)]

def rk4(f, t, x, dt, p):
    k1 = np.array(f(t,       x,         p))
    k2 = np.array(f(t+dt/2,  x+dt/2*k1, p))
    k3 = np.array(f(t+dt/2,  x+dt/2*k2, p))
    k4 = np.array(f(t+dt,    x+dt*k3,   p))
    return x + dt/6*(k1+2*k2+2*k3+k4)

def ode_plant(t, x, p):
    d1, w1, d2, w2 = x
    ws = omega_s(p['f0'])
    M1 = 2*p['H1']/ws; M2 = 2*p['H2']/ws
    Pe1, Pe2 = Pe_plant(d1, d2, p)
    return [
        w1, (p['Pm1']-Pe1-p['D1']*w1/ws)/M1,
        w2, (p['Pm2']-Pe2-p['D2']*w2/ws)/M2,
    ]

def simulate(p, d10, d20, perturb=0.10, tEnd=6.0, dt=2e-3):
    t = np.arange(0, tEnd, dt)
    X = np.zeros((len(t), 4))
    X[0] = [d10+perturb, 0, d20-perturb, 0]  # anti-phase perturbation
    for i in range(1, len(t)):
        X[i] = rk4(ode_plant, t[i-1], X[i-1], dt, p)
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
    A, lam, vr, d10, d20, M1, M2 = linearise(P)
    pairs = identify_modes(lam)
    # Higher freq = intra-plant (anti-phase), lower freq = in-phase (local/common)
    local_i, local_j, fn_local = pairs[0]
    ip_i, ip_j, fn_ip = pairs[1]

    zeta_ip    = -lam[ip_i].real    / abs(lam[ip_i])
    zeta_local = -lam[local_i].real / abs(lam[local_i])

    t, X = simulate(P, d10, d20, perturb=0.10, tEnd=6.0)
    d12   = np.degrees(X[:,0] - X[:,2])
    # COI angle (in-phase component)
    d_coi = np.degrees((M1*X[:,0] + M2*X[:,2])/(M1+M2))
    # Plant terminal power (sum of both units)
    Pe_tot = np.array([(Pe_plant(X[i,0], X[i,2], P)[0] + Pe_plant(X[i,0], X[i,2], P)[1])
                       for i in range(len(t))])

    # Parameter sweeps
    Xp_arr   = np.linspace(0.05, 0.6, 40)
    H_arr    = np.linspace(2,   12,  40)
    fn_Xp = []; fn_H_arr = []
    for xp in Xp_arr:
        pp = {**P, 'X_unit': xp/2}
        try:
            _, lm, *_ = linearise(pp)
            pr = identify_modes(lm)
            fn_Xp.append(pr[1][2])
        except Exception: fn_Xp.append(np.nan)
    for hi in H_arr:
        pp = {**P, 'H1': hi, 'H2': hi}
        try:
            _, lm, *_ = linearise(pp)
            pr = identify_modes(lm)
            fn_H_arr.append(pr[1][2])
        except Exception: fn_H_arr.append(np.nan)

    # ── Figure ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(13, 9), facecolor=DARK)
    fig.suptitle(
        f'Intra-Plant Mode  ·  Two identical units on shared bus  ·  '
        f'fn_ip = {fn_ip:.3f} Hz  ·  ζ = {zeta_ip:.3f}  '
        f'(local fn = {fn_local:.3f} Hz)',
        color=TEXT, fontsize=10, y=0.98)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32,
                           left=0.08, right=0.96, top=0.93, bottom=0.08)

    # ── A: Pole map ────────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, 'A  —  In-phase (local) vs Anti-phase (intra-plant) modes')
    for k, (i, j, fn_pair) in enumerate(pairs):
        col  = BLUE if k == 0 else GREEN
        name = 'in-phase (local)' if k == 0 else 'anti-phase (intra-plant)'
        for idx in [i, j]:
            ax.plot(lam[idx].real, lam[idx].imag, 'x', color=col, ms=10, mew=2.5)
        ax.plot([], [], 'x', color=col, ms=8, mew=2,
                label=f'{name}\nfn = {fn_pair:.3f} Hz')
    ax.axhline(0, color='#1c2030', lw=0.8)
    ax.axvline(0, color='#1c2030', lw=0.8)
    ax.axvspan(-30, 0, alpha=0.04, color=GREEN)
    ax.set_xlabel('σ  [rad/s]'); ax.set_ylabel('jω  [rad/s]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)
    ax.text(0.97, 0.05,
            f'Xp = {Xp(P):.2f} p.u.\nX_ext = {Xext(P):.2f} p.u.',
            transform=ax.transAxes, fontsize=8, color=MUTED,
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=DARK, edgecolor='#1c2030'))

    # ── B: Time domain ─────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, 'B  —  δ₁₂(t) anti-phase vs δ_COI(t) common mode')
    ax.plot(t, d12,   color=GREEN,  lw=1.8, label='δ₁₂ = δ₁−δ₂  (intra-plant, anti-phase)')
    ax.plot(t, d_coi - d_coi[0], color=BLUE, lw=1.2, ls='--',
            label='δ_COI − δ₀  (in-phase, common mode)')
    ax.axhline(0, color='#1c2030', lw=0.6)
    T_ip = 1/fn_ip
    ax.annotate(f'T_ip = {T_ip:.3f} s\nfn = {fn_ip:.3f} Hz',
                xy=(T_ip, max(d12)*0.6), color=GREEN, fontsize=8)
    ax.set_xlabel('Time  [s]'); ax.set_ylabel('Angle  [degrees]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)

    # ── C: Terminal power (invisible oscillation) ──────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, 'C  —  Plant Total Output Power Pe_plant(t)')
    ax.plot(t, Pe_tot, color=AMBER, lw=1.5)
    ax.axhline(P['Pm1']+P['Pm2'], color=MUTED, lw=0.8, ls='--',
               label=f'Pm_total = {P["Pm1"]+P["Pm2"]:.1f} p.u.')
    ax.set_ylim(P['Pm1']+P['Pm2'] - 0.1, P['Pm1']+P['Pm2'] + 0.1)
    ax.set_xlabel('Time  [s]'); ax.set_ylabel('Pe_total  [p.u.]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)
    ax.text(0.5, 0.15,
            '⚠ Intra-plant oscillation is nearly invisible\n'
            'in total plant output — only unit-level\n'
            'measurements (PMU on each unit) reveal it.',
            transform=ax.transAxes, fontsize=8.5, color=AMBER,
            ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#1e1a08', edgecolor=AMBER, alpha=0.9))

    # ── D: fn_ip vs Xp and H ──────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, 'D  —  Intra-Plant Frequency vs Xp and H')
    ax.plot(Xp_arr, fn_Xp, color=GREEN, lw=1.8, label='fn_ip vs Xp  (H=5 s)')
    ax2 = ax.twinx()
    ax2.set_facecolor(CARD)
    ax2.plot(H_arr * (Xp_arr[-1]-Xp_arr[0])/H_arr[-1] + Xp_arr[0],
             fn_H_arr, color=PURPLE, lw=1.8, ls='--', label='fn_ip vs H')
    ax.axvspan(0.1, 0.4, alpha=0.10, color=GREEN, label='typical Xp range')
    ax.axhspan(1.5, 4.0, alpha=0.07, color=GREEN)
    ax.set_xlabel('Xp = 2·X_unit  [p.u.]')
    ax.set_ylabel('fn_ip  [Hz]  (vs Xp)', color=GREEN)
    ax2.set_ylabel('fn_ip  [Hz]  (vs H)', color=PURPLE)
    ax.tick_params(axis='y', colors=GREEN)
    ax2.tick_params(colors=MUTED, labelsize=8)
    ax2.spines['right'].set_color('#1c2030')
    ax2.yaxis.label.set_color(PURPLE)
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labs1+labs2, fontsize=7, facecolor=DARK,
              edgecolor='#1c2030', labelcolor=TEXT)

    print(f"\n{'='*60}")
    print("INTRA-PLANT MODE  —  Two identical units on shared bus")
    print(f"{'='*60}")
    print(f"  H1={P['H1']}s  H2={P['H2']}s  X_unit={P['X_unit']}  X_ext={P['X_ext']}")
    print(f"  Xp (inter-unit)   = {Xp(P):.3f} p.u.")
    print(f"  Xext (unit→grid)  = {Xext(P):.3f} p.u.")
    print(f"  δ₁₀ = {np.degrees(d10):.2f}°   δ₂₀ = {np.degrees(d20):.2f}°")
    print(f"  Intra-plant (anti-phase) mode:")
    print(f"    fn_ip  = {fn_ip:.4f} Hz   ← range 1.5–4 Hz ✓")
    print(f"    ζ_ip   = {zeta_ip:.4f}")
    print(f"    λ_ip   = {lam[ip_i]:.4f}")
    print(f"  Local (in-phase) mode:")
    print(f"    fn_loc = {fn_local:.4f} Hz")
    print(f"    ζ_loc  = {zeta_local:.4f}")
    print(f"  Key insight: plant total power variation ≈ {np.std(Pe_tot)*100:.3f}% → invisible!")

    plt.savefig('/tmp/ps_osc_intraplant.png', dpi=130, facecolor=DARK, bbox_inches='tight')
    print("\n  Figure saved to /tmp/ps_osc_intraplant.png")
    plt.show()


if __name__ == '__main__':
    main()
