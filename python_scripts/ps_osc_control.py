"""
Oscillation Mode Demo — Control Mode (2–15 Hz)
===============================================
Fast control loops (AVR, PSS, HVDC) introduce eigenvalues above the
electromechanical mode.  At high AVR gain the control mode becomes
poorly damped or unstable before the electromechanical mode does.

Model: SMIB 3rd-order machine + SEXS exciter (4 states total)
--------------------------------------------------------------
  States: [delta, domega, E'q, Efd]
  Xs_tot = X'd_machine + X_line  (total transient reactance)

  dδ/dt    = Δω
  dΔω/dt   = (ωs/2H)·(Pm − Pe − D·Δω/ωs)
  dE'q/dt  = (Efd − E'q − (Xd−X'd_tot)·Id) / T'd0
  dEfd/dt  = (Ka·(Vref − Vt) − Efd) / Te

  Id   = (E'q − V·cos δ) / Xs_tot
  Iq   = V·sin δ / Xs_tot
  Pe   = E'q·Iq    (simplified round-rotor)
  Vt   ≈ terminal voltage (d-q decomposition, see terminal_voltage())

Figures produced
----------------
  1. Root locus  — eigenvalues vs Ka (0 → 250), EM and control modes traced
  2. Time domain — Vt(t) and δ(t) at Ka=150 showing control-mode oscillation
  3. Pole map    — Ka=30 (well-damped) vs Ka=150 (poorly-damped control mode)
  4. Damping map — ζ of EM mode and control mode vs Ka

Usage
-----
  python ps_osc_control.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import eigvals

# ── Parameters ────────────────────────────────────────────────────────────────
P = dict(
    H=5.0, D=2.0,
    Xd=1.8, Xdp=0.3,
    Xq=1.8, Xqp=0.3,
    Xline=0.5, Td0p=8.0,
    V=1.0, Pm=0.8, f0=50.0,
    Ka=50.0, Te=0.05,
)

# ── Model helpers ─────────────────────────────────────────────────────────────

def omega_s(p): return 2*np.pi*p['f0']

def machine_currents(delta, Eq, V, Xdp_tot, Xqp_tot):
    Id = (Eq - V*np.cos(delta)) / Xdp_tot
    Iq = V*np.sin(delta)         / Xqp_tot
    return Id, Iq

def terminal_voltage(delta, Eq, V, Xdp_tot, Xqp_tot, Xd_tot, Xq_tot):
    """Terminal voltage (machine side of X_line)."""
    Id, Iq = machine_currents(delta, Eq, V, Xdp_tot, Xqp_tot)
    Vd_t = V*np.sin(delta)  - Xq_tot*Iq
    Vq_t = V*np.cos(delta)  + Xd_tot*Id
    return np.sqrt(Vd_t**2 + Vq_t**2)

def equilibrium(p):
    """
    Self-contained equilibrium for SMIB + 3rd-order + AVR.
    Iterates (Efd → E'q → δ) until convergence.
    Returns x0 = [δ0, 0, E'q0, Efd0] and Vref.
    """
    Xdp_tot = p['Xdp'] + p['Xline']
    Xqp_tot = p['Xqp'] + p['Xline']
    Xd_tot  = p['Xd']  + p['Xline']  # ← for terminal voltage approximation
    Xq_tot  = p['Xq']  + p['Xline']

    Eq = 1.05   # initial guess
    for _ in range(300):
        Pe0 = p['Pm']
        arg = Pe0 * Xdp_tot / (Eq * p['V'])
        if abs(arg) > 1.0: arg = 0.99
        delta0 = np.arcsin(arg)
        Id, _ = machine_currents(delta0, Eq, p['V'], Xdp_tot, Xqp_tot)
        Efd0  = Eq + (p['Xd'] - p['Xdp']) * Id
        Eq_new = Efd0 - (p['Xd'] - p['Xdp']) * Id
        if abs(Eq_new - Eq) < 1e-9:
            break
        Eq = 0.7*Eq + 0.3*Eq_new

    Vt0  = terminal_voltage(delta0, Eq, p['V'], Xdp_tot, Xqp_tot, Xd_tot, Xq_tot)
    Vref = Vt0 + Efd0 / p['Ka']   # AVR steady-state: Ka·(Vref-Vt) = Efd → Vref = Vt + Efd/Ka
    return np.array([delta0, 0.0, Eq, Efd0]), Vref

def ode(t, x, p, Vref):
    delta, domega, Eq, Efd = x
    ws = omega_s(p); H = p['H']; D = p['D']
    Xdp_tot = p['Xdp'] + p['Xline']
    Xqp_tot = p['Xqp'] + p['Xline']
    Xd_tot  = p['Xd']  + p['Xline']
    Xq_tot  = p['Xq']  + p['Xline']
    Id, Iq  = machine_currents(delta, Eq, p['V'], Xdp_tot, Xqp_tot)
    Pe      = Eq * Iq
    Vt      = terminal_voltage(delta, Eq, p['V'], Xdp_tot, Xqp_tot, Xd_tot, Xq_tot)
    ddelta  = domega
    ddomega = (ws/(2*H)) * (p['Pm'] - Pe - D*domega/ws)
    dEq     = (-Eq - (p['Xd'] - p['Xdp'])*Id + Efd) / p['Td0p']
    dEfd    = (p['Ka']*(Vref - Vt) - Efd) / p['Te']
    return [ddelta, ddomega, dEq, dEfd]

def num_jac(p, x0, Vref, eps=1e-6):
    """Numerical Jacobian of the 4-state ODE."""
    x0 = np.array(x0, dtype=float)
    n  = len(x0)
    A  = np.zeros((n, n))
    f0 = np.array(ode(0, x0, p, Vref))
    for j in range(n):
        xp = x0.copy(); xp[j] += eps
        A[:, j] = (np.array(ode(0, xp, p, Vref)) - f0) / eps
    return A

def rk4(f, t, x, dt, **kw):
    k1 = np.array(f(t,       x,         **kw))
    k2 = np.array(f(t+dt/2,  x+dt/2*k1, **kw))
    k3 = np.array(f(t+dt/2,  x+dt/2*k2, **kw))
    k4 = np.array(f(t+dt,    x+dt*k3,   **kw))
    return x + dt/6*(k1+2*k2+2*k3+k4)

def simulate(p, x0, Vref, tEnd=3.0, dt=5e-4):
    t = np.arange(0, tEnd, dt)
    X = np.zeros((len(t), 4))
    X[0] = x0
    for i in range(1, len(t)):
        X[i] = rk4(ode, t[i-1], X[i-1], dt, p=p, Vref=Vref)
    return t, X

def classify(lam):
    """Return (em_lambda, ctrl_lambda) — EM is lowest-freq oscillatory pair."""
    osc = sorted([l for l in lam if abs(l.imag) > 0.05],
                 key=lambda l: abs(l.imag))
    em   = osc[0]  if len(osc) >= 2 else None
    ctrl = osc[-1] if len(osc) >= 2 else None
    return em, ctrl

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
    x0, Vref = equilibrium(P)
    A_base   = num_jac(P, x0, Vref)
    lam_base = eigvals(A_base)
    em0, ctrl0 = classify(lam_base)

    # Root locus vs Ka
    Ka_arr   = np.linspace(2, 250, 100)
    em_pts   = []   # (Re, Im, ζ) per Ka
    ctrl_pts = []

    for Ka in Ka_arr:
        pp = {**P, 'Ka': Ka}
        try:
            xi, Vr = equilibrium(pp)
            Ai = num_jac(pp, xi, Vr)
            li = eigvals(Ai)
            em, ct = classify(li)
            if em is not None:
                on_em = abs(em);   em_pts.append((em.real,   abs(em.imag),   -em.real/on_em   if on_em>0 else 0))
            else:
                em_pts.append((np.nan, np.nan, np.nan))
            if ct is not None:
                on_ct = abs(ct); ctrl_pts.append((ct.real, abs(ct.imag), -ct.real/on_ct if on_ct>0 else 0))
            else:
                ctrl_pts.append((np.nan, np.nan, np.nan))
        except Exception:
            em_pts.append((np.nan, np.nan, np.nan))
            ctrl_pts.append((np.nan, np.nan, np.nan))

    em_re,   em_im,   em_zeta   = zip(*em_pts)
    ctrl_re, ctrl_im, ctrl_zeta = zip(*ctrl_pts)

    # Eigenvalues at Ka=30 and Ka=150
    x30,  Vr30  = equilibrium({**P, 'Ka':  30})
    x150, Vr150 = equilibrium({**P, 'Ka': 150})
    lam30  = eigvals(num_jac({**P, 'Ka':  30},  x30,  Vr30))
    lam150 = eigvals(num_jac({**P, 'Ka': 150}, x150, Vr150))

    # Time-domain at Ka=150
    p150   = {**P, 'Ka': 150}
    x0_150 = x150 + np.array([0.05, 0, 0, 0])
    t, X   = simulate(p150, x0_150, Vr150, tEnd=3.0, dt=5e-4)

    # Vt along trajectory
    Xdp_tot = P['Xdp']+P['Xline']; Xqp_tot = P['Xqp']+P['Xline']
    Xd_tot  = P['Xd'] +P['Xline']; Xq_tot  = P['Xq'] +P['Xline']
    Vt_t = np.array([terminal_voltage(X[i,0], X[i,2], P['V'],
                                       Xdp_tot, Xqp_tot, Xd_tot, Xq_tot)
                     for i in range(len(t))])

    # ── Figure ────────────────────────────────────────────────────────────────
    fn_ctrl = abs(ctrl0.imag)/(2*np.pi) if ctrl0 is not None else 0
    fn_em   = abs(em0.imag)/(2*np.pi)   if em0   is not None else 0
    fig = plt.figure(figsize=(13, 9), facecolor=DARK)
    fig.suptitle(
        f'Control Mode  ·  SMIB + SEXS AVR (4 states)  ·  '
        f'Ka={P["Ka"]}, Te={P["Te"]} s  ·  '
        f'fn_EM={fn_em:.3f} Hz, fn_ctrl={fn_ctrl:.2f} Hz',
        color=TEXT, fontsize=10, y=0.98)
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.32,
                           left=0.08, right=0.96, top=0.93, bottom=0.08)

    # ── A: Root locus ──────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, 'A  —  Root Locus vs Ka  (EM mode + control mode)')
    sc1 = ax.scatter(em_re,   em_im,   c=Ka_arr, cmap='Blues',   s=10, vmin=0, vmax=250)
    sc2 = ax.scatter(ctrl_re, ctrl_im, c=Ka_arr, cmap='Purples', s=10, vmin=0, vmax=250)
    ax.scatter(em_re,   [-v for v in em_im],   c=Ka_arr, cmap='Blues',   s=10, vmin=0, vmax=250)
    ax.scatter(ctrl_re, [-v for v in ctrl_im], c=Ka_arr, cmap='Purples', s=10, vmin=0, vmax=250)
    ax.axvline(0, color=RED, lw=0.9, ls='--', alpha=0.7, label='RHP boundary')
    ax.axhline(0, color='#1c2030', lw=0.8)
    ax.axvspan(min([r for r in em_re if not np.isnan(r)], default=-10)-5, 0,
               alpha=0.04, color=GREEN)
    ax.set_xlabel('σ  [rad/s]'); ax.set_ylabel('jω  [rad/s]')
    ax.plot([], [], color=BLUE,   lw=3, label='EM mode')
    ax.plot([], [], color=PURPLE, lw=3, label='Control mode')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)

    # ── B: Time domain at Ka=150 ───────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, 'B  —  Vt(t) and δ(t) at Ka=150  (δ perturbation +2.9°)')
    ax.plot(t, Vt_t,              color=PURPLE, lw=1.4, label='Vt  [p.u.]')
    ax.axhline(Vr150, color=MUTED, lw=0.7, ls='--', label=f'Vref = {Vr150:.3f} p.u.')
    em150, ct150 = classify(lam150)
    if ct150 is not None:
        fn150 = abs(ct150.imag)/(2*np.pi)
        ax.text(0.98, 0.95, f'control mode\nfn ≈ {fn150:.2f} Hz\nζ ≈ {-ct150.real/abs(ct150):.3f}',
                transform=ax.transAxes, color=PURPLE, fontsize=8, ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=DARK, edgecolor=PURPLE))
    ax2 = ax.twinx()
    ax2.set_facecolor(CARD)
    ax2.plot(t, np.degrees(X[:,0]), color=BLUE, lw=1, ls='--', alpha=0.7, label='δ  [°]')
    ax2.set_ylabel('δ  [degrees]', color=BLUE)
    ax2.tick_params(colors=MUTED, labelsize=8); ax2.spines['right'].set_color('#1c2030')
    ax2.yaxis.label.set_color(BLUE)
    ax.set_xlabel('Time  [s]'); ax.set_ylabel('Vt  [p.u.]', color=PURPLE)
    ax.tick_params(axis='y', colors=PURPLE)
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labs1+labs2, fontsize=7.5, facecolor=DARK,
              edgecolor='#1c2030', labelcolor=TEXT)

    # ── C: Pole map Ka=30 vs Ka=150 ────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, 'C  —  Eigenvalues: Ka=30 (safe) vs Ka=150 (control mode active)')
    for lam_set, Ka_val, col, mk in [(lam30, 30, BLUE, 'o'), (lam150, 150, PURPLE, 'x')]:
        for l in lam_set:
            if abs(l.imag) > 0.05:
                ax.plot(l.real, l.imag, mk, color=col, ms=9, mew=2.2)
                ax.plot(l.real, -l.imag, mk, color=col, ms=9, mew=2.2)
            else:
                ax.plot(l.real, 0, 's', color=col, ms=7, mew=2, alpha=0.6)
        ax.plot([], [], mk, color=col, ms=7, mew=2, label=f'Ka={Ka_val}')
    ax.axvline(0, color=RED, lw=0.9, ls='--', alpha=0.7)
    ax.axhline(0, color='#1c2030', lw=0.8)
    ax.axvspan(-200, 0, alpha=0.04, color=GREEN)
    ax.set_xlabel('σ  [rad/s]'); ax.set_ylabel('jω  [rad/s]')
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT)

    # ── D: Damping ratio vs Ka ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, 'D  —  Damping ratio ζ vs Ka')
    valid_em   = [(Ka, z) for Ka, z in zip(Ka_arr, em_zeta)   if not np.isnan(z)]
    valid_ctrl = [(Ka, z) for Ka, z in zip(Ka_arr, ctrl_zeta) if not np.isnan(z)]
    if valid_em:
        ax.plot(*zip(*valid_em),   color=BLUE,   lw=1.8, label='EM mode  ζ')
    if valid_ctrl:
        ax.plot(*zip(*valid_ctrl), color=PURPLE, lw=1.8, label='Control mode  ζ')
    ax.axhline(0,    color=RED,   lw=1.0, ls='--', alpha=0.7, label='ζ = 0  (instability)')
    ax.axhline(0.05, color=GREEN, lw=0.8, ls=':',  alpha=0.8, label='ζ = 5% target')
    ax.axvline(P['Ka'], color=AMBER, lw=0.9, ls='--', label=f'current Ka={P["Ka"]}')
    ax.set_xlabel('Ka  (AVR gain)'); ax.set_ylabel('Damping ratio  ζ')
    ax.set_ylim(-0.5, 0.8)
    ax.legend(fontsize=7.5, facecolor=DARK, edgecolor='#1c2030', labelcolor=TEXT, ncol=2)

    print(f"\n{'='*60}")
    print("CONTROL MODE  —  SMIB + SEXS AVR (4 states)")
    print(f"{'='*60}")
    print(f"  H={P['H']} s  D={P['D']}  Xd={P['Xd']}  X'd={P['Xdp']}  T'd0={P['Td0p']} s")
    print(f"  Xline={P['Xline']}  Ka={P['Ka']}  Te={P['Te']} s")
    for Ka_show in [30, 50, 100, 150, 200]:
        pp = {**P, 'Ka': Ka_show}
        try:
            xi, Vr = equilibrium(pp)
            li = eigvals(num_jac(pp, xi, Vr))
            em, ct = classify(li)
            if em and ct:
                print(f"  Ka={Ka_show:3d}: EM  fn={abs(em.imag)/(2*np.pi):.3f}Hz  "
                      f"ζ={-em.real/abs(em):.3f} | "
                      f"ctrl fn={abs(ct.imag)/(2*np.pi):.2f}Hz  "
                      f"ζ={-ct.real/abs(ct):.3f}")
        except Exception as e:
            print(f"  Ka={Ka_show}: error — {e}")

    fig.set_facecolor(DARK)
    for ax_ in fig.get_axes():
        ax_.set_facecolor(CARD)
    plt.savefig('/tmp/ps_osc_control.png', dpi=130, facecolor=DARK, bbox_inches='tight')
    print("\n  Figure saved to /tmp/ps_osc_control.png")
    plt.show()


if __name__ == '__main__':
    main()
