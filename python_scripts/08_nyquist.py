"""
08_nyquist.py  –  Nyquist tab

Nyquist criterion:  Z = P - N
  Z = number of closed-loop RHP poles
  P = number of open-loop RHP poles
  N = number of clockwise encirclements of -1

For stable OL (P=0): stable CL ↔ N=0 (no encirclement of -1).
Gain margin  = 1 / |H(j·ω_pc)|  at phase crossover ω_pc (∠H = -180°)
Phase margin = 180° + ∠H(j·ω_gc) at gain crossover ω_gc  (|H| = 1)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from model import P
from bode import Hjw, Hxjw, build_tf_coeffs

def nyquist_data(p, N=600):
    n0, a1, a0, nx1, nx0, wn = build_tf_coeffs(p)
    # Map ω ∈ [0, ∞) via tan parameterisation (avoids infinity)
    t   = np.linspace(0, np.pi/2 * 0.9999, N)
    w   = np.tan(t)
    Hy  = np.array([Hjw(wi, n0, a1, a0)        for wi in w])
    Hx  = np.array([Hxjw(wi, nx0, nx1, a1, a0) for wi in w])
    return w, Hy, Hx, n0, a1, a0, nx1, nx0

def stability_margins(p):
    n0, a1, a0, nx1, nx0, wn = build_tf_coeffs(p)
    # Gain margin: find ω where phase = -180° → for H_y, ∠H = -atan2(a1ω, a0-ω²)
    # Phase = -180° when a0-ω²=0 and a1>0 → ω_pc = √a0 = ωn (only for 2nd order)
    # |H_y(j·ωn)| = |n0| / (a1·ωn)
    if a1 > 0:
        w_pc = np.sqrt(a0)          # phase crossover frequency
        GM   = 1.0 / abs(Hjw(w_pc, n0, a1, a0))
    else:
        GM, w_pc = np.inf, None     # unstable OL

    # Phase margin: find ω where |K·H_y(jω)| = 1 (K=1)
    # Numerically search
    ws   = np.linspace(0.01, 20, 5000)
    mags = np.abs([Hjw(wi, n0, a1, a0) for wi in ws])
    idx  = np.argmin(np.abs(mags - 1.0))
    w_gc = ws[idx]
    ph_gc = np.angle(Hjw(w_gc, n0, a1, a0)) * 180 / np.pi
    PM    = 180 + ph_gc

    return GM, PM, w_pc, w_gc

if __name__ == '__main__':
    p_nl  = {**P, 'mu': 0.5}
    p_lin = {**P, 'mu': 0.0}

    w_nl, Hy_nl, Hx_nl, n0, a1, a0, nx1, nx0 = nyquist_data(p_nl)
    w_l,  Hy_l,  _,     *_ = nyquist_data(p_lin)

    # ── Print margins ─────────────────────────────────────────────
    GM, PM, w_pc, w_gc = stability_margins(p_nl)
    dc_y = n0/a0
    dc_x = nx0/a0 if abs(a0)>1e-12 else 0
    print(f"μ = {p_nl['mu']}")
    print(f"H_y(0) = {dc_y:.6f}   H_x(0) = {dc_x:.6f}")
    print(f"Gain margin  GM = {GM:.4f}  at ω_pc = {w_pc:.4f} r/s")
    print(f"Phase margin PM = {PM:.2f}°  at ω_gc = {w_gc:.4f} r/s")
    print(f"CL stable: {abs(dc_y) < 1}")

    # ── Plot ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 8))

    # μ=0 reference (gray dashed)
    ax.plot(Hy_l.real, Hy_l.imag, '--', color='gray', lw=1.2, alpha=0.45, label='H_y μ=0')
    ax.plot(Hy_l.real, -Hy_l.imag,'--', color='gray', lw=1.2, alpha=0.45)

    # H_y positive branch + conjugate
    ax.plot(Hy_nl.real,  Hy_nl.imag,  color='#5b9cf6', lw=2,   label=f'H_y μ={p_nl["mu"]}')
    ax.plot(Hy_nl.real, -Hy_nl.imag, '--', color='#5b9cf6', lw=1.5, alpha=0.55)

    # H_x positive branch + conjugate
    ax.plot(Hx_nl.real,  Hx_nl.imag,  color='#3dd4c8', lw=2,   label=f'H_x μ={p_nl["mu"]}')
    ax.plot(Hx_nl.real, -Hx_nl.imag, '--', color='#3dd4c8', lw=1.5, alpha=0.55)

    # Critical point -1
    ax.plot(-1, 0, 'rx', ms=12, mew=2.5, label='critical point -1')

    # DC start dots
    ax.plot(dc_y, 0, 'o', color='#5b9cf6', ms=7)
    ax.plot(dc_x, 0, 'o', color='#3dd4c8', ms=6)

    ax.axhline(0, color='gray', lw=0.5)
    ax.axvline(0, color='gray', lw=0.5, ls='--')
    ax.set_xlabel('Re H(jω)')
    ax.set_ylabel('Im H(jω)')
    ax.set_title(f'Nyquist Plot  (μ={p_nl["mu"]})\nGM={GM:.3f}  PM={PM:.2f}°')
    ax.legend(fontsize=9)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('nyquist.png', dpi=150)
    plt.show()

# ── Save mode (python 08_nyquist.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_nyquist, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_nyquist(_p)
    _save(_data, os.path.join(_out_dir, "08_nyquist_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '08_nyquist_default.json')}")
