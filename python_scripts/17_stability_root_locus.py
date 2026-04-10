"""
17_stability_root_locus.py  –  Control tab: Stability

Root locus: closed-loop poles of K·H_y(s) under unity feedback
as gain K varies from 0 to K_max.

CL char. poly: s² + a1·s + (a0 + K·n0) = 0

Gain margin:  K_crit = -a0/n0  (only if n0 < 0, which holds here)
Phase margin: 180° + ∠H_y(jω_gc) at gain crossover |H_y|=1
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from model import P
from bode import build_tf_coeffs, Hjw

def root_locus(p, K_max=20.0, N=200):
    n0, a1, a0, *_ = build_tf_coeffs(p)

    K_vals = np.linspace(0, K_max, N)
    upper  = []   # imaginary part ≥ 0
    lower  = []
    real1  = []
    real2  = []

    for K in K_vals:
        a0cl  = a0 + K * n0
        disc  = a1**2 - 4 * a0cl
        if disc < 0:
            upper.append(complex(-a1/2,  np.sqrt(-disc)/2))
            lower.append(complex(-a1/2, -np.sqrt(-disc)/2))
            real1.append(None); real2.append(None)
        else:
            upper.append(None); lower.append(None)
            real1.append((-a1 + np.sqrt(disc)) / 2)
            real2.append((-a1 - np.sqrt(disc)) / 2)

    return K_vals, upper, lower, real1, real2, n0, a1, a0


def stability_margins(p):
    n0, a1, a0, nx1, nx0, wn = build_tf_coeffs(p)
    # Gain margin: where a0 + Kcrit·n0 = 0
    if n0 < 0:
        Kcrit = -a0 / n0
        print(f"  Gain margin K_crit = -a0/n0 = {Kcrit:.6f}")
        print(f"  (CL poles reach imaginary axis at K={Kcrit:.4f})")
    else:
        print("  Gain margin = ∞ (n0 > 0, no real crossover)")
        Kcrit = np.inf

    # Phase margin (K=1): find ω_gc where |H_y(jω)|=1
    ws   = np.linspace(0.001, 30, 10000)
    mags = np.abs(np.array([Hjw(w, n0, a1, a0) for w in ws]))
    idx  = np.argmin(np.abs(mags - 1.0))
    w_gc = ws[idx]
    ph   = np.angle(Hjw(w_gc, n0, a1, a0)) * 180 / np.pi
    PM   = 180.0 + ph
    print(f"  Phase margin PM = 180° + ∠H(jω_gc) = {PM:.2f}°  at ω_gc={w_gc:.4f}")
    return Kcrit, PM


if __name__ == '__main__':
    p = {**P, 'mu': 0.0}
    n0, a1, a0, *_ = build_tf_coeffs(p)
    mu = p['mu']

    print(f"μ = {mu}")
    print(f"\n── Open-loop TF H_y(s) = {n0:.4f} / (s²+{a1:.4f}s+{a0:.4f}) ──")
    print(f"\n── Stability margins (K=1 unity feedback) ──────────────")
    Kcrit, PM = stability_margins(p)

    # CL at K=1 and K=Kcrit
    for K_test in [0, 1, 5, Kcrit]:
        a0cl = a0 + K_test * n0
        disc  = a1**2 - 4*a0cl
        if disc < 0:
            pole = complex(-a1/2, np.sqrt(-disc)/2)
            print(f"  K={K_test:6.2f}: λ = {pole:.4f}  stable={pole.real<0}")
        else:
            s = np.sqrt(max(0,disc))
            print(f"  K={K_test:6.2f}: λ = {(-a1+s)/2:.4f}, {(-a1-s)/2:.4f}  real poles")

    # ── Plot root locus ────────────────────────────────────────────
    K_vals, upper, lower, r1, r2, *_ = root_locus(p)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.fill_betweenx([-5, 5], -10, 0, alpha=0.05, color='green')
    ax.axvline(0, color='gray', lw=0.8, ls='--')
    ax.axhline(0, color='gray', lw=0.8)

    # OL poles (K=0)
    for e in np.linalg.eigvals(np.array([[-a1/2, -np.sqrt(abs(a0-a1**2/4))],
                                         [ np.sqrt(abs(a0-a1**2/4)), -a1/2]])):
        pass  # just illustrative
    ols = [complex(-a1/2, np.sqrt(abs(a1**2/4 - a0))),
           complex(-a1/2, -np.sqrt(abs(a1**2/4 - a0)))]
    for lam in ols:
        ax.plot(lam.real, lam.imag, 'bx', ms=10, mew=2)

    # Locus
    u_re = [z.real if z else None for z in upper]
    u_im = [z.imag if z else None for z in upper]
    l_re = [z.real if z else None for z in lower]
    l_im = [z.imag if z else None for z in lower]
    ax.plot([x for x in u_re if x], [y for y in u_im if y], color='teal', lw=2, label='root locus')
    ax.plot([x for x in l_re if x], [y for y in l_im if y], color='teal', lw=2)

    # CL at K=1 (current)
    a0cl = a0 + 1.0 * n0
    d2   = a1**2 - 4*a0cl
    if d2 < 0:
        cl_p = complex(-a1/2, np.sqrt(-d2)/2)
        ax.plot(cl_p.real,  cl_p.imag, 'o', color='orange', ms=8, label=f'CL K=1')
        ax.plot(cl_p.real, -cl_p.imag, 'o', color='orange', ms=8)

    ax.set_xlim(-6, 1); ax.set_ylim(-4, 4)
    ax.set_xlabel('Re')
    ax.set_ylabel('Im')
    ax.set_title(f'Root Locus  K: 0 → {K_vals[-1]:.0f}   (μ={mu})')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('root_locus.png', dpi=150)
    plt.show()

# ── Save mode (python 17_stability_root_locus.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_stability, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_stability(_p)
    _save(_data, os.path.join(_out_dir, "17_stabilit_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '17_stabilit_default.json')}")
