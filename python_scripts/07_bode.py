"""
07_bode.py  –  Bode tab

Compute and plot magnitude + phase for H_y(jω) and H_x(jω).
Also plots μ=0 reference and marks ωn, H_x zero.

H_y(jω) = n0 / ((a0-ω²) + j·a1·ω)
H_x(jω) = (nx0 + j·ω·nx1) / ((a0-ω²) + j·a1·ω)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from model import P

def build_tf_coeffs(p):
    a, b, c, d, e, f, mu = p['a'], p['b'], p['c'], p['d'], p['e'], p['f'], p['mu']
    ae  = a * (mu - 1)
    n0  = -b / (d * f)
    a1  = -ae * (d + f) / (d * f)
    a0  = (ae**2 + b**2) / (d * f)
    nx1 = 1.0 / f
    nx0 = ae / (d * f)
    wn  = np.sqrt(abs(a0))
    return n0, a1, a0, nx1, nx0, wn

def Hjw(w, n0, a1, a0):
    denom = (a0 - w**2) + 1j * a1 * w
    return n0 / denom

def Hxjw(w, nx0, nx1, a1, a0):
    num   = nx0 + 1j * w * nx1
    denom = (a0 - w**2) + 1j * a1 * w
    return num / denom

def bode(p, N=500):
    n0, a1, a0, nx1, nx0, wn = build_tf_coeffs(p)
    w = np.logspace(-2, 2, N)

    Hy  = np.array([Hjw(wi, n0, a1, a0)   for wi in w])
    Hx  = np.array([Hxjw(wi, nx0, nx1, a1, a0) for wi in w])

    mag_y  = 20 * np.log10(np.abs(Hy) + 1e-15)
    mag_x  = 20 * np.log10(np.abs(Hx) + 1e-15)
    ph_y   = np.angle(Hy) * 180 / np.pi
    ph_x   = np.angle(Hx) * 180 / np.pi

    return w, mag_y, mag_x, ph_y, ph_x, n0, a1, a0, nx1, nx0, wn


def print_freq_table(p):
    n0, a1, a0, nx1, nx0, wn = build_tf_coeffs(p)
    freqs = [0.01, 0.1, 0.25, 0.5, wn, 1.0, 2.0, 5.0, 10.0]
    print(f"\n  {'ω':>8}  {'|H_y|':>9}  {'H_y dB':>8}  {'∠H_y':>8}  "
          f"{'|H_x|':>9}  {'H_x dB':>8}  {'∠H_x':>8}")
    print("  " + "-"*72)
    for wi in freqs:
        hy = Hjw(wi, n0, a1, a0)
        hx = Hxjw(wi, nx0, nx1, a1, a0)
        label = f"{wi:.4f}" if wi != wn else f"ωn={wi:.4f}"
        print(f"  {label:>8}  {abs(hy):>9.5f}  {20*np.log10(abs(hy)+1e-15):>8.3f}  "
              f"{np.angle(hy)*180/np.pi:>8.2f}°  {abs(hx):>9.5f}  "
              f"{20*np.log10(abs(hx)+1e-15):>8.3f}  {np.angle(hx)*180/np.pi:>8.2f}°")


if __name__ == '__main__':
    p_nl  = {**P, 'mu': 0.7}
    p_lin = {**P, 'mu': 0.0}

    print(f"Bode data  (μ={p_nl['mu']})")
    print_freq_table(p_nl)

    n0, a1, a0, nx1, nx0, wn = build_tf_coeffs(p_nl)
    print(f"\nDC gain H_y(0) = n0/a0     = {n0/a0:.6f}")
    print(f"DC gain H_x(0) = nx0/a0    = {nx0/a0:.6f}")
    print(f"H_x zero       = -ae/d     = {-p_nl['a']*(p_nl['mu']-1)/p_nl['d']:.6f}")
    if a1 > 0:
        print(f"||H_y||2       = √(n0²/2a1a0) = {np.sqrt(n0**2/(2*a1*a0)):.6f}")

    # ── Plot ──────────────────────────────────────────────────────
    w_nl, my, mx, py, px, *_ = bode(p_nl)
    w_l,  my0,_,  py0, _, *_ = bode(p_lin)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.semilogx(w_l,  my0, '--', color='gray',   lw=1.2, alpha=0.5, label='H_y μ=0')
    ax1.semilogx(w_nl, my,  '-',  color='#5b9cf6', lw=2,   label=f'H_y μ={p_nl["mu"]}')
    ax1.semilogx(w_nl, mx,  '--', color='#3dd4c8', lw=2,   label=f'H_x μ={p_nl["mu"]}')
    ax1.axvline(wn, color='goldenrod', lw=1, ls=':', label=f'ωn={wn:.3f}')
    ax1.set_ylabel('Magnitude (dB)')
    ax1.legend(fontsize=8)
    ax1.grid(True, which='both', alpha=0.3)

    ax2.semilogx(w_l,  py0, '--', color='gray',    lw=1.2, alpha=0.5, label='∠H_y μ=0')
    ax2.semilogx(w_nl, py,  '-',  color='#f0c040',  lw=2,   label=f'∠H_y μ={p_nl["mu"]}')
    ax2.semilogx(w_nl, px,  '--', color='#f5894e',  lw=2,   label=f'∠H_x μ={p_nl["mu"]}')
    ax2.axvline(wn, color='goldenrod', lw=1, ls=':')
    ax2.set_ylabel('Phase (°)')
    ax2.set_xlabel('ω (rad/s)')
    ax2.legend(fontsize=8)
    ax2.grid(True, which='both', alpha=0.3)

    fig.suptitle(f'Bode Plot  (μ={p_nl["mu"]})')
    plt.tight_layout()
    plt.savefig('bode.png', dpi=150)
    plt.show()

# ── Save mode (python 07_bode.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_bode, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_bode(_p)
    _save(_data, os.path.join(_out_dir, "07_bode_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '07_bode_default.json')}")
