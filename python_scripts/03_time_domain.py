"""
03_time_domain.py  –  Time Domain tab

Simulates x(t), y(t), z(t), r(t) for the nonlinear model and
overlays the μ=0 linear response for comparison.
Three modes: free, step, impulse.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from model import simulate, P

# ── Parameters ────────────────────────────────────────────────────
p_nl = {**P, 'mu': 2.0}        # nonlinear  (try mu < 1 to see decay)
p_lin = {**P, 'mu': 0.0}        # linear reference

MODE = 'free'   # 'free' | 'step' | 'impulse'

if MODE == 'free':
    s0 = np.array([1.0, 0.0, 0.5])
    u_fn = lambda t: 0.0
elif MODE == 'step':
    s0 = np.zeros(3)
    u_fn = lambda t: 1.0
else:                            # impulse
    s0 = np.array([1/p_nl['f'], 0.0, 0.0])  # x0 = B = [1/f, 0, 0]
    u_fn = lambda t: 0.0

# ── Simulate both ─────────────────────────────────────────────────
dt, steps = 0.05, 500
t, nl  = simulate(s0.copy(), u_fn, p_nl,  dt, steps)
_,  lin = simulate(s0.copy(), u_fn, p_lin, dt, steps)

x_nl,  y_nl,  z_nl  = nl[:,0],  nl[:,1],  nl[:,2]
x_lin, y_lin, z_lin = lin[:,0], lin[:,1], lin[:,2]
r_nl  = np.sqrt(x_nl**2  + y_nl**2)
r_lin = np.sqrt(x_lin**2 + y_lin**2)

# Algebraic output p = b·y
b = p_nl['b']
p_out_nl  = b * y_nl
p_out_lin = b * y_lin

# ── Limit cycle level ─────────────────────────────────────────────
mu = p_nl['mu']
r_LC = np.sqrt((mu-1)/mu) if mu > 1 else None

print(f"Mode: {MODE}  |  μ={mu}")
print(f"Final r  (nonlinear) = {r_nl[-1]:.6f}",
      f"  (analytical r_LC = {r_LC:.6f})" if r_LC else "")
print(f"Final z  (nonlinear) = {z_nl[-1]:.6f}",
      f"  (analytical z_LC = {mu-1:.6f})" if mu > 1 else "")
print(f"Final y  (nonlinear) = {y_nl[-1]:.6f}")

# ── Plot ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)

labels = [('x(t)', 'teal'), ('y(t)', 'steelblue'),
          ('r(t)=|x,y|', 'seagreen'), ('z(t)', 'goldenrod')]
signals_nl  = [x_nl,  y_nl,  r_nl,  z_nl]
signals_lin = [x_lin, y_lin, r_lin, z_lin]

for ax, (lbl, col), sig_nl, sig_lin in zip(axes, labels, signals_nl, signals_lin):
    ax.plot(t, sig_nl,  color=col,    lw=2,   label=f'{lbl} (μ={mu})')
    ax.plot(t, sig_lin, color='gray', lw=1.2, ls='--', alpha=0.6, label='μ=0 linear')
    if r_LC and lbl == 'r(t)=|x,y|':
        ax.axhline(r_LC, color='cyan', lw=1, ls=':', label=f'r_LC={r_LC:.4f}')
    if r_LC and lbl == 'z(t)':
        ax.axhline(mu-1, color='cyan', lw=1, ls=':', label=f'z_LC={mu-1:.4f}')
    ax.axhline(0, color='gray', lw=0.4)
    ax.set_ylabel(lbl)
    ax.legend(fontsize=8, loc='upper right')

axes[-1].set_xlabel('t (s)')
fig.suptitle(f'Time Domain — {MODE} response  (μ={mu})', y=1.01)
plt.tight_layout()
plt.savefig('time_domain.png', dpi=150)
plt.show()

# ── Save mode (python 03_time_domain.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_time_domain, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_time_domain(_p, 'free')
    _save(_data, os.path.join(_out_dir, "03_time_dom_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '03_time_dom_default.json')}")
