"""
02_phase_portrait.py  –  Phase Portrait tab

Integrates trajectories from 8 different initial conditions
and plots the x-y phase portrait.  Also draws the analytical
limit cycle circle r_LC = sqrt((μ-1)/μ) when μ > 1.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from model import simulate, P

# ── Parameters  (try mu=2.0 to see the limit cycle) ─────────────
p = {**P, 'mu': 2.0}
a, b, d, f, mu = p['a'], p['b'], p['d'], p['f'], p['mu']

# ── Initial conditions spread inside and outside unit circle ──────
ICs = [
    [0.15,  0.00, 0],
    [0.00,  0.30, 0],
    [0.50,  0.20, 0],
    [0.70,  0.00, 0],
    [1.40,  0.00, 0],
    [0.00,  1.50, 0],
    [1.10,  0.80, 0],
    [1.80, -0.30, 0],
]

# ── Simulate ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 7))

colors = plt.cm.tab10(np.linspace(0, 1, len(ICs)))
for s0, col in zip(ICs, colors):
    t, traj = simulate(np.array(s0, float), lambda t: 0.0, p, dt=0.05, steps=500)
    ax.plot(traj[:, 0], traj[:, 1], color=col, lw=1.5, alpha=0.85)
    ax.plot(s0[0], s0[1], 'o', color=col, ms=5)   # start dot

# ── Analytical limit cycle (valid for f = d) ─────────────────────
if mu > 1:
    r_LC = np.sqrt((mu - 1) / mu)
    theta = np.linspace(0, 2*np.pi, 200)
    ax.plot(r_LC*np.cos(theta), r_LC*np.sin(theta),
            '--', color='cyan', lw=2, label=f'LC  r={r_LC:.4f}')
    print(f"Limit cycle radius  r_LC = sqrt((μ-1)/μ) = {r_LC:.6f}")
    print(f"  z at limit cycle  z_LC = μ-1            = {mu-1:.6f}")
else:
    print("μ ≤ 1: stable origin, no limit cycle")

# ── Origin marker ─────────────────────────────────────────────────
marker = 'rx' if mu > 1 else 'b+'
ax.plot(0, 0, marker, ms=10, mew=2, label='origin')

# ── Vector field (subsampled) ─────────────────────────────────────
xs = np.linspace(-2, 2, 18)
ys = np.linspace(-2, 2, 18)
for xi in xs:
    for yi in ys:
        r2 = xi*xi + yi*yi
        vx = (-a*xi + mu*a*(1-r2)*xi + b*yi) / f
        vy = (-b*xi - a*yi + mu*a*(1-r2)*yi) / d
        norm = np.hypot(vx, vy) + 1e-9
        ax.quiver(xi, yi, vx/norm, vy/norm,
                  scale=28, width=0.003, alpha=0.25, color='gray')

ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.axhline(0, color='gray', lw=0.5)
ax.axvline(0, color='gray', lw=0.5)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title(f'Phase Portrait  μ={mu}  (a={a}, b={b}, d={d}, f={f})')
ax.legend()
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig('phase_portrait.png', dpi=150)
plt.show()

# ── Save mode (python 02_phase_portrait.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_phase_portrait, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_phase_portrait(_p)
    _save(_data, os.path.join(_out_dir, "02_phase_po_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '02_phase_po_default.json')}")
