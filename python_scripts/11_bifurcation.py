"""
11_bifurcation.py  –  Bifurcation tab

Traces the steady-state amplitude r_∞ = sqrt(x²+y²) versus μ.

Analytical formula (for f = d):
    ṙ = r · a · (μ-1 - μ·r²) / f
    Fixed points: r=0 (unstable for μ>1) and r_LC = sqrt((μ-1)/μ)

Numerical: simulate each μ value and read off the final r.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from model import simulate

P_base = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0)

mu_values = np.linspace(0, 4, 61)

with np.errstate(invalid="ignore", divide="ignore"):
    r_anal = np.where(mu_values > 1, np.sqrt((mu_values - 1) / mu_values), 0.0)

r_num = []
for mu in mu_values:
    p = {**P_base, 'mu': mu}
    s0 = np.array([0.5, 0.0, 0.0])
    t, traj = simulate(s0, lambda t: 0.0, p, dt=0.1, steps=400)
    # Average |r| over last 30 steps (captures limit cycle)
    r_last = np.sqrt(traj[-30:, 0]**2 + traj[-30:, 1]**2)
    r_num.append(r_last.mean())

r_num = np.array(r_num)

print("μ      r_analytical   r_numerical   diff")
print("-"*50)
for mu, ra, rn in zip(mu_values[::5], r_anal[::5], r_num[::5]):
    print(f"{mu:.2f}   {ra:.6f}     {rn:.6f}    {abs(ra-rn):.2e}")

print(f"\nHopf bifurcation at μ=1")
print(f"  ωH = b/sqrt(d·f) = {P_base['b']/np.sqrt(P_base['d']*P_base['f']):.6f} r/s")

mu_test = 2.0
r_lc = np.sqrt((mu_test-1)/mu_test)
z_lc = mu_test - 1
print(f"\nAt μ={mu_test}:")
print(f"  r_LC = sqrt((μ-1)/μ) = {r_lc:.6f}")
print(f"  z_LC = μ - 1         = {z_lc:.6f}")

# ── Radial stability: dr/dt = r·a·(μ-1-μ·r²)/f ──────────────────
# Linearise around r_LC: let r = r_LC + δr
# d(δr)/dt = r_LC · a · (-2μ·r_LC) / f · δr  = -2a(μ-1)/f · δr
a, f2 = P_base['a'], P_base['f']
mu_ex = 2.0
r_lc_ex = np.sqrt((mu_ex-1)/mu_ex)
eigenvalue_radial = r_lc_ex * a * (-2*mu_ex*r_lc_ex) / f2
print(f"\nRadial eigenvalue at r_LC (μ=2): {eigenvalue_radial:.6f}  (< 0 → stable ✓)")

# ── Plot ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

ax.fill_between(mu_values[mu_values<=1], 0, 1.15, alpha=0.06, color='steelblue', label='stable origin')
ax.fill_between(mu_values[mu_values>=1], 0, 1.15, alpha=0.05, color='teal',      label='limit cycle')
ax.axvline(1, color='goldenrod', lw=1.8, ls='--', label='Hopf μ=1')

# Origin branch: stable for μ<1, unstable for μ>1
ax.plot(mu_values[mu_values<=1], np.zeros(sum(mu_values<=1)), color='steelblue', lw=2.5, label='r=0 (stable)')
ax.plot(mu_values[mu_values>=1], np.zeros(sum(mu_values>=1)), '--', color='tomato',    lw=2, label='r=0 (unstable)')

# Limit cycle branches
ax.plot(mu_values, r_anal, color='teal',     lw=2.5, label='analytical √((μ-1)/μ)  [f=d]')
ax.plot(mu_values, r_num,  '--', color='seagreen', lw=2, label='numerical (simulation)')

ax.set_xlim(0, 4)
ax.set_ylim(-0.03, 1.15)
ax.set_xlabel('μ')
ax.set_ylabel('r_∞ = lim sqrt(x²+y²)')
ax.set_title('Bifurcation Diagram')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('bifurcation.png', dpi=150)
plt.show()

# ── Save mode (python 11_bifurcation.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_bifurcation, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_bifurcation(_p)
    _save(_data, os.path.join(_out_dir, "11_bifurcat_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '11_bifurcat_default.json')}")
