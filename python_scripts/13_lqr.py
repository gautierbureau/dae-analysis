"""
13_lqr.py  –  Control tab: LQR

Minimise  J = ∫₀^∞ (xᵀQx + u²/R) dt
Continuous Algebraic Riccati Equation (CARE):
    AᵀP + PA - P·B·R⁻¹·Bᵀ·P + Q = 0
Optimal gain: K = R⁻¹·Bᵀ·P

Uses scipy.linalg.solve_continuous_are for the CARE.
"""

import os
import numpy as np
from scipy.linalg import solve_continuous_are
from model import P, linearise

def lqr(p, Q_scale=1.0, R_scale=1.0):
    A, B, _ = linearise(p)

    # 2×2 sub-system
    A2 = A[:2, :2]
    B2 = B[:2, :]   # (2,1)

    Q = Q_scale * np.eye(2)
    R = R_scale * np.array([[1.0]])

    # ── Solve CARE via scipy ──────────────────────────────────────
    P_mat = solve_continuous_are(A2, B2, Q, R)
    K     = np.linalg.solve(R, B2.T @ P_mat).flatten()   # R⁻¹·Bᵀ·P

    # ── Closed-loop ───────────────────────────────────────────────
    Acl   = A2 - B2 @ K.reshape(1, -1)
    poles = np.linalg.eigvals(Acl)
    wn_cl = np.sqrt(np.abs(poles[0])**2)

    # ── Optimal cost from x0=[1,0] ────────────────────────────────
    x0 = np.array([1.0, 0.0])
    J_star = x0 @ P_mat @ x0

    mu = p['mu']
    print(f"μ = {mu}   Q={Q_scale}·I   R={R_scale}")
    print(f"\n── CARE solution P ─────────────────────────────────────")
    print(np.round(P_mat, 6))
    print(f"\n── Optimal gain K = R⁻¹·BᵀP ───────────────────────────")
    print(f"  K = {K}")
    print(f"\n── Closed-loop poles ───────────────────────────────────")
    for lam in poles:
        print(f"  λ = {lam:.6f}")
    print(f"  ωn_cl = {abs(poles[0]):.4f} r/s")
    print(f"\n── LQR properties ──────────────────────────────────────")
    print(f"  Optimal cost J* = x0ᵀ·P·x0 = {J_star:.6f}  (x0=[1,0])")
    print(f"  P[0,0]: cost of unit x-displacement = {P_mat[0,0]:.6f}")
    print(f"  P[1,1]: cost of unit y-displacement = {P_mat[1,1]:.6f}")
    print(f"\n── Stability guarantees (for stable OL) ────────────────")
    print(f"  Gain margin: ∞ (infinite for LQR by theory)")
    print(f"  Phase margin: ≥ 60° for SISO LQR by theory")

    if mu > 1:
        print(f"\n── Nonlinear note (μ={mu}) ──────────────────────────────")
        r_LC = np.sqrt((mu-1)/mu)
        print(f"  Origin is OL unstable; K stabilises origin locally.")
        print(f"  Limit cycle at r_LC={r_LC:.4f} may still attract large ICs.")

    return K, P_mat, poles


if __name__ == '__main__':
    print("=== μ=0, Q=I, R=1 ===")
    K, P_mat, poles = lqr({**P, 'mu': 0.0}, Q_scale=1.0, R_scale=1.0)

    print("\n=== μ=0, Q=10·I, R=1  (more aggressive) ===")
    lqr({**P, 'mu': 0.0}, Q_scale=10.0, R_scale=1.0)

    print("\n=== μ=0, Q=I, R=10  (energy-saving) ===")
    lqr({**P, 'mu': 0.0}, Q_scale=1.0, R_scale=10.0)

# ── Save mode (python 13_lqr.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_lqr, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_lqr(_p)
    _save(_data, os.path.join(_out_dir, "13_lqr_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '13_lqr_default.json')}")
