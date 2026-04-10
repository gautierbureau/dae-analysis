"""
14_luenberger.py  –  Control tab: Luenberger Observer

Observer: ẋ̂ = A·x̂ + B·u + L·(y - C·x̂)
Error:    ė  = (A - L·C)·e,   e = x - x̂

Ackermann's formula:
    L = p_cl(Aᵀ) · Mo⁻¹ · eₙ

where Mo = [Cᵀ | Aᵀ·Cᵀ | (Aᵀ)²·Cᵀ] is the observability matrix (transposed form).

Dual rule: observer design on (A,C) ↔ controller design on (Aᵀ,Cᵀ).
"""

import os
import numpy as np
from model import P, linearise

def ackermann_observer(A2, C2, alpha1, alpha0):
    """Observer gain L via Ackermann on the dual system."""
    At = A2.T
    Ct = C2.reshape(-1, 1)   # column vector

    # Observability matrix: Mo = [Cᵀ | Aᵀ·Cᵀ]
    Mo = np.column_stack([Ct, At @ Ct])

    # Desired char. poly evaluated at Aᵀ
    At2 = At @ At
    pAt = At2 + alpha1 * At + alpha0 * np.eye(2)

    # L = p_cl(Aᵀ) · Mo⁻¹ · e₂
    e2 = np.array([0.0, 1.0])
    L  = (pAt @ np.linalg.inv(Mo) @ e2)   # shape (2,)
    return L

def luenberger(p, sigma_obs=-4.0, omega_obs=4.0):
    A, B, C = linearise(p)

    # 2×2 sub-system
    A2  = A[:2, :2]
    B2  = B[:2, 0]
    C_y = C[0, :2]    # y-output picks y-state: [0, 1]

    # Desired observer poles
    alpha1 = -2 * sigma_obs
    alpha0 = sigma_obs**2 + omega_obs**2

    L_y = ackermann_observer(A2, C_y, alpha1, alpha0)

    # Observer error dynamics
    Ao_y  = A2 - np.outer(L_y, C_y)
    obs_poles_y = np.linalg.eigvals(Ao_y)

    # Also design from x-output C_x = [1, 0]
    C_x  = C[2, :2]   # x-output
    L_x  = ackermann_observer(A2, C_x, alpha1, alpha0)
    Ao_x = A2 - np.outer(L_x, C_x)
    obs_poles_x = np.linalg.eigvals(Ao_x)

    # z-observer gain (scalar, μ>0)
    lam3     = -p['c'] / p['e']
    lam3_des = sigma_obs - 1        # place 1 unit further left
    lz       = lam3_des - lam3
    mu = p['mu']

    print(f"μ = {mu}   desired obs poles: {sigma_obs:.2f} ± j{omega_obs:.2f}")
    print(f"\n── y-output observer (C_y = {C_y}) ────────────────────")
    print(f"  L_y = {L_y}")
    print(f"  Achieved poles: {obs_poles_y}")
    print(f"  Error decay τ = {-1/sigma_obs:.4f} s  (1/|σ_obs|)")

    print(f"\n── x-output observer (C_x = {C_x}) ────────────────────")
    print(f"  L_x = {L_x}")
    print(f"  Achieved poles: {obs_poles_x}")

    print(f"\n── z-state observer (μ>0 only) ─────────────────────────")
    print(f"  z OL pole    = -c/e = {lam3:.4f}")
    print(f"  z desired    = {lam3_des:.4f}  (σ_obs - 1)")
    print(f"  lz           = {lz:.4f}  (scalar injection gain)")
    print(f"  z observable: {'Yes' if mu > 0 else 'No (μ=0, z decoupled)'}")

    print(f"\n── Separation principle ─────────────────────────────────")
    print(f"  CL combined matrix is block-triangular (A-BK over A-LC)")
    print(f"  → CL spectrum = ctrl poles ∪ obs poles  (for LINEAR systems)")
    if mu > 1:
        print(f"  WARNING: μ={mu}>1 → separation does NOT hold in general")
        print(f"  Nonlinear coupling ẽ→ẋ through μ·a·(1-r²) term")

    return L_y, obs_poles_y


if __name__ == '__main__':
    print("=== μ=0 (linear), obs poles at -4 ± 4j ===")
    luenberger({**P, 'mu': 0.0}, sigma_obs=-4.0, omega_obs=4.0)

    print("\n=== μ=0, slow observer (to show ratio effect) ===")
    luenberger({**P, 'mu': 0.0}, sigma_obs=-1.5, omega_obs=0.5)

    print("\n=== μ=1.5 (unstable OL) ===")
    luenberger({**P, 'mu': 1.5}, sigma_obs=-5.0, omega_obs=5.0)

# ── Save mode (python 14_luenberger.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_luenberger, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_luenberger(_p)
    _save(_data, os.path.join(_out_dir, "14_luenberg_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '14_luenberg_default.json')}")
