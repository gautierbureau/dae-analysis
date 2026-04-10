"""
15_kalman_filter.py  –  Control tab: Kalman Filter

Stochastic model:
    ẋ = A·x + B·u + w,   w ~ N(0, Qn)
    y = C·x + v,          v ~ N(0, Rn)

Filter CARE (dual to LQR CARE):
    A·S + S·Aᵀ - S·Cᵀ·Rn⁻¹·C·S + Qn = 0
Kalman gain: L = S·Cᵀ·Rn⁻¹

Duality:   LQR (A,B,Q,R)  ↔  KF (Aᵀ, Cᵀ, Qn, Rn)
"""

import os
import numpy as np
from scipy.linalg import solve_continuous_are
from model import P, linearise

def kalman_filter(p, Qn_scale=1.0, Rn_scale=1.0):
    A, B, C = linearise(p)

    A2  = A[:2, :2]
    C_y = C[0, :2].reshape(1, -1)   # (1,2)

    Qn = Qn_scale * np.eye(2)       # process noise covariance
    Rn = Rn_scale * np.array([[1.0]])  # measurement noise variance

    # ── Filter CARE via duality: solve LQR CARE on dual system ───
    # Dual system: (Aᵀ, Cᵀ, Qn, Rn)  →  P_dual
    # S_filter = P_dual
    S = solve_continuous_are(A2.T, C_y.T, Qn, Rn)
    L = (S @ C_y.T) / Rn[0, 0]    # L = S·Cᵀ·Rn⁻¹,  shape (2,1)

    # ── Observer error poles ──────────────────────────────────────
    Ao     = A2 - L @ C_y
    poles  = np.linalg.eigvals(Ao)

    # ── Estimation accuracy ───────────────────────────────────────
    sigma_x = np.sqrt(max(0, S[0, 0]))
    sigma_y = np.sqrt(max(0, S[1, 1]))

    # ── z-state Kalman gain (scalar, μ>0) ─────────────────────────
    lam3  = -p['c'] / p['e']
    # Steady-state z variance: from A_z·Sz + Sz·A_z + Qn_z = 0
    # A_z = lam3 = -c/e (scalar), Qn_z = Qn_scale
    # Solution: Sz = Qn_scale / (2·|lam3|)
    Sz   = Qn_scale / (2 * abs(lam3))
    lzKF = Sz / (Sz + Rn_scale)     # scalar Kalman gain

    mu = p['mu']
    print(f"μ = {mu}   Qn={Qn_scale}·I   Rn={Rn_scale}")
    print(f"\n── Filter CARE solution S (error covariance) ───────────")
    print(np.round(S, 8))
    print(f"\n── Kalman gain L = S·Cᵀ·Rn⁻¹ ──────────────────────────")
    print(f"  L = {L.flatten()}")
    print(f"\n── Observer poles (A - L·C) ────────────────────────────")
    for lam in poles:
        print(f"  λ = {lam:.6f}")
    print(f"\n── Estimation accuracy (1-σ) ───────────────────────────")
    print(f"  x: σ_x = √S[0,0] = {sigma_x:.6f}")
    print(f"  y: σ_y = √S[1,1] = {sigma_y:.6f}")
    print(f"\n── z-state Kalman  ─────────────────────────────────────")
    print(f"  z OL pole  = {lam3:.4f}")
    print(f"  Sz (variance) = Qn/(2|λz|) = {Sz:.6f}")
    print(f"  lzKF = Sz/(Sz+Rn) = {lzKF:.6f}")
    print(f"  Observable: {'Yes' if mu > 0 else 'No (μ=0)'}")

    print(f"\n── LQR–KF duality ──────────────────────────────────────")
    print(f"  LQR CARE:    Aᵀ·P + P·A - P·B·R⁻¹·Bᵀ·P + Q  = 0  →  K=R⁻¹BᵀP")
    print(f"  Filter CARE: A·S + S·Aᵀ - S·Cᵀ·Rn⁻¹·C·S + Qn = 0  →  L=SCᵀRn⁻¹")
    print(f"  Substitution: A↔Aᵀ, B↔Cᵀ, Q↔Qn, R↔Rn")

    # ── H2 norm connection ────────────────────────────────────────
    a, b, c, d, e, f2, mu2 = (p[k] for k in ['a','b','c','d','e','f','mu'])
    ae = a*(mu2-1)
    a1 = -ae*(d+f2)/(d*f2); a0 = (ae**2+b**2)/(d*f2); n0 = -b/(d*f2)
    if a1 > 0 and a0 > 0:
        H2 = np.sqrt(n0**2/(2*a1*a0))
        print(f"\n  ||H_y||₂ = {H2:.8f}  (output noise power per unit Qn)")

    return L, S, poles


if __name__ == '__main__':
    print("=== μ=0, Qn=1, Rn=1 ===")
    kalman_filter({**P, 'mu': 0.0}, Qn_scale=1.0, Rn_scale=1.0)

    print("\n=== μ=0, Qn=5 (trust measurement more) ===")
    kalman_filter({**P, 'mu': 0.0}, Qn_scale=5.0, Rn_scale=1.0)

    print("\n=== μ=2 (unstable — local validity only) ===")
    kalman_filter({**P, 'mu': 2.0}, Qn_scale=1.0, Rn_scale=1.0)

# ── Save mode (python 15_kalman_filter.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_kalman, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_kalman(_p)
    _save(_data, os.path.join(_out_dir, "15_kalman_f_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '15_kalman_f_default.json')}")
