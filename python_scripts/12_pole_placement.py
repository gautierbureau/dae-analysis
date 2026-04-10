"""
12_pole_placement.py  –  Control tab: Pole Placement (Ackermann)

Ackermann's formula for 2×2 sub-system:
    K = e₂ᵀ · Mc⁻¹ · p_cl(A)

where:
  Mc     = [B₂ | A₂·B₂]                  (2×2 controllability matrix)
  p_cl(A)= A₂² + α₁·A₂ + α₀·I           (desired char. poly at A)
  α₁, α₀  from desired closed-loop poles μ₁,₂ = σ_des ± j·ω_des

Pre-compensator N for unit DC gain:
    N = -1 / (C_y · (A_cl)⁻¹ · B₂)
"""

import os
import numpy as np
from model import P, linearise

def ackermann_2x2(A2, B2, alpha1, alpha0):
    """Compute feedback gain K by Ackermann's formula."""
    # Step 1: controllability matrix Mc = [B2 | A2·B2]
    Mc = np.column_stack([B2, A2 @ B2])   # 2×2
    assert abs(np.linalg.det(Mc)) > 1e-10, "System not controllable"

    # Step 2: desired char. poly evaluated at A2
    A2sq = A2 @ A2
    pA2  = A2sq + alpha1 * A2 + alpha0 * np.eye(2)

    # Step 3: K = e₂ᵀ · Mc⁻¹ · p_cl(A2)
    e2 = np.array([0.0, 1.0])              # last basis vector
    K  = e2 @ np.linalg.inv(Mc) @ pA2     # shape (2,)
    return K

def pole_placement(p, sigma_des=-2.0, omega_des=2.0):
    A, B, _ = linearise(p)

    # 2×2 sub-system (x-y block)
    A2 = A[:2, :2]
    B2 = B[:2, :]        # shape (2,1)
    B2v = B2[:, 0]       # flatten to (2,)

    # Desired poles: σ ± j·ω  →  char poly λ²+α₁λ+α₀
    alpha1 = -2 * sigma_des
    alpha0 = sigma_des**2 + omega_des**2
    wn_des = np.sqrt(alpha0)
    zeta_des = alpha1 / (2 * wn_des)

    K = ackermann_2x2(A2, B2v, alpha1, alpha0)

    # ── Closed-loop A ─────────────────────────────────────────────
    Acl = A2 - np.outer(B2v, K)
    cl_poles = np.linalg.eigvals(Acl)

    # ── Pre-compensator N for DC=1 ────────────────────────────────
    # N = -1 / (C_y · Acl⁻¹ · B2)   where C_y = [0, 1]
    Cy = np.array([0.0, 1.0])
    AclInvB = np.linalg.solve(Acl, B2v)
    dc_cl   = Cy @ AclInvB
    N       = -1.0 / dc_cl if abs(dc_cl) > 1e-12 else 0.0

    print(f"μ = {p['mu']}   desired poles: {sigma_des:.2f} ± j{omega_des:.2f}")
    print(f"\n── Desired char. polynomial ────────────────────────────")
    print(f"  α₁ = 2|σ|    = {alpha1:.4f}")
    print(f"  α₀ = σ²+ω²   = {alpha0:.4f}")
    print(f"  ωn_desired   = {wn_des:.4f} r/s")
    print(f"  ζ_desired    = {zeta_des:.4f}")

    print(f"\n── Ackermann result ────────────────────────────────────")
    print(f"  K = [k₁, k₂] = {K}")
    print(f"  N             = {N:.6f}  (pre-compensator)")

    print(f"\n── Verification: closed-loop poles ─────────────────────")
    for lam in cl_poles:
        print(f"  λ = {lam:.6f}   (desired: {sigma_des:.4f} ± j{omega_des:.4f})")
    print(f"  Match: {np.allclose(sorted(cl_poles.real), [sigma_des, sigma_des], atol=1e-6)}")

    # CL DC gain with N applied
    b = p['b']; d = p['d']; f2 = p['f']
    a1_cl = alpha1
    a0_cl = alpha0
    n0_cl = -b/(d*f2)
    dc_gain = N * n0_cl / a0_cl
    print(f"  CL DC gain (N applied) = {dc_gain:.4f}  (should ≈ 1.0)")

    return K, N, cl_poles


if __name__ == '__main__':
    print("=== μ=0  default poles σ=-2, ω=2 ===")
    K, N, poles = pole_placement({**P, 'mu': 0.0}, sigma_des=-2.0, omega_des=2.0)

    print("\n=== μ=0  Butterworth  σ=ω → ζ=0.707 ===")
    pole_placement({**P, 'mu': 0.0}, sigma_des=-2.0, omega_des=2.0)

    print("\n=== μ=1.5 (unstable OL) — controller must overcome instability ===")
    pole_placement({**P, 'mu': 1.5}, sigma_des=-3.0, omega_des=3.0)

# ── Save mode (python 12_pole_placement.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_pole_placement, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_pole_placement(_p)
    _save(_data, os.path.join(_out_dir, "12_pole_pla_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '12_pole_pla_default.json')}")
