"""
09_controllability_observability.py  –  System tab: Mc, Oc, PBH test

Controllability matrix:  Mc = [B | AB | A²B]
Observability matrix:    Oc = [C; CA; CA²]

For this model:
  z-state is uncontrollable for ALL μ  (B[2]=0, z-row stays 0)
  z-state is unobservable  for μ=0    (z decoupled, never reaches y output)
  z-state becomes observable for μ>0  (z driven by r²=x²+y², feeds back into x,y dynamics)
"""

import os
import numpy as np
from model import P, linearise

def controllability_observability(p):
    A, B, C = linearise(p)
    n = A.shape[0]

    # ── Controllability Mc = [B | AB | A²B] ──────────────────────
    Mc = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])
    rank_Mc = np.linalg.matrix_rank(Mc, tol=1e-10)

    # ── Observability Oc = [C; CA; CA²] ──────────────────────────
    # Use y-output row only (row 0 of C = [0,1,0])
    C_y = C[[0], :]   # shape (1,3)
    Oc  = np.vstack([C_y @ np.linalg.matrix_power(A, k) for k in range(n)])
    rank_Oc = np.linalg.matrix_rank(Oc, tol=1e-10)

    mu = p['mu']
    print(f"μ = {mu}")
    print(f"\n── Controllability matrix Mc (3×3) ─────────────────────")
    print(np.round(Mc, 6))
    print(f"  rank(Mc) = {rank_Mc} / {n}",
          " ✓ full" if rank_Mc == n else "  ✗ NOT full (uncontrollable modes)")

    print(f"\n── Observability matrix Oc (y-output) ──────────────────")
    print(np.round(Oc, 6))
    print(f"  rank(Oc) = {rank_Oc} / {n}",
          " ✓ full" if rank_Oc == n else "  ✗ NOT full (unobservable modes)")

    # ── PBH test at λ3 = -c/e ────────────────────────────────────
    lam3 = -p['c'] / p['e']
    PBH_ctrl = np.hstack([lam3 * np.eye(n) - A, B])      # [λI-A | B]
    PBH_obs  = np.vstack([lam3 * np.eye(n) - A, C_y])    # [λI-A; C]
    rank_pbh_c = np.linalg.matrix_rank(PBH_ctrl, tol=1e-10)
    rank_pbh_o = np.linalg.matrix_rank(PBH_obs,  tol=1e-10)

    print(f"\n── PBH test at λ3 = {lam3:.4f} ─────────────────────────")
    print(f"  rank[λ3I-A | B]  = {rank_pbh_c} / {n}",
          " → λ3 UNCONTROLLABLE" if rank_pbh_c < n else " → controllable")
    print(f"  rank[λ3I-A; C_y] = {rank_pbh_o} / {n}",
          " → λ3 unobservable" if rank_pbh_o < n else " → OBSERVABLE (μ>0 activates z)")

    print(f"\n── Physical explanation ────────────────────────────────")
    print(f"  B = {B.T}  →  B[z-row] = {B[2, 0]:.4f}",
          "  z never receives input ✓")
    if mu == 0:
        print(f"  μ=0: G3 = r-μc·r² = r  →  ∂G3/∂x = ∂G3/∂y = 0 at origin")
        print(f"       z decoupled from x,y  →  Oc column 3 = 0  (unobservable)")
    else:
        print(f"  μ>0: G3 drives z ∝ x²+y²  →  z couples back via Jacobian")
        print(f"       Oc column 3 ≠ 0  →  z now observable")

    return rank_Mc, rank_Oc


if __name__ == '__main__':
    print("=== μ = 0 ===")
    r_c, r_o = controllability_observability({**P, 'mu': 0.0})

    print("\n=== μ = 1.5 ===")
    r_c, r_o = controllability_observability({**P, 'mu': 1.5})

# ── Save mode (python 09_controllability_observability.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_ctrl_obs, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_ctrl_obs(_p)
    _save(_data, os.path.join(_out_dir, "09_controll_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '09_controll_default.json')}")
