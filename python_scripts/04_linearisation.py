"""
04_linearisation.py  –  Theory: DAE → State-Space via Jacobians

General formula for semi-explicit DAE  M·ṡ = F(s,α,u), 0 = G(s,α,u):

    A = M^{-1} (Fs - Fa·Ga^{-1}·Gs)
    B = M^{-1} (Fu - Fa·Ga^{-1}·Gu)
    C = Hs - Ha·Ga^{-1}·Gs

For Model3NL: Fa = Ga = I  →  A = M^{-1}(Fs - Gs), B = M^{-1}·Fu.
This script walks through each Jacobian step-by-step.
"""

import os
import numpy as np
from model import P

def compute_all_jacobians(p):
    a, b, c, d, e, f, mu = p['a'], p['b'], p['c'], p['d'], p['e'], p['f'], p['mu']
    ae = a * (mu - 1)   # effective diagonal at origin

    # ── Mass matrix ───────────────────────────────────────────────
    M = np.diag([f, d, e])
    print("M (mass matrix) =\n", M)

    # ── Fs = ∂F/∂s  at origin ────────────────────────────────────
    # F1 = ae·x + p + u   →  ∂F1/∂x = ae,  ∂F1/∂y = 0
    # F2 = ae·y + q       →  ∂F2/∂x = 0,   ∂F2/∂y = ae
    # F3 = -c·z + r       →  ∂F3/∂z = -c
    Fs = np.array([[ae, 0,  0 ],
                   [0,  ae, 0 ],
                   [0,  0,  -c]])
    print("\nFs = ∂F/∂s (direct, no substitution) =\n", Fs)
    print("  → diagonal: coupling only via algebraic vars")

    # ── Fa = ∂F/∂α  (α = [p, q, r_alg]) ─────────────────────────
    # F1 contains +p  →  ∂F1/∂p = 1
    # F2 contains +q  →  ∂F2/∂q = 1
    # F3 contains +r  →  ∂F3/∂r = 1
    Fa = np.eye(3)
    print("\nFa = ∂F/∂α =\n", Fa)
    print("  → identity: each αᵢ enters linearly in exactly one equation")

    # ── Gs = ∂G/∂s  at origin ────────────────────────────────────
    # G1 = p - b·y = 0   →  ∂G1/∂y = -b
    # G2 = q + b·x = 0   →  ∂G2/∂x = +b
    # G3 = r - μc·r² = 0 →  = 0 at origin (r²=0)
    Gs = np.array([[0,  -b, 0],
                   [b,   0, 0],
                   [0,   0, 0]])
    print("\nGs = ∂G/∂s =\n", Gs)
    print("  → off-diagonal coupling lives here")

    # ── Ga = ∂G/∂α ───────────────────────────────────────────────
    # G1 contains +p  →  ∂G1/∂p = 1
    # G2 contains +q  →  ∂G2/∂q = 1
    # G3 contains +r  →  ∂G3/∂r = 1
    Ga = np.eye(3)
    print("\nGa = ∂G/∂α =\n", Ga)
    print("  → identity: index-1 DAE ✓ (Ga invertible)")

    # ── Fu = ∂F/∂u,   Gu = ∂G/∂u ────────────────────────────────
    Fu = np.array([[1.0], [0.0], [0.0]])   # u enters F1 only
    Gu = np.zeros((3, 1))
    print("\nFu =\n", Fu, "\nGu =\n", Gu)

    # ── A = M^{-1}(Fs - Fa·Ga^{-1}·Gs) ──────────────────────────
    # Since Fa=Ga=I  →  A = M^{-1}(Fs - Gs)
    correction = Fa @ np.linalg.inv(Ga) @ Gs
    print("\nFa·Ga^{-1}·Gs  (indirect coupling via α) =\n", correction)

    FsMinusGs = Fs - correction
    print("\nFs - correction =\n", FsMinusGs)

    A = np.linalg.solve(M, FsMinusGs)
    B = np.linalg.solve(M, Fu - Fa @ np.linalg.inv(Ga) @ Gu)
    print("\nA = M^{-1}·(Fs - Gs) =\n", np.round(A, 6))
    print("\nB = M^{-1}·Fu        =\n", np.round(B, 6))

    # ── C = Hs - Ha·Ga^{-1}·Gs ───────────────────────────────────
    # outputs: y=s2, p=α1, x=s1
    Hs = np.array([[0, 1, 0],   # y = s[1]
                   [0, 0, 0],   # p comes from α
                   [1, 0, 0]], float) # x = s[0]
    Ha = np.array([[0, 0, 0],   # y has no α dependency
                   [1, 0, 0],   # p = α[0]
                   [0, 0, 0]], float) # x has no α dependency
    C = Hs - Ha @ np.linalg.inv(Ga) @ Gs
    print("\nC = Hs - Ha·Gs       =\n", np.round(C, 6))
    print("\n  Row 0 (y):  direct state read")
    print("  Row 1 (p=b·y): via algebraic p = b·y → adds b in column 1")
    print("  Row 2 (x):  direct state read")

    return A, B, C


if __name__ == '__main__':
    p = {**P, 'mu': 1.5}
    print(f"=== Linearisation at origin  μ={p['mu']} ===\n")
    A, B, C = compute_all_jacobians(p)
    print("\n=== Verification ===")
    eigs = np.linalg.eigvals(A)
    ae = p['a'] * (p['mu'] - 1)
    print(f"Expected diagonal: ae/f={ae/p['f']:.4f}, ae/d={ae/p['d']:.4f}, -c/e={-p['c']/p['e']:.4f}")
    print(f"Eigenvalues of A: {eigs}")
    stable = all(e.real < 0 for e in eigs)
    print(f"Origin stable: {stable}  (expected: mu<1 → stable, mu>1 → unstable)")

# ── Save mode (python 04_linearisation.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_linearisation, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_linearisation(_p)
    _save(_data, os.path.join(_out_dir, "04_linearis_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '04_linearis_default.json')}")
