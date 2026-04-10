"""
10_gramians_h2_norm.py  --  Gramians and H2 norm

Controllability Gramian Wc:  A*Wc + Wc*A^T + B*B^T = 0  (Lyapunov)
Observability  Gramian Wo:   A^T*Wo + Wo*A + C^T*C = 0  (Lyapunov)

Only meaningful for stable A (mu < 1).

H2 norm three equivalent formulas:
  ||H||^2 = trace(B^T * Wo * B)      [via Wo]
           = trace(C * Wc * C^T)       [via Wc]
           = n0^2 / (2*a1*a0)           [analytic Parseval]

Min energy to steer from 0 to x_f:  E_min = x_f^T * Wc^{-1} * x_f
"""

import os
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap
from model import P, linearise


def gramians(p):
    A, B, C = linearise(p)
    n = A.shape[0]

    eigs = np.linalg.eigvals(A)
    if any(e.real >= 0 for e in eigs):
        print(f"mu = {p['mu']}: origin unstable -- Gramians undefined")
        return None, None

    C_y = C[[0], :]    # y-output only, shape (1,3)

    # scipy lyap(a, q) solves  a*X + X*a^H = q
    # For Wc: A*Wc + Wc*A^T = -B*B^T  =>  lyap(A, -B@B.T)
    # For Wo: A^T*Wo + Wo*A = -C^T*C  =>  lyap(A.T, -C_y.T@C_y)
    Wc = lyap(A,   -B @ B.T)
    Wo = lyap(A.T, -C_y.T @ C_y)

    # Verify residuals
    res_Wc = np.abs(A @ Wc + Wc @ A.T + B @ B.T).max()
    res_Wo = np.abs(A.T @ Wo + Wo @ A + C_y.T @ C_y).max()

    mu = p["mu"]
    print(f"mu = {mu}")
    print(f"  Lyapunov residuals: Wc={res_Wc:.2e}  Wo={res_Wo:.2e}")
    print(f"  Wc =\n{np.round(Wc, 8)}")
    print(f"  Wo =\n{np.round(Wo, 8)}")

    # H2 norm three ways
    H2_Wo     = np.sqrt(max(0, (B.T @ Wo @ B)[0, 0]))
    H2_Wc     = np.sqrt(max(0, (C_y @ Wc @ C_y.T)[0, 0]))
    a, b, c, d, e, f, mu2 = (p[k] for k in ["a","b","c","d","e","f","mu"])
    ae = a*(mu2-1); a1 = -ae*(d+f)/(d*f); a0 = (ae**2+b**2)/(d*f); n0 = -b/(d*f)
    H2_parseval = np.sqrt(max(0, n0**2/(2*a1*a0))) if a1 > 0 else float("nan")
    print(f"  ||H_y||2 via Wo       = {H2_Wo:.8f}")
    print(f"  ||H_y||2 via Wc       = {H2_Wc:.8f}")
    print(f"  ||H_y||2 via Parseval = {H2_parseval:.8f}")
    print(f"  All agree: {np.allclose([H2_Wo, H2_Wc], [H2_parseval]*2, rtol=1e-4)}")

    # Min energy
    Wc_inv = np.linalg.pinv(Wc)
    for name, xf in [("[1,0,0]", [1,0,0]), ("[0,1,0]", [0,1,0])]:
        xf_arr = np.array(xf, float)
        E = xf_arr @ Wc_inv @ xf_arr
        print(f"  Min energy to reach {name}: x_f^T * Wc^{{-1}} * x_f = {E:.6f}")

    # Hankel singular values
    hsv = np.sqrt(np.abs(np.linalg.eigvals(Wc @ Wo)))
    print(f"  Hankel singular values: {np.sort(hsv)[::-1]}")
    return Wc, Wo


if __name__ == "__main__":
    for mu in [0.0, 0.7]:
        print(f"\n{'='*52}")
        gramians({**P, "mu": mu})
    print(f"\n{'='*52}")
    gramians({**P, "mu": 2.0})

# ── Save mode (python 10_gramians_h2_norm.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_gramians, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_gramians(_p)
    _save(_data, os.path.join(_out_dir, "10_gramians_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '10_gramians_default.json')}")
