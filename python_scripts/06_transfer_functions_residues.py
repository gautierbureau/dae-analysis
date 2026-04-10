"""
06_transfer_functions_residues.py  --  Transfer Functions & Residues

H_y(s) = n0 / (s^2 + a1*s + a0)                [relative degree 2, no zeros]
H_x(s) = (nx1*s + nx0) / (s^2 + a1*s + a0)     [relative degree 1, one zero]

Residue formula for distinct eigenvalues  (H = C(sI-A)^{-1}B):
    R_i = (C * v_i) * (w_i^H * B)
where v_i = right eigenvector (column i of V),
      w_i^H = row i of V^{-1}  (left eigenvector, already normalised so w_i^H*v_i = 1).

Time domain from residues:  h(t) = 2 * Re(R1 * exp(lam1*t))
"""

import os
import numpy as np
from model import P, linearise


def tf_coeffs(p):
    a, b, c, d, e, f, mu = p["a"],p["b"],p["c"],p["d"],p["e"],p["f"],p["mu"]
    ae  = a * (mu - 1)
    n0  = -b / (d * f)
    a1  = -ae * (d + f) / (d * f)
    a0  = (ae**2 + b**2) / (d * f)
    nx1 = 1.0 / f
    # H_x numerator: from (sI-A2)^{-1}: H_x numerator = (s - ae/d)/f = s/f - ae/(df)
    nx0 = -ae / (d * f)
    return n0, a1, a0, nx1, nx0


def tf_analysis(p):
    n0, a1, a0, nx1, nx0 = tf_coeffs(p)
    mu = p["mu"]

    dc_y   = n0 / a0 if abs(a0) > 1e-12 else 0.0
    dc_x   = nx0 / a0 if abs(a0) > 1e-12 else 0.0
    zero_x = -nx0 / nx1 if abs(nx1) > 1e-12 else None

    print(f"mu = {mu}")
    print(f"  H_y(s) = {n0:.6f} / (s^2 + {a1:.6f}*s + {a0:.6f})")
    print(f"  H_x(s) = ({nx1:.6f}*s + {nx0:.6f}) / (s^2 + {a1:.6f}*s + {a0:.6f})")
    print(f"  H_y(0) = n0/a0     = {dc_y:.6f}")
    print(f"  H_x(0) = nx0/a0    = {dc_x:.6f}")
    if zero_x is not None:
        loc = "LHP (minimum phase)" if zero_x < 0 else "RHP (non-minimum phase)"
        print(f"  H_x zero = -nx0/nx1 = {zero_x:.6f}  [{loc}]")

    if a1 > 0 and a0 > 0:
        H2sq = n0**2 / (2 * a1 * a0)
        print(f"  ||H_y||2 = sqrt(n0^2/(2*a1*a0)) = {np.sqrt(H2sq):.8f}")

    # Residues via eigenvectors
    disc = a1**2 - 4*a0
    if disc < 0:
        sigma = -a1 / 2
        wd    = np.sqrt(-disc) / 2
        lam1  = complex(sigma, wd)

        A, B, C = linearise(p)
        A2   = A[:2, :2]
        B2   = B[:2, 0]
        C_y  = C[0, :2]   # y-output: [0, 1]
        C_x  = C[2, :2]   # x-output: [1, 0]

        evals, evecs = np.linalg.eig(A2)
        idx    = np.argsort(evals.imag)[::-1]
        evecs  = evecs[:, idx]
        v1     = evecs[:, 0]
        w1H    = np.linalg.inv(evecs)[0, :]   # w1^H

        R1_y_modal  = (C_y @ v1) * (w1H @ B2)
        R1_y_direct = n0 / (2j * wd)          # n0 / (lam1 - lam2)

        print(f"\n  Residues (complex poles lam1={lam1:.4f}):")
        print(f"    R1_y (modal)   = {R1_y_modal:.8f}")
        print(f"    R1_y (direct)  = {R1_y_direct:.8f}")
        print(f"    Match: {np.isclose(R1_y_modal, R1_y_direct)}")
        print(f"    Purely imaginary: {abs(R1_y_modal.real) < 1e-10}")
        print(f"    |R1_y| = {abs(R1_y_modal):.6f}")

        print(f"\n    Why purely imaginary?")
        print(f"      C_y*v1  = {C_y @ v1:.4f}  (imaginary because v1 is complex)")
        print(f"      w1H*B2  = {w1H @ B2:.4f}  (real because B2 is real)")
        print(f"      => R1 = (complex) * (real) with Im(C_y*v1)!=0, Re(C_y*v1)=0")
        print(f"    R3 = 0 always: B[z-row]=0 -> z uncontrollable")

        # Verify time domain
        t_test = 1.0
        h_residues = 2 * np.real(R1_y_modal * np.exp(lam1 * t_test))
        h_formula  = (n0 / wd) * np.exp(sigma * t_test) * np.sin(wd * t_test)
        print(f"\n    h(t={t_test}) via residues = {h_residues:.8f}")
        print(f"    h(t={t_test}) via formula  = {h_formula:.8f}")
        print(f"    Match: {np.isclose(h_residues, h_formula, rtol=1e-6)}")
    else:
        print("  Real poles -- residues are real")


if __name__ == "__main__":
    for mu in [0.0, 2.0]:
        print(f"\n{'='*54}")
        tf_analysis({**P, "mu": mu})

# ── Save mode (python 06_transfer_functions_residues.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_tf_residues, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_tf_residues(_p)
    _save(_data, os.path.join(_out_dir, "06_transfer_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '06_transfer_default.json')}")
