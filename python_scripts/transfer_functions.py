"""
06_transfer_functions_residues.py  –  Transfer Functions & Residues tabs

H_y(s) = n0 / (s² + a1·s + a0)           [relative degree 2, no zeros]
H_x(s) = (nx1·s + nx0) / (s² + a1·s + a0) [relative degree 1, one zero at -a(μ-1)/d]

Residue formula for distinct eigenvalues:
    Ri = C·vi · (wi^H · B)
where vi = right eigenvector, wi = left eigenvector, normalised wi^H·vi = 1.

For complex poles:
    R1 = C_y·v1 · (w1^H · B2)  →  purely imaginary  (proven below)
"""

import numpy as np
from model import P, linearise

def transfer_functions(p):
    a, b, c, d, e, f, mu = p['a'], p['b'], p['c'], p['d'], p['e'], p['f'], p['mu']
    ae = a * (mu - 1)

    # ── Polynomial coefficients ───────────────────────────────────
    n0  = -b / (d * f)              # H_y numerator constant
    a1  = -ae * (d + f) / (d * f)
    a0  = (ae**2 + b**2) / (d * f)
    nx1 = 1.0 / f                   # H_x: s-coefficient
    nx0 = ae / (d * f)              # H_x: constant

    dc_y = n0 / a0                  # H_y DC gain
    dc_x = nx0 / a0 if abs(a0) > 1e-12 else 0.0  # H_x DC gain
    zero_x = -nx0 / nx1 if abs(nx1) > 1e-12 else None

    print(f"μ = {mu}")
    print(f"\n── Transfer Functions ─────────────────────────────────")
    print(f"  H_y(s) = {n0:.6f} / (s² + {a1:.6f}·s + {a0:.6f})")
    print(f"  H_x(s) = ({nx1:.6f}·s + {nx0:.6f}) / (s² + {a1:.6f}·s + {a0:.6f})")
    print(f"\n  H_y(0) = n0/a0         = {dc_y:.6f}")
    print(f"  H_x(0) = nx0/a0        = {dc_x:.6f}")
    if zero_x is not None:
        print(f"  H_x zero = -a(μ-1)/d  = {zero_x:.6f}",
              "  (RHP: non-minimum phase)" if zero_x > 0 else "  (LHP)")

    # ── H2 norm via Parseval: ||H_y||² = n0²/(2·a1·a0) ──────────
    if a1 > 0 and a0 > 0:
        H2sq = n0**2 / (2 * a1 * a0)
        print(f"\n── H2 norm (Parseval) ─────────────────────────────────")
        print(f"  ||H_y||² = n0²/(2·a1·a0) = {H2sq:.8f}")
        print(f"  ||H_y||  = sqrt(…)        = {np.sqrt(H2sq):.8f}")
    else:
        print("\n  H2 norm undefined (system unstable or a1≤0)")

    # ── Residues  (2×2 sub-block) ─────────────────────────────────
    disc = a1**2 - 4*a0
    if disc < 0:
        sigma = -a1 / 2
        wd    = np.sqrt(-disc) / 2
        lam1  = complex(sigma, wd)

        # Right eigenvector v1 = [1, j·ωd·f/b]  (normalised v1_x=1)
        v1 = np.array([1.0, 1j * wd * f / b])
        # Left eigenvector w1 = [1, j·ωd·d/b]   (normalised w1^H·v1=1)
        w1 = np.array([1.0, 1j * wd * d / b])
        norm = w1.conj() @ v1
        w1   = w1 / norm            # enforce w1^H·v1 = 1

        # C_y = [0, 1] picks y-state (row 0 of C is y-output)
        C_y = np.array([0.0, 1.0])
        B2  = np.array([1.0/f, 0.0])

        R1_y = (C_y @ v1) * (w1.conj() @ B2)
        R1_x = np.array([1.0, 0.0]) @ v1 * (w1.conj() @ B2)  # C_x = [1,0]

        # Direct formula: R1_y = n0 / (λ1 - λ2) = n0 / (2j·ωd)
        R1_direct = n0 / (2j * wd)

        print(f"\n── Residues (complex poles λ1={lam1:.4f}) ─────────────")
        print(f"  R1_y  (modal formula) = {R1_y:.8f}")
        print(f"  R1_y  (direct n0/2jωd)= {R1_direct:.8f}")
        print(f"  Match: {abs(R1_y - R1_direct) < 1e-10}")
        print(f"  R1_y is purely imaginary: {abs(R1_y.real) < 1e-10}")
        print(f"\n  Why purely imaginary?")
        print(f"    C_y·v1 = [0,1]·[1, j·ωd·f/b] = j·ωd·f/b  (imaginary)")
        print(f"    w1^H·B = [...]·[1/f, 0]       = 1/f        (real)")
        print(f"    R1 = (imaginary) × (real)     = imaginary  ✓")
        print(f"\n  R3 = 0 because B[z-row]=0 → w3^H·B = 0  (z uncontrollable)")

        # Impulse response from residues:
        # h(t) = 2·|R1|·e^{σt}·sin(ωd·t)
        R1_imag = R1_y.imag
        print(f"\n── Impulse response ───────────────────────────────────")
        print(f"  h(t) = 2·Im(R1)·e^(σt)·sin(ωd·t)")
        print(f"       = 2·{R1_imag:.6f}·e^({sigma:.4f}t)·sin({wd:.4f}t)")
        print(f"       = {2*R1_imag:.6f}·e^({sigma:.4f}t)·sin({wd:.4f}t)")
    else:
        print("\nReal poles — residues are real, no purely imaginary simplification")

    return n0, a1, a0, nx0, nx1


if __name__ == '__main__':
    print("=== μ = 0 (linear) ===")
    transfer_functions({**P, 'mu': 0.0})
    print("\n\n=== μ = 2.0 ===")
    transfer_functions({**P, 'mu': 2.0})
