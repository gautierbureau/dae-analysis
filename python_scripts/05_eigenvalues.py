"""
05_eigenvalues.py  –  Eigenvalue Analysis tab

From the 2x2 characteristic polynomial  lambda^2 + a1*lambda + a0 = 0:

    a1 = -a(mu-1)(d+f)/(df)      (negative for mu>1 -> unstable)
    a0 = (a^2(mu-1)^2 + b^2)/(df) (always positive)

    sigma  = Re(lam1) = -a1/2     (decay rate)
    wd     = Im(lam1)              (damped frequency)
    wn     = sqrt(a0)              (natural frequency)
    zeta   = a1/(2*wn)             (damping ratio)

Third eigenvalue: lam3 = -c/e  (z-state, always decoupled).
Eigenvectors computed numerically via numpy.linalg.eig.
"""

import os
import numpy as np
from model import P, linearise


def eigen_analysis(p):
    a, b, c, d, e, f, mu = p['a'], p['b'], p['c'], p['d'], p['e'], p['f'], p['mu']
    ae = a * (mu - 1)

    # Characteristic polynomial of 2x2 block
    a1   = -ae * (d + f) / (d * f)
    a0   = (ae**2 + b**2) / (d * f)
    disc = a1**2 - 4*a0

    if disc < 0:
        sigma = -a1 / 2
        wd    = np.sqrt(-disc) / 2
        lam1  = complex(sigma,  wd)
        lam2  = complex(sigma, -wd)
        kind  = "complex conjugate pair"
    else:
        sigma = -a1 / 2
        wd    = 0.0
        s     = np.sqrt(max(0, disc))
        lam1  = (-a1 + s) / 2
        lam2  = (-a1 - s) / 2
        kind  = "real distinct"

    lam3 = -c / e
    wn   = np.sqrt(abs(a0))
    zeta = a1 / (2 * wn) if wn > 1e-12 else 0.0
    wH   = b / np.sqrt(d * f)

    # Eigenvectors via numpy (no closed-form shortcuts)
    A, _, _ = linearise(p)
    A2 = A[:2, :2]
    evals, evecs = np.linalg.eig(A2)
    idx = np.argsort(evals.imag)[::-1]   # positive imaginary first
    evecs = evecs[:, idx]
    v1    = evecs[:, 0]

    # Left eigenvectors: w_i^H = row i of V^{-1}
    w1H = np.linalg.inv(evecs)[0, :]

    print(f"mu = {mu}")
    print(f"  a1={a1:.6f}  a0={a0:.6f}  disc={disc:.6f}  [{kind}]")
    print(f"  lam1 = {lam1:.6f}   lam2 = {lam2:.6f}   lam3 = {lam3:.6f}")
    print(f"  sigma={sigma:.6f}  wd={wd:.6f}  wn={wn:.6f}  zeta={zeta:.6f}")
    print(f"  wH (Hopf) = b/sqrt(df) = {wH:.6f} r/s")
    if disc < 0:
        print(f"  v1 (numpy) = {v1}")
    stable = sigma < 0
    print(f"  Origin: {'STABLE' if stable else 'UNSTABLE'}")
    if mu > 1:
        r_LC = np.sqrt((mu-1)/mu)
        print(f"  r_LC = sqrt((mu-1)/mu) = {r_LC:.6f}   z_LC = mu-1 = {mu-1:.6f}")
        print(f"  Radial eigenvalue at LC = -2a(mu-1)/f = {-2*a*(mu-1)/f:.6f}  (< 0 -> stable)")


if __name__ == '__main__':
    for mu in [0.0, 1.0, 2.0]:
        print(f"\n{'='*52}")
        eigen_analysis({**P, 'mu': mu})

# ── Save mode (python 05_eigenvalues.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_eigenvalues, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_eigenvalues(_p)
    _save(_data, os.path.join(_out_dir, "05_eigenval_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '05_eigenval_default.json')}")
