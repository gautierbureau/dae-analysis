"""
16_lqg.py  –  Control tab: LQG + Separation Principle

LQG = LQR feedback on Kalman state estimate:
    u = -K · x̂

Combined 4-state system (x, error e = x - x̂):
    [ẋ]   [A-BK   BK ] [x]
    [ė] = [  0   A-LC] [e]

Spectrum = eig(A-BK) ∪ eig(A-LC)  (separation, linear only).

For μ>1: separation breaks down due to nonlinear coupling.
"""

import os
import numpy as np
from scipy.linalg import solve_continuous_are, block_diag
from model import P, linearise

def lqg(p, Q_scale=1.0, R_scale=1.0, Qn_scale=1.0, Rn_scale=1.0):
    A, B, C = linearise(p)
    A2  = A[:2, :2]
    B2  = B[:2, :]
    C_y = C[0, :2].reshape(1, -1)

    Q  = Q_scale  * np.eye(2)
    R  = R_scale  * np.array([[1.0]])
    Qn = Qn_scale * np.eye(2)
    Rn = Rn_scale * np.array([[1.0]])

    # ── LQR ──────────────────────────────────────────────────────
    P_mat = solve_continuous_are(A2, B2, Q, R)
    K     = np.linalg.solve(R, B2.T @ P_mat).flatten()

    # ── Kalman Filter ─────────────────────────────────────────────
    S     = solve_continuous_are(A2.T, C_y.T, Qn, Rn)
    L     = (S @ C_y.T) / Rn[0, 0]

    # ── Closed-loop poles ─────────────────────────────────────────
    Acl = A2 - B2 @ K.reshape(1, -1)
    Ao  = A2 - L @ C_y
    ctrl_poles = np.linalg.eigvals(Acl)
    obs_poles  = np.linalg.eigvals(Ao)

    # Combined 4×4 system
    A_lqg = np.block([[Acl,                    B2 @ K.reshape(1,-1)],
                      [np.zeros((2,2)),          Ao]])
    all_poles = np.linalg.eigvals(A_lqg)

    mu = p['mu']
    print(f"μ = {mu}   Q={Q_scale}  R={R_scale}  Qn={Qn_scale}  Rn={Rn_scale}")
    print(f"\n── LQR gain  K = {K}")
    print(f"── KF  gain  L = {L.flatten()}")
    print(f"\n── Controller poles  (A-BK) ────────────────────────────")
    for lam in ctrl_poles:
        print(f"  {lam:.6f}")
    print(f"\n── Observer poles    (A-LC) ────────────────────────────")
    for lam in obs_poles:
        print(f"  {lam:.6f}")
    print(f"\n── Combined LQG poles (4×4 system) ────────────────────")
    for lam in sorted(all_poles, key=lambda x: x.real):
        src = "ctrl" if any(np.isclose(lam, ctrl_poles, atol=1e-6)) else "obs"
        print(f"  {lam:.6f}   [{src}]")
    print(f"\n── Separation principle ────────────────────────────────")
    ctrl_set = set(np.round(ctrl_poles.real, 6))
    obs_set  = set(np.round(obs_poles.real,  6))
    all_set  = set(np.round(all_poles.real,  6))
    print(f"  A_lqg is block-triangular  →  spectrum = union ✓")
    print(f"  Holds: {np.allclose(np.sort(all_poles.real),
                                   np.sort(np.concatenate([ctrl_poles, obs_poles]).real),
                                   atol=1e-8)}")

    # ── Speed ratio ────────────────────────────────────────────────
    wn_ctrl = abs(ctrl_poles[0])
    wn_obs  = abs(obs_poles[0])
    ratio   = wn_obs / (wn_ctrl + 1e-12)
    print(f"\n── Speed ratio ──────────────────────────────────────────")
    print(f"  ωn(ctrl) = {wn_ctrl:.4f} r/s")
    print(f"  ωn(obs)  = {wn_obs:.4f} r/s")
    print(f"  ratio    = {ratio:.2f}×",
          " ✓ (≥3 recommended)" if ratio >= 3 else "  ↑ observer too slow")

    if mu > 1:
        print(f"\n── Nonlinear caution (μ={mu}) ────────────────────────────")
        r_LC = np.sqrt((mu-1)/mu)
        print(f"  LQG stabilises origin locally.")
        print(f"  Limit cycle at r_LC={r_LC:.4f} is a competing attractor.")
        print(f"  Separation does NOT hold due to nonlinear coupling.")

    return K, L, ctrl_poles, obs_poles


if __name__ == '__main__':
    print("=== μ=0, balanced LQG ===")
    lqg({**P, 'mu': 0.0})

    print("\n=== μ=0, aggressive controller, fast observer ===")
    lqg({**P, 'mu': 0.0}, Q_scale=10.0, R_scale=1.0, Qn_scale=1.0, Rn_scale=0.1)

    print("\n=== μ=2.0 (nonlinear, local validity) ===")
    lqg({**P, 'mu': 2.0})

# ── Save mode (python 16_lqg.py --save) ───────────────────────────
if "--save" in __import__("sys").argv:
    import sys as _sys; _sys.path.insert(0, os.path.dirname(__file__) or ".")
    from analyses import compute_lqg, save_result as _save
    _p = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)
    _out_dir = os.path.join(os.path.dirname(__file__) or ".", "outputs")
    _data = compute_lqg(_p)
    _save(_data, os.path.join(_out_dir, "16_lqg_default.json"))
    print(f"Saved -> {os.path.join(_out_dir, '16_lqg_default.json')}")
