"""
model.py  –  Model3NL: Van der Pol / Stuart-Landau DAE

Semi-explicit DAE with mass matrix M = diag(f, d, e):

  f·ẋ = -a·x + μ·a·(1-r²)·x + b·y + u     [F1]
  d·ẏ = -b·x - a·y + μ·a·(1-r²)·y          [F2]
  e·ż = -c·z + μ·c·(x²+y²)                  [F3]

Algebraic constraints (substituted in before integration):
  p = b·y,   q = -b·x,   r_alg = μ·c·(x²+y²)

States  s = [x, y, z],   algebraic α = [p, q, r_alg]
Output  y_out = [y, p, x]  =  C·s  after substitution

μ = 0  →  exact original linear model
μ = 1  →  Hopf bifurcation  (ω_H = b/√(d·f))
μ > 1  →  stable limit cycle, r_LC = √((μ-1)/μ)  [for f=d]
            z_LC = μ - 1
"""

import numpy as np

# ── Default parameters ───────────────────────────────────────────
P = dict(a=1.0, b=0.5, c=2.0, d=1.0, e=0.5, f=2.0, mu=0.0)


def ode(s, u, p):
    """Right-hand side of the ODE (algebraics already substituted).
    Returns ds/dt as a numpy array [3]."""
    a, b, c, d, e, f, mu = p['a'], p['b'], p['c'], p['d'], p['e'], p['f'], p['mu']
    x, y, z = s
    r2 = x*x + y*y
    xdot = (-a*x + mu*a*(1 - r2)*x + b*y + u) / f
    ydot = (-b*x - a*y + mu*a*(1 - r2)*y) / d
    zdot = (-c*z + mu*c*r2) / e
    return np.array([xdot, ydot, zdot])


def rk4_step(s, u, dt, p):
    """Single 4th-order Runge-Kutta step."""
    k1 = ode(s,            u, p)
    k2 = ode(s + 0.5*dt*k1, u, p)
    k3 = ode(s + 0.5*dt*k2, u, p)
    k4 = ode(s + dt*k3,      u, p)
    return s + dt/6*(k1 + 2*k2 + 2*k3 + k4)


def simulate(s0, u_fn, p, dt=0.05, steps=500):
    """Integrate the ODE from s0.  u_fn(t) → scalar input."""
    traj = [s0.copy()]
    s = s0.copy()
    for k in range(steps):
        t = k * dt
        s = rk4_step(s, u_fn(t), dt, p)
        traj.append(s.copy())
    t_arr = np.linspace(0, steps*dt, steps+1)
    traj  = np.array(traj)            # shape (steps+1, 3)
    return t_arr, traj


def linearise(p):
    """
    Linearise the DAE at the origin using the general formula:
        A = M^{-1} (Fs - Fa·Ga^{-1}·Gs)
        B = M^{-1} Fu
        C = Hs - Ha·Ga^{-1}·Gs

    Since Fa = Ga = I for this model, this simplifies to:
        A = M^{-1}(Fs - Gs),  B = M^{-1}·Fu

    Returns A (3×3), B (3×1), C (3×3).
    """
    a, b, c, d, e, f, mu = p['a'], p['b'], p['c'], p['d'], p['e'], p['f'], p['mu']
    ae = a * (mu - 1)       # effective diagonal: a(μ-1)

    M  = np.diag([f, d, e])

    # dF/ds  (partial of differential RHS w.r.t. states — NO algebraic substitution)
    Fs = np.array([[ae, 0,  0 ],
                   [0,  ae, 0 ],
                   [0,  0,  -c]])

    # dG/ds  (partial of algebraic constraints w.r.t. states at origin)
    # G1 = p - b·y = 0  →  ∂G1/∂y = -b
    # G2 = q + b·x = 0  →  ∂G2/∂x = +b
    # G3 = r - μc·r²= 0 →  = 0 at origin
    Gs = np.array([[0,  -b, 0],
                   [b,   0, 0],
                   [0,   0, 0]])

    # dF/du  (only x-equation has direct input)
    Fu = np.array([[1.0], [0.0], [0.0]])

    A = np.linalg.solve(M, Fs - Gs)   # M^{-1}(Fs - Gs)
    B = np.linalg.solve(M, Fu)         # M^{-1} Fu

    # Output C:  outputs = [y=s2, p=α1=b·y, x=s1]
    # C = Hs - Ha·Gs   (since Ga=I)
    # Hs rows for outputs [y, p, x]: [[0,1,0],[0,0,0],[1,0,0]]
    # Ha rows: [[0,0,0],[1,0,0],[0,0,0]]  (p = α1 appears in output 2)
    Hs = np.array([[0, 1, 0],
                   [0, 0, 0],
                   [1, 0, 0]], dtype=float)
    Ha = np.array([[0, 0, 0],
                   [1, 0, 0],
                   [0, 0, 0]], dtype=float)
    C = Hs - Ha @ Gs

    return A, B, C


if __name__ == '__main__':
    A, B, C = linearise(P)
    print("A =\n", np.round(A, 6))
    print("B =\n", np.round(B, 6))
    print("C =\n", np.round(C, 6))
    eigs = np.linalg.eigvals(A)
    print("\nEigenvalues:", eigs)
    print("All stable:", all(e.real < 0 for e in eigs))
