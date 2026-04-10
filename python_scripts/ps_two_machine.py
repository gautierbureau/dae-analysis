"""
Phase 8 — Two-Machine System: Inter-Area vs Local Modes
========================================================
Two classical synchronous machines connected through a tie-line to
an infinite bus (or directly to each other).  This is the simplest
system that shows both a local mode and an inter-area mode.

Topology
--------
  Machine 1 ──[X1]──┬──[Xtie]──[X2]── Machine 2
                     │
                    Inf Bus (V∠0)

Each machine uses the classical 2nd order model (constant E').

State variables
---------------
  x1 = delta1  : rotor angle of machine 1 [rad]
  x2 = domega1 : speed deviation of machine 1 [rad/s]
  x3 = delta2  : rotor angle of machine 2 [rad]
  x4 = domega2 : speed deviation of machine 2 [rad/s]

Electrical power (lossless network):
  Pe1 = (E1*V/X1)*sin(delta1) + (E1*E2/Xtie)*sin(delta1-delta2)
  Pe2 = (E2*V/X2)*sin(delta2) - (E1*E2/Xtie)*sin(delta1-delta2)

Linearised A matrix (4x4)
--------------------------
  A = [  0,    1,     0,    0  ]
      [-K11/M1,-D1/M1, K12/M1, 0 ]
      [  0,    0,     0,    1  ]
      [ K21/M2, 0,  -K22/M2,-D2/M2]

where:
  K11 = dPe1/ddelta1 = (E1V/X1)*cos(δ10) + (E1E2/Xtie)*cos(δ10-δ20)
  K12 = -dPe1/ddelta2 = (E1E2/Xtie)*cos(δ10-δ20)
  K21 = -dPe2/ddelta1 = -(E1E2/Xtie)*cos(δ10-δ20)  = -K12
  K22 = dPe2/ddelta2  = (E2V/X2)*cos(δ20) + (E1E2/Xtie)*cos(δ10-δ20)

Modal structure
---------------
  Mode 1 (higher freq) — LOCAL or machine-vs-infinite-bus oscillation:
    δ1 and δ2 swing together relative to infinite bus
    (both machines same phase → area swinging against bus)

  Mode 2 (lower freq) — INTER-AREA:
    δ1 and δ2 swing in opposite phase
    (machine 1 swings against machine 2)

  Rule of thumb:
    Inter-area mode frequency ≈ 0.1–0.5 Hz
    Local mode frequency       ≈ 0.5–2.5 Hz

Parameters
----------
  H1, H2     : inertia constants [s]
  D1, D2     : damping [p.u.]
  X1, X2     : reactance machine i to infinite bus [p.u.]
  Xtie       : tie-line reactance between machines [p.u.]
  E1, E2     : internal voltages [p.u.]
  V          : infinite bus voltage [p.u.]
  Pm1, Pm2   : mechanical power [p.u.]
  f0         : nominal frequency [Hz]

Usage
-----
  python ps_two_machine.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals, eig

# ── Default parameters ────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    # Machine 1 (large, e.g. 1000 MW)
    H1=5.0, D1=2.0,
    X1=0.5,           # reactance to infinite bus
    E1=1.05,
    Pm1=0.8,
    # Machine 2 (smaller, e.g. 400 MW)
    H2=3.0, D2=1.5,
    X2=0.7,           # reactance to infinite bus
    E2=1.02,
    Pm2=0.6,
    # Tie-line
    Xtie=1.5,         # tie-line reactance between machines
    # Common
    V=1.0,            # infinite bus voltage
    f0=50.0,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def omega_s(f0):
    return 2.0 * np.pi * f0


def electrical_power_2m(delta1, delta2, p):
    """Electrical power of each machine."""
    E1, E2, V = p['E1'], p['E2'], p['V']
    X1, X2    = p['X1'], p['X2']
    Xtie      = p['Xtie']

    Pe1 = ((E1*V/X1)*np.sin(delta1) +
           (E1*E2/Xtie)*np.sin(delta1 - delta2))
    Pe2 = ((E2*V/X2)*np.sin(delta2) -
           (E1*E2/Xtie)*np.sin(delta1 - delta2))
    return Pe1, Pe2


def equilibrium_2m(p):
    """
    Iterative equilibrium solver.
    Find (δ10, δ20) such that Pe1(δ10,δ20)=Pm1 and Pe2(δ10,δ20)=Pm2.
    """
    E1, E2, V = p['E1'], p['E2'], p['V']
    X1, X2    = p['X1'], p['X2']
    Xtie      = p['Xtie']
    Pm1, Pm2  = p['Pm1'], p['Pm2']

    # Initial guess: ignore coupling
    delta1 = np.arcsin(Pm1 * X1 / (E1 * V))
    delta2 = np.arcsin(Pm2 * X2 / (E2 * V))

    for _ in range(500):
        Pe1, Pe2 = electrical_power_2m(delta1, delta2, p)
        err1 = Pm1 - Pe1
        err2 = Pm2 - Pe2

        # Jacobian of [Pe1, Pe2] w.r.t. [delta1, delta2]
        c12 = E1*E2/Xtie * np.cos(delta1 - delta2)
        J = np.array([
            [(E1*V/X1)*np.cos(delta1) + c12, -c12],
            [-c12, (E2*V/X2)*np.cos(delta2) + c12],
        ])
        try:
            ddelta = np.linalg.solve(J, np.array([err1, err2]))
        except np.linalg.LinAlgError:
            break
        delta1 += ddelta[0]
        delta2 += ddelta[1]
        if np.max(np.abs(ddelta)) < 1e-10:
            break

    return delta1, delta2


def linearise_2m(p):
    """Build 4x4 A matrix for linearised 2-machine system."""
    delta1, delta2 = equilibrium_2m(p)
    ws = omega_s(p['f0'])
    M1 = 2.0 * p['H1'] / ws
    M2 = 2.0 * p['H2'] / ws

    E1, E2, V = p['E1'], p['E2'], p['V']
    X1, X2    = p['X1'], p['X2']
    Xtie      = p['Xtie']
    D1, D2    = p['D1'], p['D2']

    c12 = E1*E2/Xtie * np.cos(delta1 - delta2)

    K11 = (E1*V/X1)*np.cos(delta1) + c12   # dPe1/ddelta1
    K12 = -c12                               # dPe1/ddelta2 (restoring from coupling, <0)
    K21 = c12                                # dPe2/ddelta1 (negative: coupling pulls back)
    K22 = (E2*V/X2)*np.cos(delta2) + c12   # dPe2/ddelta2

    A = np.array([
        [0.0,        1.0,       0.0,        0.0  ],
        [-K11/M1,  -D1/M1,    K12/M1,      0.0  ],
        [0.0,        0.0,       0.0,        1.0  ],
        [K21/M2,    0.0,      -K22/M2,    -D2/M2],
    ])
    # Wait — signs: ddomega1 = (Pm1 - Pe1)/M1
    # ddomega1/ddelta1 = -dPe1/ddelta1 / M1 = -K11/M1  ✓
    # ddomega1/ddelta2 = -dPe1/ddelta2 / M1 = -K12/M1 = c12/M1 > 0
    #   (if delta2 increases → Pe1 via coupling decreases → machine 1 accelerates)
    A[1, 2] = -K12 / M1   # = c12/M1  > 0
    A[3, 0] = -K21 / M2   # = -c12/M2 < 0 (coupled restoring)

    return A, delta1, delta2, M1, M2


def smib_2m_ode(t, x, p, fault=None):
    """Two-machine ODE."""
    delta1, domega1, delta2, domega2 = x
    ws = omega_s(p['f0'])

    if fault is not None and t < fault['clear_time']:
        # Fault on machine 1 → Pe1=0
        Pe1 = 0.0
        _, Pe2 = electrical_power_2m(delta1, delta2, p)
    else:
        Pe1, Pe2 = electrical_power_2m(delta1, delta2, p)

    ddelta1  = domega1
    ddomega1 = (ws/(2*p['H1'])) * (p['Pm1'] - Pe1 - p['D1']*domega1/ws)
    ddelta2  = domega2
    ddomega2 = (ws/(2*p['H2'])) * (p['Pm2'] - Pe2 - p['D2']*domega2/ws)

    return [ddelta1, ddomega1, ddelta2, ddomega2]


def rk4_step(f, t, x, dt, **kw):
    k1 = np.array(f(t, x, **kw))
    k2 = np.array(f(t+dt/2, x+dt/2*k1, **kw))
    k3 = np.array(f(t+dt/2, x+dt/2*k2, **kw))
    k4 = np.array(f(t+dt,   x+dt*k3,   **kw))
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


def simulate_2m(t_span, x0, p, dt=1e-3, fault=None):
    t_arr = np.arange(t_span[0], t_span[1], dt)
    X = np.zeros((len(t_arr), 4))
    X[0] = x0
    for i in range(1, len(t_arr)):
        X[i] = rk4_step(smib_2m_ode, t_arr[i-1], X[i-1], dt, p=p, fault=fault)
    return t_arr, X


def participation_factors(A):
    """
    Compute participation factors.
    Returns eigenvalues and normalised |pf| matrix.
    """
    lam_vals, right_vecs = eig(A)
    _, left_vecs_T = eig(A.T)

    n = len(lam_vals)
    pf = np.zeros((n, n), dtype=complex)

    # Match left eigenvectors to right by minimising residual
    # (simple approach: use same ordering)
    for k in range(n):
        for i in range(n):
            pf[i, k] = left_vecs_T[i, k].conjugate() * right_vecs[i, k]

    # Normalise per mode
    for k in range(n):
        s = np.sum(pf[:, k])
        if abs(s) > 1e-12:
            pf[:, k] /= s

    return lam_vals, abs(pf)


def mode_shapes(A):
    """Right eigenvectors normalised by max component."""
    lam_vals, vecs = eig(A)
    for k in range(vecs.shape[1]):
        vecs[:, k] /= np.max(np.abs(vecs[:, k]))
    return lam_vals, vecs


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_eigenvalues_and_modes(p):
    """Fig 1: Eigenvalues with mode shape arrows."""
    A, delta1, delta2, M1, M2 = linearise_2m(p)
    lam = np.array(sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: pole map
    ax = axes[0]
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)

    colors = ['tomato', 'steelblue']
    labels = ['Mode A (higher ωn)', 'Mode B (lower ωn → inter-area)']
    plotted = []
    for i, l in enumerate(lam):
        if l.imag >= 0:
            idx = len(plotted)
            col = colors[min(idx, 1)]
            lbl = labels[min(idx, 1)]
            ax.scatter(l.real, l.imag, color=col, s=120, zorder=5,
                       label=lbl if idx < 2 else '')
            ax.annotate(f'  {l:.3f}\n  f={abs(l.imag)/(2*np.pi):.2f}Hz',
                        (l.real, l.imag), fontsize=8, color=col)
            plotted.append(l)

    ax.set_xlabel('Real part σ [rad/s]')
    ax.set_ylabel('Imaginary part jω [rad/s]')
    ax.set_title('Two-Machine System — Eigenvalues')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: mode shape diagram (phasors for δ1, δ2)
    ax2 = axes[1]
    _, vecs = mode_shapes(A)
    lam_ref, _ = eig(A)
    lam_ref = np.array(sorted(lam_ref, key=lambda l: abs(l.imag), reverse=True))

    mode_colors = ['tomato', 'steelblue']
    mode_labels = ['Mode A (higher f)', 'Mode B (lower f, inter-area)']

    ax2.axhline(0, color='k', lw=0.5)
    ax2.axvline(0, color='k', lw=0.5)

    k_plotted = 0
    for k, (l, col, lbl) in enumerate(zip(lam_ref, mode_colors, mode_labels)):
        if l.imag > 0.1 and k_plotted < 2:
            # Extract δ components (indices 0 and 2)
            _, vecs_full = eig(A)
            v = vecs_full[:, k]
            v_norm = v / np.max(np.abs(v))
            ax2.annotate('', xy=(v_norm[0].real, v_norm[0].imag),
                         xytext=(0, 0),
                         arrowprops=dict(arrowstyle='->', color=col, lw=2))
            ax2.annotate('', xy=(v_norm[2].real, v_norm[2].imag),
                         xytext=(0, 0),
                         arrowprops=dict(arrowstyle='->', color=col, lw=2,
                                         ls='dashed'))
            ax2.scatter([v_norm[0].real], [v_norm[0].imag],
                        color=col, s=80, label=f'{lbl}: δ1')
            ax2.scatter([v_norm[2].real], [v_norm[2].imag],
                        color=col, marker='s', s=80, label=f'{lbl}: δ2')
            k_plotted += 1

    ax2.set_xlabel('Real part')
    ax2.set_ylabel('Imaginary part')
    ax2.set_title('Mode Shapes (δ components of eigenvectors)')
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')

    plt.tight_layout()
    return fig


def plot_participation_heatmap(p):
    """Fig 2: Participation factor heatmap."""
    A, _, _, _, _ = linearise_2m(p)
    lam_vals, pf = participation_factors(A)
    lam_vals = sorted(lam_vals, key=lambda l: abs(l.imag), reverse=True)

    state_names = ['δ₁', 'Δω₁', 'δ₂', 'Δω₂']
    n = len(lam_vals)

    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(pf, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='|Participation factor|')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f'λ{i+1}\n{l:.2f}' for i, l in enumerate(lam_vals)],
                       fontsize=7)
    ax.set_yticklabels(state_names, fontsize=10)
    ax.set_xlabel('Modes')
    ax.set_ylabel('States')
    ax.set_title('Participation Factor Matrix — Two-Machine System')

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{pf[i,j]:.2f}', ha='center', va='center', fontsize=9,
                    color='k' if pf[i,j] < 0.6 else 'w')

    plt.tight_layout()
    return fig


def plot_time_domain_2m(p, delta1_0, delta2_0, t_end=10.0):
    """Fig 3: Time-domain showing inter-area oscillation."""
    # Perturbation: kick machine 1
    x0 = np.array([delta1_0 + np.radians(10), 0.0, delta2_0, 0.0])
    t, X = simulate_2m([0, t_end], x0, p)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    configs = [
        (X[:,0], 'δ₁ [°]', 'tomato', 180/np.pi),
        (X[:,2], 'δ₂ [°]', 'steelblue', 180/np.pi),
        (X[:,1], 'Δω₁ [rad/s]', 'tomato', 1.0),
        (X[:,3], 'Δω₂ [rad/s]', 'steelblue', 1.0),
    ]
    for ax, (data, lbl, col, sc) in zip(axes.flatten(), configs):
        ax.plot(t, data*sc, color=col, lw=1.5)
        ax.set_ylabel(lbl)
        ax.grid(True, alpha=0.3)

    # Also plot relative angle δ1 - δ2 (inter-area angle)
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.plot(t, np.degrees(X[:,0] - X[:,2]), 'purple', lw=2,
             label='δ₁ − δ₂ (inter-area angle)')
    ax2.axhline(np.degrees(delta1_0 - delta2_0), color='k', ls='--',
                lw=0.8, label='Equilibrium')
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('δ₁ − δ₂ [°]')
    ax2.set_title('Inter-Area Angle Oscillation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    for ax in axes[1]:
        ax.set_xlabel('Time [s]')

    fig.suptitle('Two-Machine System — Rotor Dynamics', fontsize=12)
    plt.tight_layout()
    return fig, fig2


def plot_xtie_sweep(p):
    """Fig 4: How tie-line strength Xtie changes inter-area mode frequency."""
    Xtie_vals = np.linspace(0.5, 5.0, 60)
    ia_freq = []
    ia_zeta = []

    for Xtie in Xtie_vals:
        p2 = p.copy()
        p2['Xtie'] = Xtie
        try:
            A, _, _, _, _ = linearise_2m(p2)
            lam = sorted(eigvals(A), key=lambda l: abs(l.imag))
            # Lowest oscillatory mode = inter-area
            for l in lam:
                if abs(l.imag) > 0.05:
                    wn = abs(l)
                    zeta = -l.real / wn
                    ia_freq.append(wn / (2*np.pi))
                    ia_zeta.append(zeta)
                    break
            else:
                ia_freq.append(np.nan)
                ia_zeta.append(np.nan)
        except Exception:
            ia_freq.append(np.nan)
            ia_zeta.append(np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(Xtie_vals, ia_freq, 'b-', lw=2)
    axes[0].set_xlabel('Tie-line reactance $X_{tie}$ [p.u.]')
    axes[0].set_ylabel('Inter-area mode frequency [Hz]')
    axes[0].set_title('Tie-Line Strength vs Inter-Area Frequency')
    axes[0].grid(True, alpha=0.3)
    axes[0].invert_xaxis()  # weak tie (high X) on left

    axes[1].plot(Xtie_vals, ia_zeta, 'r-', lw=2)
    axes[1].axhline(0.05, color='k', ls='--', lw=0.8, label='5% target')
    axes[1].set_xlabel('Tie-line reactance $X_{tie}$ [p.u.]')
    axes[1].set_ylabel('Inter-area mode damping ratio ζ')
    axes[1].set_title('Tie-Line Strength vs Inter-Area Damping')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].invert_xaxis()

    plt.tight_layout()
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────

def main(params=None):
    p = DEFAULT_PARAMS.copy()
    if params:
        p.update(params)

    print("=" * 60)
    print("Two-Machine System — Inter-Area & Local Modes")
    print("=" * 60)

    try:
        delta1, delta2 = equilibrium_2m(p)
    except Exception as e:
        print(f"ERROR: {e}")
        return

    print(f"\nEquilibrium:")
    print(f"  δ10 = {np.degrees(delta1):.2f}°")
    print(f"  δ20 = {np.degrees(delta2):.2f}°")
    print(f"  δ10-δ20 = {np.degrees(delta1-delta2):.2f}° (inter-area angle)")

    A, _, _, M1, M2 = linearise_2m(p)
    lam = np.array(sorted(eigvals(A), key=lambda l: abs(l.imag), reverse=True))

    print(f"\nEigenvalues:")
    mode_names = ['Local/Mode A', 'Local/Mode A', 'Inter-area/Mode B', 'Inter-area/Mode B']
    k = 0
    for i, l in enumerate(lam):
        if abs(l.imag) > 1e-4:
            wn = abs(l); zeta = -l.real/wn; fHz = abs(l.imag)/(2*np.pi)
            mode_type = "LOCAL mode" if fHz > 0.5 else "INTER-AREA mode"
            print(f"  λ{i+1} = {l:.4f}   f={fHz:.3f} Hz, ζ={zeta:.3f}  [{mode_type}]")
        else:
            print(f"  λ{i+1} = {l.real:.4f}  (real)")

    print(f"\nParticipation factors:")
    lam_pf, pf = participation_factors(A)
    states = ['δ₁', 'Δω₁', 'δ₂', 'Δω₂']
    for i, s in enumerate(states):
        row = "  ".join(f"{pf[i,k]:.3f}" for k in range(len(lam_pf)))
        print(f"  {s}: [{row}]")

    fig1 = plot_eigenvalues_and_modes(p)
    fig2 = plot_participation_heatmap(p)
    fig3, fig4 = plot_time_domain_2m(p, delta1, delta2)
    fig5 = plot_xtie_sweep(p)

    plt.show()
    return dict(A=A, lam=lam, delta1=delta1, delta2=delta2, M1=M1, M2=M2)


if __name__ == '__main__':
    main()
