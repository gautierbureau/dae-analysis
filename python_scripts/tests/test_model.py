"""
Unit tests for model.py — Van der Pol / Stuart-Landau DAE.

Default parameters (used throughout unless overridden):
  a=1, b=0.5, c=2, d=1, e=0.5, f=2, mu=0
"""

import numpy as np
import numpy.testing as npt
import pytest
from model import P, ode, rk4_step, simulate, linearise


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def p():
    """Default parameters dict."""
    return dict(P)  # copy so tests cannot mutate the module-level default


@pytest.fixture
def p_mu2(p):
    """Parameters with mu=2 (limit-cycle regime)."""
    return {**p, "mu": 2.0}


@pytest.fixture
def p_hopf(p):
    """Parameters at the Hopf bifurcation (mu=1)."""
    return {**p, "mu": 1.0}


# ── ode() ─────────────────────────────────────────────────────────────────────

class TestOde:
    def test_origin_zero_input_mu0_returns_zero(self, p):
        """At the origin with no input and no nonlinearity the derivative is zero."""
        ds = ode(np.zeros(3), 0.0, p)
        npt.assert_allclose(ds, [0.0, 0.0, 0.0], atol=1e-12)

    def test_output_shape(self, p):
        ds = ode(np.array([1.0, 0.5, 0.2]), 0.0, p)
        assert ds.shape == (3,)

    def test_at_unit_x_mu0_no_input(self, p):
        """ode([1,0,0], u=0, mu=0): computed manually from the equations.

        f·ẋ = -a·x + b·y + u  → 2·ẋ = -1  → ẋ = -0.5
        d·ẏ = -b·x - a·y      → 1·ẏ = -0.5 → ẏ = -0.5
        e·ż = -c·z             → 0.5·ż = 0   → ż = 0
        """
        ds = ode(np.array([1.0, 0.0, 0.0]), 0.0, p)
        npt.assert_allclose(ds, [-0.5, -0.5, 0.0], atol=1e-12)

    def test_unit_input_at_origin(self, p):
        """Input u enters only the x-equation: ẋ = u/f = 0.5."""
        ds = ode(np.zeros(3), 1.0, p)
        npt.assert_allclose(ds, [0.5, 0.0, 0.0], atol=1e-12)

    def test_z_equation_decoupled_from_xy(self, p):
        """ż depends only on z (when mu=0): ż = -c·z/e."""
        ds = ode(np.array([0.0, 0.0, 1.0]), 0.0, p)
        expected_zdot = -p["c"] * 1.0 / p["e"]  # = -4.0
        npt.assert_allclose(ds[2], expected_zdot, atol=1e-12)

    def test_nonlinearity_mu2_at_limit_cycle(self, p_mu2):
        """At the limit cycle radius r_LC = sqrt((mu-1)/mu) the x-equation
        nonlinear term vanishes: mu·a·(1-r²)·x = 0  (r²=0.5 for mu=2)."""
        mu = p_mu2["mu"]
        r_LC = np.sqrt((mu - 1) / mu)  # ≈ 0.707
        # On x-axis: s = [r_LC, 0, z_LC]
        z_LC = mu - 1  # = 1.0
        s = np.array([r_LC, 0.0, z_LC])
        ds = ode(s, 0.0, p_mu2)
        # Nonlinear term vanishes → ẋ = b·y/f = 0
        npt.assert_allclose(ds[0], 0.0, atol=1e-10)

    def test_returns_numpy_array(self, p):
        result = ode(np.zeros(3), 0.0, p)
        assert isinstance(result, np.ndarray)


# ── rk4_step() ───────────────────────────────────────────────────────────────

class TestRk4Step:
    def test_zero_state_stays_zero(self, p):
        """Zero state with zero input: equilibrium → stays at zero."""
        s_next = rk4_step(np.zeros(3), 0.0, 0.05, p)
        npt.assert_allclose(s_next, np.zeros(3), atol=1e-12)

    def test_output_shape(self, p):
        s_next = rk4_step(np.array([1.0, 0.5, 0.2]), 0.0, 0.05, p)
        assert s_next.shape == (3,)

    def test_small_step_close_to_euler(self, p):
        """For a very small timestep RK4 ≈ Euler (first-order)."""
        s0 = np.array([1.0, 0.0, 0.0])
        dt = 1e-5
        ds = ode(s0, 0.0, p)
        euler = s0 + dt * ds
        rk4   = rk4_step(s0, 0.0, dt, p)
        npt.assert_allclose(rk4, euler, rtol=1e-4)

    def test_stable_trajectory_converges(self, p):
        """After many steps from a non-zero IC, the state should shrink (stable system)."""
        s = np.array([1.0, 0.0, 0.0])
        for _ in range(200):
            s = rk4_step(s, 0.0, 0.05, p)
        assert np.linalg.norm(s) < 0.1

    def test_step_moves_state(self, p):
        """Single step from non-zero IC should produce a different state."""
        s0 = np.array([1.0, 0.5, 0.2])
        s1 = rk4_step(s0, 0.0, 0.05, p)
        assert not np.allclose(s0, s1)


# ── simulate() ────────────────────────────────────────────────────────────────

class TestSimulate:
    def test_output_shapes(self, p):
        steps = 10
        t, traj = simulate(np.array([1.0, 0.0, 0.0]), lambda t: 0.0, p,
                           dt=0.05, steps=steps)
        assert t.shape == (steps + 1,)
        assert traj.shape == (steps + 1, 3)

    def test_time_array_bounds(self, p):
        steps, dt = 20, 0.1
        t, _ = simulate(np.zeros(3), lambda t: 0.0, p, dt=dt, steps=steps)
        npt.assert_allclose(t[0], 0.0)
        npt.assert_allclose(t[-1], steps * dt)

    def test_initial_state_preserved(self, p):
        """The first row of the trajectory must equal the initial condition."""
        s0 = np.array([1.0, 2.0, 3.0])
        _, traj = simulate(s0, lambda t: 0.0, p, dt=0.05, steps=5)
        npt.assert_allclose(traj[0], s0)

    def test_stable_free_response_decays(self, p):
        """Free response of the stable system should decay to near zero."""
        s0 = np.array([1.0, 0.0, 0.5])
        _, traj = simulate(s0, lambda t: 0.0, p, dt=0.05, steps=500)
        npt.assert_allclose(traj[-1], np.zeros(3), atol=0.05)

    def test_step_response_nonzero(self, p):
        """Step input drives the system to a non-zero steady state."""
        _, traj = simulate(np.zeros(3), lambda t: 1.0, p, dt=0.05, steps=500)
        assert np.linalg.norm(traj[-1]) > 0.01

    def test_zero_state_zero_input_stays_zero(self, p):
        """Equilibrium: zero IC + zero input → all states remain zero."""
        _, traj = simulate(np.zeros(3), lambda t: 0.0, p, dt=0.05, steps=50)
        npt.assert_allclose(traj, np.zeros((51, 3)), atol=1e-12)


# ── linearise() ───────────────────────────────────────────────────────────────

class TestLinearise:
    def test_A_matrix_default_params(self, p):
        """A = M^{-1}(Fs - Gs) with default params.

        M = diag(2, 1, 0.5), Fs-Gs = [[-1, 0.5, 0], [-0.5, -1, 0], [0, 0, -2]]
        A = [[-0.5, 0.25, 0], [-0.5, -1, 0], [0, 0, -4]]
        """
        A, _, _ = linearise(p)
        A_expected = np.array([[-0.5,  0.25, 0.0],
                               [-0.5, -1.0,  0.0],
                               [ 0.0,  0.0, -4.0]])
        npt.assert_allclose(A, A_expected, atol=1e-12)

    def test_B_matrix_default_params(self, p):
        """B = M^{-1} Fu = [[0.5], [0], [0]]."""
        _, B, _ = linearise(p)
        B_expected = np.array([[0.5], [0.0], [0.0]])
        npt.assert_allclose(B, B_expected, atol=1e-12)

    def test_C_matrix_default_params(self, p):
        """C = Hs - Ha@Gs = [[0,1,0],[0,0.5,0],[1,0,0]]."""
        _, _, C = linearise(p)
        C_expected = np.array([[0.0, 1.0, 0.0],
                               [0.0, 0.5, 0.0],
                               [1.0, 0.0, 0.0]])
        npt.assert_allclose(C, C_expected, atol=1e-12)

    def test_all_eigenvalues_stable_mu0(self, p):
        """With mu=0 all eigenvalues of A must have negative real parts."""
        A, _, _ = linearise(p)
        eigs = np.linalg.eigvals(A)
        assert all(e.real < 0 for e in eigs)

    def test_eigenvalue_sigma_and_wd(self, p):
        """Dominant poles: σ = -0.75, ωd = 0.25 (from char. poly coefficients)."""
        A, _, _ = linearise(p)
        eigs = np.linalg.eigvals(A[:2, :2])
        real_parts = sorted(eigs.real)
        npt.assert_allclose(real_parts[0], -0.75, atol=1e-10)
        imag_parts = np.abs(eigs.imag)
        npt.assert_allclose(imag_parts[0], 0.25, atol=1e-10)

    def test_third_eigenvalue_is_c_over_e(self, p):
        """Third (decoupled) pole: λ₃ = -c/e = -4."""
        A, _, _ = linearise(p)
        eigs = np.linalg.eigvals(A)
        assert any(abs(e - (-p["c"] / p["e"])) < 1e-10 for e in eigs.real)

    def test_matrix_shapes(self, p):
        A, B, C = linearise(p)
        assert A.shape == (3, 3)
        assert B.shape == (3, 1)
        assert C.shape == (3, 3)

    def test_hopf_bifurcation_mu1_real_parts_zero(self, p_hopf):
        """At mu=1 the 2×2 block eigenvalues have zero real part (Hopf point)."""
        A, _, _ = linearise(p_hopf)
        eigs2 = np.linalg.eigvals(A[:2, :2])
        npt.assert_allclose([e.real for e in eigs2], [0.0, 0.0], atol=1e-10)

    def test_mu_changes_stability(self, p):
        """Increasing mu beyond 1 makes the 2×2 block unstable."""
        p_unstable = {**p, "mu": 1.5}
        A, _, _ = linearise(p_unstable)
        eigs2 = np.linalg.eigvals(A[:2, :2])
        assert any(e.real > 0 for e in eigs2)
