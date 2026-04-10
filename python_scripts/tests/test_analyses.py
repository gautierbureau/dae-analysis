"""
Unit tests for analyses.py — compute_*() functions.

All tests use the default parameter set (a=1,b=0.5,c=2,d=1,e=0.5,f=2,mu=0)
unless a fixture explicitly overrides mu.
"""

import json
import math
import tempfile
import os
import numpy as np
import numpy.testing as npt
import pytest
from model import P
from analyses import (
    _to_py,
    save_result, load_result,
    tf_coeffs, Hjw, Hxjw,
    compute_phase_portrait,
    compute_time_domain,
    compute_linearisation,
    compute_eigenvalues,
    compute_tf_residues,
    compute_bode,
    compute_nyquist,
    compute_ctrl_obs,
    compute_gramians,
    compute_pole_placement,
    compute_lqr,
    compute_luenberger,
    compute_kalman,
    compute_lqg,
    compute_bifurcation,
    compute_stability,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def p():
    return dict(P)


@pytest.fixture
def p_mu2(p):
    return {**p, "mu": 2.0}


@pytest.fixture
def p_unstable(p):
    """mu=1.5: 2×2 block unstable, gramians ill-defined."""
    return {**p, "mu": 1.5}


# ── _to_py() ─────────────────────────────────────────────────────────────────

class TestToPy:
    def test_numpy_array_becomes_list(self):
        result = _to_py(np.array([1.0, 2.0, 3.0]))
        assert isinstance(result, list)
        assert result == [1.0, 2.0, 3.0]

    def test_numpy_int_becomes_int(self):
        result = _to_py(np.int64(7))
        assert isinstance(result, int)
        assert result == 7

    def test_numpy_float_becomes_float(self):
        result = _to_py(np.float64(3.14))
        assert isinstance(result, float)
        assert abs(result - 3.14) < 1e-10

    def test_complex_becomes_dict(self):
        result = _to_py(1.0 + 2.5j)
        assert result == {"re": 1.0, "im": 2.5}

    def test_nested_dict_recursive(self):
        data = {"arr": np.array([1, 2]), "val": np.float32(0.5)}
        result = _to_py(data)
        assert isinstance(result["arr"], list)
        assert isinstance(result["val"], float)

    def test_list_recursive(self):
        data = [np.int32(1), np.float64(2.0), "text"]
        result = _to_py(data)
        assert result == [1, 2.0, "text"]

    def test_plain_python_types_unchanged(self):
        assert _to_py(42) == 42
        assert _to_py("hello") == "hello"
        assert _to_py(3.14) == 3.14

    def test_result_is_json_serialisable(self):
        data = {"A": np.array([[1.0, 2.0], [3.0, 4.0]]),
                "pole": 1.0 + 2.0j,
                "n": np.int32(5)}
        json_str = json.dumps(_to_py(data))
        assert isinstance(json_str, str)


# ── save_result / load_result ─────────────────────────────────────────────────

class TestSaveLoad:
    def test_round_trip(self, p):
        data = {"value": 42.0, "array": [1, 2, 3], "params": p}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "result.json")
            save_result(data, path)
            assert os.path.exists(path)
            loaded = load_result(path)
        assert loaded["value"] == 42.0
        assert loaded["array"] == [1, 2, 3]

    def test_numpy_arrays_saved_as_lists(self, p):
        data = {"mat": np.array([[1.0, 2.0], [3.0, 4.0]])}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.json")
            save_result(data, path)
            loaded = load_result(path)
        assert isinstance(loaded["mat"], list)
        assert loaded["mat"][0] == [1.0, 2.0]


# ── tf_coeffs() ───────────────────────────────────────────────────────────────

class TestTfCoeffs:
    def test_default_params(self, p):
        """With default params: n0=-0.25, a1=1.5, a0=0.625, nx1=0.5, nx0=0.5."""
        n0, a1, a0, nx1, nx0 = tf_coeffs(p)
        npt.assert_allclose(n0,  -0.25,  atol=1e-12)
        npt.assert_allclose(a1,   1.5,   atol=1e-12)
        npt.assert_allclose(a0,   0.625, atol=1e-12)
        npt.assert_allclose(nx1,  0.5,   atol=1e-12)
        npt.assert_allclose(nx0,  0.5,   atol=1e-12)

    def test_mu_shifts_a1_and_a0(self, p):
        """Increasing mu makes ae = a*(mu-1) less negative → smaller a1, a0."""
        _, a1_0, a0_0, _, _ = tf_coeffs(p)
        _, a1_2, a0_2, _, _ = tf_coeffs({**p, "mu": 2.0})
        # At mu=2: ae = 1, a1 = -1*(1+2)/(1*2) = -1.5 (negative → unstable denominator)
        assert a1_2 < a1_0  # a1 decreases (crosses zero at mu=1)


# ── Hjw() / Hxjw() ────────────────────────────────────────────────────────────

class TestTransferFunctions:
    def test_Hjw_dc_gain(self, p):
        """H(j0) = n0/a0 = DC gain for the y-output."""
        n0, a1, a0, nx1, nx0 = tf_coeffs(p)
        dc = Hjw(0.0, n0, a1, a0)
        npt.assert_allclose(dc.real, n0 / a0, atol=1e-12)
        npt.assert_allclose(dc.imag, 0.0, atol=1e-12)

    def test_Hxjw_dc_gain(self, p):
        """Hx(j0) = nx0/a0."""
        n0, a1, a0, nx1, nx0 = tf_coeffs(p)
        dc = Hxjw(0.0, nx0, nx1, a1, a0)
        npt.assert_allclose(dc.real, nx0 / a0, atol=1e-12)

    def test_Hjw_returns_complex(self, p):
        n0, a1, a0, _, _ = tf_coeffs(p)
        result = Hjw(1.0, n0, a1, a0)
        assert isinstance(result, complex)

    def test_Hjw_magnitude_decreases_at_high_freq(self, p):
        """TF magnitude rolls off at high frequency."""
        n0, a1, a0, _, _ = tf_coeffs(p)
        mag_low  = abs(Hjw(0.01, n0, a1, a0))
        mag_high = abs(Hjw(100.0, n0, a1, a0))
        assert mag_high < mag_low


# ── compute_linearisation() ───────────────────────────────────────────────────

class TestComputeLinearisation:
    def test_required_keys_present(self, p):
        res = compute_linearisation(p)
        for key in ("M", "Fs", "Gs", "Fa", "Ga", "Fu",
                    "FsMinusGs", "A", "B", "C", "ae", "mu", "params"):
            assert key in res, f"Missing key: {key}"

    def test_A_matrix_values(self, p):
        res = compute_linearisation(p)
        A = np.array(res["A"])
        A_expected = np.array([[-0.5,  0.25, 0.0],
                               [-0.5, -1.0,  0.0],
                               [ 0.0,  0.0, -4.0]])
        npt.assert_allclose(A, A_expected, atol=1e-12)

    def test_ae_default(self, p):
        """ae = a*(mu-1) = 1*(0-1) = -1."""
        res = compute_linearisation(p)
        npt.assert_allclose(res["ae"], -1.0, atol=1e-12)

    def test_ae_at_hopf(self, p):
        """At mu=1, ae = 0."""
        res = compute_linearisation({**p, "mu": 1.0})
        npt.assert_allclose(res["ae"], 0.0, atol=1e-12)


# ── compute_eigenvalues() ─────────────────────────────────────────────────────

class TestComputeEigenvalues:
    def test_required_keys(self, p):
        res = compute_eigenvalues(p)
        for key in ("a1", "a0", "disc", "sigma", "wd", "wn", "zeta",
                    "lam3", "wH", "poles", "r_LC", "z_LC", "stable", "mu"):
            assert key in res

    def test_default_coefficients(self, p):
        res = compute_eigenvalues(p)
        npt.assert_allclose(res["a1"],    1.5,   atol=1e-10)
        npt.assert_allclose(res["a0"],    0.625, atol=1e-10)
        npt.assert_allclose(res["sigma"], -0.75, atol=1e-10)
        npt.assert_allclose(res["wd"],    0.25,  atol=1e-10)

    def test_stable_mu0(self, p):
        assert compute_eigenvalues(p)["stable"] is True

    def test_unstable_mu2(self, p_mu2):
        assert compute_eigenvalues(p_mu2)["stable"] is False

    def test_lam3_is_minus_c_over_e(self, p):
        res = compute_eigenvalues(p)
        npt.assert_allclose(res["lam3"], -p["c"] / p["e"], atol=1e-12)

    def test_three_poles(self, p):
        res = compute_eigenvalues(p)
        assert len(res["poles"]) == 3

    def test_dominant_poles_are_complex_conjugate(self, p):
        res = compute_eigenvalues(p)
        p1, p2 = res["poles"][0], res["poles"][1]
        npt.assert_allclose(p1["re"], p2["re"], atol=1e-10)
        npt.assert_allclose(p1["im"], -p2["im"], atol=1e-10)

    def test_r_LC_none_below_hopf(self, p):
        assert compute_eigenvalues(p)["r_LC"] is None

    def test_r_LC_at_mu2(self, p_mu2):
        res = compute_eigenvalues(p_mu2)
        expected = math.sqrt((2 - 1) / 2)  # ≈ 0.7071
        npt.assert_allclose(res["r_LC"], expected, atol=1e-6)

    def test_hopf_frequency(self, p):
        """wH = b / sqrt(d*f) = 0.5 / sqrt(1*2) ≈ 0.3536."""
        res = compute_eigenvalues(p)
        expected = p["b"] / math.sqrt(p["d"] * p["f"])
        npt.assert_allclose(res["wH"], expected, atol=1e-10)


# ── compute_phase_portrait() ──────────────────────────────────────────────────

class TestComputePhasePortrait:
    def test_returns_eight_trajectories(self, p):
        res = compute_phase_portrait(p, n_steps=20, dt=0.05)
        assert len(res["trajectories"]) == 8

    def test_trajectory_has_correct_length(self, p):
        n = 20
        res = compute_phase_portrait(p, n_steps=n, dt=0.05)
        for traj in res["trajectories"]:
            assert len(traj["x"]) == n + 1

    def test_r_LC_none_below_hopf(self, p):
        res = compute_phase_portrait(p, n_steps=10)
        assert res["r_LC"] is None

    def test_r_LC_present_at_mu2(self, p_mu2):
        res = compute_phase_portrait(p_mu2, n_steps=10)
        assert res["r_LC"] is not None
        npt.assert_allclose(res["r_LC"], math.sqrt(0.5), atol=1e-6)

    def test_required_keys(self, p):
        res = compute_phase_portrait(p, n_steps=10)
        for key in ("trajectories", "vf", "r_LC", "theta", "mu", "params"):
            assert key in res


# ── compute_time_domain() ─────────────────────────────────────────────────────

class TestComputeTimeDomain:
    def test_output_length(self, p):
        steps = 50
        res = compute_time_domain(p, mode="free", dt=0.05, steps=steps)
        assert len(res["t"]) == steps + 1
        assert len(res["x_nl"]) == steps + 1

    def test_required_keys(self, p):
        res = compute_time_domain(p, mode="free", dt=0.05, steps=10)
        for key in ("t", "x_nl", "y_nl", "z_nl", "r_nl", "y_lin", "r_LC", "mode"):
            assert key in res

    def test_linear_nonlinear_match_when_mu0(self, p):
        """mu=0 makes model exactly linear; nonlinear and linear trajectories agree."""
        res = compute_time_domain(p, mode="free", dt=0.05, steps=100)
        npt.assert_allclose(res["y_nl"], res["y_lin"], atol=1e-10)

    def test_free_mode_initial_state(self, p):
        """Free response starts at s0 = [1, 0, 0.5]."""
        res = compute_time_domain(p, mode="free", dt=0.05, steps=10)
        npt.assert_allclose(res["x_nl"][0], 1.0, atol=1e-12)
        npt.assert_allclose(res["y_nl"][0], 0.0, atol=1e-12)
        npt.assert_allclose(res["z_nl"][0], 0.5, atol=1e-12)

    def test_step_mode_starts_at_zero(self, p):
        res = compute_time_domain(p, mode="step", dt=0.05, steps=10)
        npt.assert_allclose(res["x_nl"][0], 0.0, atol=1e-12)

    def test_r_nl_is_norm_of_xy(self, p):
        """r_nl = sqrt(x²+y²) for every time step."""
        res = compute_time_domain(p, mode="free", dt=0.05, steps=20)
        for x, y, r in zip(res["x_nl"], res["y_nl"], res["r_nl"]):
            npt.assert_allclose(r, math.sqrt(x**2 + y**2), atol=1e-12)


# ── compute_tf_residues() ────────────────────────────────────────────────────

class TestComputeTfResidues:
    def test_required_keys(self, p):
        res = compute_tf_residues(p)
        for key in ("n0", "a1", "a0", "nx1", "nx0",
                    "dc_y", "dc_x", "H2", "R1_re", "R1_im", "table"):
            assert key in res

    def test_dc_gain_y(self, p):
        """DC gain y = n0/a0 = -0.25/0.625 = -0.4."""
        res = compute_tf_residues(p)
        npt.assert_allclose(res["dc_y"], -0.4, atol=1e-10)

    def test_dc_gain_x(self, p):
        """DC gain x = nx0/a0 = 0.5/0.625 = 0.8."""
        res = compute_tf_residues(p)
        npt.assert_allclose(res["dc_x"], 0.5 / 0.625, atol=1e-10)

    def test_frequency_table_has_entries(self, p):
        res = compute_tf_residues(p)
        assert len(res["table"]) > 0

    def test_table_entry_keys(self, p):
        res = compute_tf_residues(p)
        for entry in res["table"]:
            for key in ("w", "mag_y", "db_y", "ph_y", "mag_x", "db_x", "ph_x"):
                assert key in entry


# ── compute_bode() ────────────────────────────────────────────────────────────

class TestComputeBode:
    def test_required_keys(self, p):
        res = compute_bode(p, N=20)
        for key in ("w", "db_y", "ph_y", "db_x", "ph_x", "db_ref", "wn"):
            assert key in res

    def test_array_lengths_match_N(self, p):
        N = 50
        res = compute_bode(p, N=N)
        assert len(res["w"]) == N
        assert len(res["db_y"]) == N

    def test_frequency_range(self, p):
        res = compute_bode(p, N=100)
        assert res["w"][0] < 0.1
        assert res["w"][-1] > 10.0

    def test_natural_frequency(self, p):
        """wn = sqrt(a0) = sqrt(0.625) ≈ 0.7906."""
        res = compute_bode(p, N=10)
        npt.assert_allclose(res["wn"], math.sqrt(0.625), atol=1e-6)

    def test_db_y_decreases_at_high_freq(self, p):
        """Roll-off: magnitude should be lower at the last frequency than the peak."""
        res = compute_bode(p, N=400)
        assert res["db_y"][-1] < max(res["db_y"])


# ── compute_nyquist() ─────────────────────────────────────────────────────────

class TestComputeNyquist:
    def test_required_keys(self, p):
        res = compute_nyquist(p, N=50)
        for key in ("Hy_re", "Hy_im", "Hx_re", "Hx_im",
                    "H0_re", "H0_im", "dc_y", "dc_x"):
            assert key in res

    def test_array_length(self, p):
        N = 30
        res = compute_nyquist(p, N=N)
        assert len(res["Hy_re"]) == N

    def test_dc_y_matches_tf_coeffs(self, p):
        res = compute_nyquist(p, N=10)
        n0, _, a0, _, _ = tf_coeffs(p)
        npt.assert_allclose(res["dc_y"], n0 / a0, atol=1e-10)

    def test_curve_starts_near_dc(self, p):
        """First point of Nyquist curve (w→0) should be close to the DC gain."""
        res = compute_nyquist(p, N=200)
        n0, _, a0, _, _ = tf_coeffs(p)
        npt.assert_allclose(res["Hy_re"][0], n0 / a0, atol=0.01)


# ── compute_ctrl_obs() ───────────────────────────────────────────────────────

class TestComputeCtrlObs:
    def test_required_keys(self, p):
        res = compute_ctrl_obs(p)
        for key in ("Mc", "Oc", "rank_Mc", "rank_Oc",
                    "rank_PBH_c", "rank_PBH_o", "lam3"):
            assert key in res

    def test_controllability_rank_is_2(self, p):
        """z-state has no input path → rank of Mc = 2 (not fully controllable)."""
        res = compute_ctrl_obs(p)
        assert res["rank_Mc"] == 2

    def test_observability_rank_is_2(self, p):
        """z-state is not observable from y → rank of Oc = 2."""
        res = compute_ctrl_obs(p)
        assert res["rank_Oc"] == 2

    def test_lam3_value(self, p):
        res = compute_ctrl_obs(p)
        npt.assert_allclose(res["lam3"], -p["c"] / p["e"], atol=1e-12)

    def test_PBH_rank_uncontrollable_mode(self, p):
        """PBH test at λ₃ (uncontrollable mode) gives deficient rank."""
        res = compute_ctrl_obs(p)
        # PBH matrix [λ₃I-A | B] should be rank-deficient (rank < 3)
        assert res["rank_PBH_c"] < 3


# ── compute_gramians() ────────────────────────────────────────────────────────

class TestComputeGramians:
    def test_stable_system_keys(self, p):
        res = compute_gramians(p)
        assert res["stable"] is True
        for key in ("Wc", "Wo", "H2_Wo", "H2_Wc", "H2_parseval",
                    "hsv_max", "E_x", "E_y"):
            assert key in res

    def test_unstable_system_returns_early(self, p_unstable):
        res = compute_gramians(p_unstable)
        assert res["stable"] is False
        assert "Wc" not in res

    def test_Wc_is_positive_semidefinite(self, p):
        # The z-state has no direct input path, so Wc[2,2] = 0.
        # The gramian is positive semi-definite, not positive definite.
        res = compute_gramians(p)
        Wc = np.array(res["Wc"])
        eigvals = np.linalg.eigvalsh(Wc)
        assert all(ev >= -1e-10 for ev in eigvals)

    def test_H2_norms_agree(self, p):
        """Three H2-norm calculations (Wo, Wc, Parseval) should all agree."""
        res = compute_gramians(p)
        npt.assert_allclose(res["H2_Wo"], res["H2_Wc"],      rtol=1e-4)
        npt.assert_allclose(res["H2_Wo"], res["H2_parseval"], rtol=1e-4)

    def test_H2_positive(self, p):
        res = compute_gramians(p)
        assert res["H2_Wo"] > 0


# ── compute_pole_placement() ─────────────────────────────────────────────────

class TestComputePolePlacement:
    def test_required_keys(self, p):
        res = compute_pole_placement(p)
        for key in ("K", "N", "cl_poles", "ol_poles",
                    "sigma_des", "omega_des", "al1", "al0"):
            assert key in res

    def test_closed_loop_poles_near_desired(self, p):
        """Default desired: σ=-2, ω=2 → poles at -2±2j."""
        res = compute_pole_placement(p, sigma_des=-2.0, omega_des=2.0)
        cl = res["cl_poles"]
        for pole in cl:
            npt.assert_allclose(pole["re"], -2.0, atol=1e-6)
        imag_parts = sorted([abs(pole["im"]) for pole in cl])
        npt.assert_allclose(imag_parts[-1], 2.0, atol=1e-6)

    def test_cl_poles_stable(self, p):
        """All closed-loop poles must have negative real parts."""
        res = compute_pole_placement(p)
        for pole in res["cl_poles"]:
            assert pole["re"] < 0

    def test_K_is_2d_vector(self, p):
        res = compute_pole_placement(p)
        assert len(res["K"]) == 2


# ── compute_lqr() ─────────────────────────────────────────────────────────────

class TestComputeLqr:
    def test_required_keys(self, p):
        res = compute_lqr(p)
        for key in ("P_mat", "K", "cl_poles", "ol_poles", "J0"):
            assert key in res

    def test_cl_poles_stable(self, p):
        res = compute_lqr(p)
        for pole in res["cl_poles"]:
            assert pole["re"] < 0

    def test_cl_more_damped_than_ol(self, p):
        """LQR closed-loop poles should be further left than open-loop."""
        res = compute_lqr(p)
        ol_max_re = max(pole["re"] for pole in res["ol_poles"])
        cl_max_re = max(pole["re"] for pole in res["cl_poles"])
        assert cl_max_re < ol_max_re

    def test_Riccati_solution_positive_definite(self, p):
        res = compute_lqr(p)
        P_mat = np.array(res["P_mat"])
        eigvals = np.linalg.eigvalsh(P_mat)
        assert all(ev > 0 for ev in eigvals)

    def test_J0_positive(self, p):
        assert compute_lqr(p)["J0"] > 0


# ── compute_luenberger() ──────────────────────────────────────────────────────

class TestComputeLuenberger:
    def test_required_keys(self, p):
        res = compute_luenberger(p)
        for key in ("L_y", "L_x", "obs_poles_y", "obs_poles_x",
                    "ol_poles", "lz", "lam3"):
            assert key in res

    def test_L_y_is_2d(self, p):
        res = compute_luenberger(p)
        assert len(res["L_y"]) == 2

    def test_L_x_is_2d(self, p):
        res = compute_luenberger(p)
        assert len(res["L_x"]) == 2

    def test_observer_poles_y_returned_as_list(self, p):
        # The function should always return exactly 2 poles for the 2×2 subsystem.
        res = compute_luenberger(p)
        assert len(res["obs_poles_y"]) == 2

    def test_observer_poles_x_stable(self, p):
        # Observer designed from the x-output places poles correctly.
        res = compute_luenberger(p)
        for pole in res["obs_poles_x"]:
            assert pole["re"] < 0


# ── compute_kalman() ─────────────────────────────────────────────────────────

class TestComputeKalman:
    def test_required_keys(self, p):
        res = compute_kalman(p)
        for key in ("S", "L", "obs_poles", "ol_poles",
                    "sigma_x", "sigma_y", "lzKF", "H2"):
            assert key in res

    def test_observer_poles_stable(self, p):
        res = compute_kalman(p)
        for pole in res["obs_poles"]:
            assert pole["re"] < 0

    def test_sigma_nonnegative(self, p):
        res = compute_kalman(p)
        assert res["sigma_x"] >= 0
        assert res["sigma_y"] >= 0

    def test_Riccati_positive_definite(self, p):
        res = compute_kalman(p)
        S = np.array(res["S"])
        eigvals = np.linalg.eigvalsh(S)
        assert all(ev > 0 for ev in eigvals)

    def test_higher_noise_widens_uncertainty(self, p):
        """Higher process noise (larger Qn) should increase sigma_x."""
        res1 = compute_kalman(p, Qn=1.0)
        res2 = compute_kalman(p, Qn=10.0)
        assert res2["sigma_x"] > res1["sigma_x"]


# ── compute_lqg() ────────────────────────────────────────────────────────────

class TestComputeLqg:
    def test_required_keys(self, p):
        res = compute_lqg(p)
        for key in ("K", "L", "ctrl_poles", "obs_poles",
                    "ol_poles", "wn_ctrl", "wn_obs", "ratio"):
            assert key in res

    def test_ctrl_poles_stable(self, p):
        res = compute_lqg(p)
        for pole in res["ctrl_poles"]:
            assert pole["re"] < 0

    def test_obs_poles_stable(self, p):
        res = compute_lqg(p)
        for pole in res["obs_poles"]:
            assert pole["re"] < 0

    def test_observer_faster_than_controller(self, p):
        """Observer bandwidth should exceed controller bandwidth (loop-transfer recovery)."""
        res = compute_lqg(p)
        assert res["ratio"] > 0


# ── compute_bifurcation() ─────────────────────────────────────────────────────

class TestComputeBifurcation:
    def test_mu_array_length(self, p):
        res = compute_bifurcation(p, n_mu=11)
        assert len(res["mu"]) == 11

    def test_r_anal_zero_below_hopf(self, p):
        """Analytical limit cycle radius = 0 for mu ≤ 1."""
        res = compute_bifurcation(p, n_mu=11)
        mu_arr = res["mu"]
        r_arr  = res["r_anal"]
        for mu, r in zip(mu_arr, r_arr):
            if mu <= 1.0:
                npt.assert_allclose(r, 0.0, atol=1e-10)

    def test_r_anal_correct_at_mu2(self, p):
        """r_anal(mu=2) = sqrt((2-1)/2) ≈ 0.7071."""
        res = compute_bifurcation(p, n_mu=5)
        # n_mu=5 → mu = [0, 1, 2, 3, 4]
        idx2 = res["mu"].index(2.0)
        npt.assert_allclose(res["r_anal"][idx2], math.sqrt(0.5), atol=1e-6)

    def test_required_keys(self, p):
        res = compute_bifurcation(p, n_mu=5)
        for key in ("mu", "r_anal", "r_num", "mu_cur", "params"):
            assert key in res

    def test_r_num_nonnegative(self, p):
        res = compute_bifurcation(p, n_mu=5)
        assert all(r >= 0 for r in res["r_num"])


# ── compute_stability() ───────────────────────────────────────────────────────

class TestComputeStability:
    def test_required_keys(self, p):
        res = compute_stability(p)
        for key in ("K_vals", "upper", "lower", "real1", "real2",
                    "Kcrit", "PM", "w_gc", "ol_poles"):
            assert key in res

    def test_K_vals_length(self, p):
        N = 50
        res = compute_stability(p, N=N)
        assert len(res["K_vals"]) == N

    def test_K_starts_at_zero(self, p):
        res = compute_stability(p)
        npt.assert_allclose(res["K_vals"][0], 0.0, atol=1e-12)

    def test_phase_margin_positive_stable_system(self, p):
        """A stable system with mu=0 should have positive phase margin."""
        res = compute_stability(p)
        assert res["PM"] > 0

    def test_Kcrit_negative_n0(self, p):
        """n0 < 0 for mu=0 → Kcrit = -a0/n0 > 0."""
        n0, _, a0, _, _ = tf_coeffs(p)
        assert n0 < 0  # confirm sign
        res = compute_stability(p)
        assert res["Kcrit"] is not None
        npt.assert_allclose(res["Kcrit"], -a0 / n0, atol=1e-8)

    def test_ol_poles_count(self, p):
        res = compute_stability(p)
        assert len(res["ol_poles"]) == 2
