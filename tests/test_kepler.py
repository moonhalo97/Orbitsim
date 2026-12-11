"""Pengujian Seam 1b: tolok ukur analitik Kepler sebagai oracle independen."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orbitsim.constants import AU, EARTH_LEO, GM_SUN, SUN_EARTH, Scenario
from orbitsim.initial_conditions import make_initial_condition
from orbitsim.kepler import (
    KeplerState,
    analytic_state,
    analytic_states,
    conic_radius,
    solve_barker,
    solve_kepler_elliptic,
    solve_kepler_hyperbolic,
)


@pytest.mark.parametrize("e", [0.0, 0.3, 0.75, 0.9, 0.99, 0.9999])
@pytest.mark.parametrize(
    "E_true",
    [0.0, 1e-4, math.pi / 6.0, math.pi / 2.0, math.pi, 4.0, 2.0 * math.pi + 0.7, -1.3],
)
def test_solve_kepler_elliptic_recovers_eccentric_anomaly(e: float, E_true: float) -> None:
    M = E_true - e * math.sin(E_true)
    E = solve_kepler_elliptic(M, e)
    assert E == pytest.approx(E_true, abs=1e-13, rel=1e-13)
    assert abs((E - e * math.sin(E)) - M) < 1e-14


@pytest.mark.parametrize("bad_e", [-0.1, 1.0, 1.2, math.nan, math.inf])
def test_solve_kepler_elliptic_rejects_invalid_eccentricity(bad_e: float) -> None:
    with pytest.raises(ValueError):
        solve_kepler_elliptic(0.5, bad_e)


@pytest.mark.parametrize("bad_M", [math.nan, math.inf, -math.inf])
def test_solve_kepler_elliptic_rejects_nonfinite_mean_anomaly(bad_M: float) -> None:
    with pytest.raises(ValueError):
        solve_kepler_elliptic(bad_M, 0.5)


@pytest.mark.parametrize("e", [1.0001, 1.25, 2.0, 5.0])
@pytest.mark.parametrize("H_true", [0.0, 1e-4, 0.5, 2.0, 8.0, -1.5])
def test_solve_kepler_hyperbolic_recovers_hyperbolic_anomaly(e: float, H_true: float) -> None:
    M_h = e * math.sinh(H_true) - H_true
    H = solve_kepler_hyperbolic(M_h, e)
    assert H == pytest.approx(H_true, abs=1e-13, rel=1e-13)
    assert abs((e * math.sinh(H) - H) - M_h) <= 1e-13 * max(1.0, abs(M_h))


@pytest.mark.parametrize("bad_e", [0.5, 1.0, -1.5, math.nan, math.inf])
def test_solve_kepler_hyperbolic_rejects_invalid_eccentricity(bad_e: float) -> None:
    with pytest.raises(ValueError):
        solve_kepler_hyperbolic(1.0, bad_e)


@pytest.mark.parametrize("bad_M", [math.nan, math.inf, -math.inf])
def test_solve_kepler_hyperbolic_rejects_nonfinite_mean_anomaly(bad_M: float) -> None:
    with pytest.raises(ValueError):
        solve_kepler_hyperbolic(bad_M, 1.5)


@pytest.mark.parametrize(("p", "GM"), [(2.0 * AU, GM_SUN), (2.0, 1.0)])
@pytest.mark.parametrize("D_true", [0.0, 1e-8, 0.5, 1.0, 5.0, 50.0, -2.0])
def test_solve_barker_recovers_parabolic_anomaly(p: float, GM: float, D_true: float) -> None:
    t = 0.5 * math.sqrt((p**3) / GM) * (D_true + (D_true**3) / 3.0)
    D = solve_barker(t, p, GM)
    assert D == pytest.approx(D_true, abs=1e-13, rel=1e-13)


@pytest.mark.parametrize(
    ("t", "p", "GM"),
    [
        (1.0, 0.0, 1.0),
        (1.0, -2.0, 1.0),
        (1.0, 2.0, 0.0),
        (1.0, 2.0, -1.0),
        (math.nan, 2.0, 1.0),
        (math.inf, 2.0, 1.0),
    ],
)
def test_solve_barker_rejects_invalid_inputs(t: float, p: float, GM: float) -> None:
    with pytest.raises(ValueError):
        solve_barker(t, p, GM)


@pytest.mark.parametrize(
    ("scenario", "k"),
    [
        (SUN_EARTH, 1.0),
        (SUN_EARTH, 0.7),
        (SUN_EARTH, 1.2),
        (SUN_EARTH, math.sqrt(2.0)),
        (SUN_EARTH, 1.6),
        (EARTH_LEO, 1.0),
        (EARTH_LEO, 1.6),
    ],
)
def test_analytic_state_conserves_energy_and_angular_momentum_counterclockwise(
    scenario: Scenario, k: float
) -> None:
    ic = make_initial_condition(scenario, k=k)
    state0 = analytic_state(ic, 0.0)
    assert isinstance(state0, KeplerState)
    assert state0.x == pytest.approx(ic.x0, rel=1e-14, abs=1e-12 * scenario.r0)
    assert state0.y == pytest.approx(0.0, abs=1e-13 * scenario.r0)
    assert state0.vx == pytest.approx(0.0, abs=1e-13 * ic.v0)
    assert state0.vy == pytest.approx(ic.v0, rel=1e-14)

    span = ic.T_orbit if ic.T_orbit is not None else 3.0 * ic.T_ref
    times = np.linspace(0.0, span, 25, dtype=np.float64)
    x, y, vx, vy = analytic_states(ic, times)
    assert x.dtype == np.float64 and x.shape == times.shape

    GM = scenario.GM
    energy_scale = GM / scenario.r0 if ic.orbit_class == "parabolic" else abs(ic.eps0)
    for idx, t in enumerate(times):
        s = analytic_state(ic, float(t))
        assert x[idx] == s.x
        assert y[idx] == s.y
        assert vx[idx] == s.vx
        assert vy[idx] == s.vy

        r = math.hypot(s.x, s.y)
        v2 = s.vx * s.vx + s.vy * s.vy
        eps = 0.5 * v2 - GM / r
        h = s.x * s.vy - s.y * s.vx

        assert abs(eps - ic.eps0) / energy_scale < 1e-12
        assert h > 0.0
        assert abs(h - ic.h0) / ic.h0 < 1e-12


@pytest.mark.parametrize("k", [0.7, 1.0, 1.2])
def test_bound_orbit_periodicity_and_opposite_apsis(k: float) -> None:
    ic = make_initial_condition(SUN_EARTH, k=k)
    assert ic.T_orbit is not None
    T_orbit = ic.T_orbit

    after_one = analytic_state(ic, T_orbit)
    assert math.hypot(after_one.x - ic.x0, after_one.y - ic.y0) < 1e-13 * SUN_EARTH.r0
    assert math.hypot(after_one.vx - ic.vx0, after_one.vy - ic.vy0) < 1e-13 * ic.v0

    after_hundred = analytic_state(ic, 100.0 * T_orbit)
    assert math.hypot(after_hundred.x - ic.x0, after_hundred.y - ic.y0) < 1e-11 * SUN_EARTH.r0

    half = analytic_state(ic, 0.5 * T_orbit)
    expected_opposite_x = -ic.r_p if k < 1.0 else -(ic.r_a or ic.r_p)
    assert half.x == pytest.approx(expected_opposite_x, rel=1e-13)
    assert half.y == pytest.approx(0.0, abs=1e-12 * SUN_EARTH.r0)
    assert half.vx == pytest.approx(0.0, abs=1e-12 * ic.v0)
    assert half.vy < 0.0


@pytest.mark.parametrize("k", [0.7, 1.0, 1.2, math.sqrt(2.0), 1.6])
def test_analytic_velocity_matches_position_time_derivative(k: float) -> None:
    ic = make_initial_condition(SUN_EARTH, k=k)
    span = ic.T_orbit if ic.T_orbit is not None else ic.T_ref
    t = 0.37 * span
    dt = 1e-5 * span

    prev_s = analytic_state(ic, t - dt)
    mid_s = analytic_state(ic, t)
    next_s = analytic_state(ic, t + dt)

    vx_fd = (next_s.x - prev_s.x) / (2.0 * dt)
    vy_fd = (next_s.y - prev_s.y) / (2.0 * dt)
    assert math.hypot(mid_s.vx - vx_fd, mid_s.vy - vy_fd) / ic.v0 < 1e-7


@pytest.mark.parametrize("t_factor", [0.25, 1.0])
def test_continuity_across_parabolic_boundary_e_to_1(t_factor: float) -> None:
    k_par = math.sqrt(2.0)
    ic_par = make_initial_condition(SUN_EARTH, k=k_par)
    t = t_factor * ic_par.T_ref
    s_par = analytic_state(ic_par, t)
    energy_scale = SUN_EARTH.GM / SUN_EARTH.r0

    deltas = (1e-5, 1e-6, 1e-7)
    for sign in (-1.0, 1.0):
        pos_errs: list[float] = []
        vel_errs: list[float] = []
        for delta in deltas:
            ic = make_initial_condition(SUN_EARTH, k=k_par + sign * delta)
            expected_class = "elliptic" if sign < 0.0 else "hyperbolic"
            assert ic.orbit_class == expected_class

            s = analytic_state(ic, t)
            r = math.hypot(s.x, s.y)
            eps = 0.5 * (s.vx * s.vx + s.vy * s.vy) - SUN_EARTH.GM / r
            h = s.x * s.vy - s.y * s.vx
            assert abs(eps - ic.eps0) / energy_scale < 1e-12
            assert abs(h - ic.h0) / ic.h0 < 1e-12

            pos_errs.append(math.hypot(s.x - s_par.x, s.y - s_par.y) / SUN_EARTH.r0)
            vel_errs.append(math.hypot(s.vx - s_par.vx, s.vy - s_par.vy) / SUN_EARTH.v_escape)

        assert pos_errs[0] / pos_errs[1] == pytest.approx(10.0, rel=1e-2)
        assert pos_errs[1] / pos_errs[2] == pytest.approx(10.0, rel=1e-2)
        assert vel_errs[0] / vel_errs[1] == pytest.approx(10.0, rel=1e-2)
        assert vel_errs[1] / vel_errs[2] == pytest.approx(10.0, rel=1e-2)
        assert pos_errs[2] < 2e-6
        assert vel_errs[2] < 5e-7


@pytest.mark.parametrize("k", [0.7, 1.0, 1.2, math.sqrt(2.0), 1.6])
def test_analytic_trajectory_matches_conic_equation(k: float) -> None:
    ic = make_initial_condition(SUN_EARTH, k=k)
    span = ic.T_orbit if ic.T_orbit is not None else 3.0 * ic.T_ref
    times = np.linspace(0.0, span, 30, dtype=np.float64)
    x, y, _, _ = analytic_states(ic, times)
    theta = np.arctan2(y, x)
    r_num = np.hypot(x, y)

    r_conic_arr = conic_radius(ic, theta)
    assert isinstance(r_conic_arr, np.ndarray)
    assert r_conic_arr.dtype == np.float64
    assert r_conic_arr.shape == theta.shape
    assert np.max(np.abs(r_num - r_conic_arr)) / ic.p < 1e-12

    for idx in range(theta.size):
        r_scalar = conic_radius(ic, float(theta[idx]))
        assert isinstance(r_scalar, float)
        assert abs(float(r_num[idx]) - r_scalar) / ic.p < 1e-12


@pytest.mark.parametrize("k", [math.sqrt(2.0), 1.6])
def test_conic_radius_rejects_unbound_asymptote_or_beyond(k: float) -> None:
    ic = make_initial_condition(SUN_EARTH, k=k)
    with pytest.raises(ValueError):
        conic_radius(ic, math.pi)
    with pytest.raises(ValueError):
        conic_radius(ic, np.array([0.0, math.pi], dtype=np.float64))


def test_conic_radius_rejects_nonfinite_angle() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    with pytest.raises(ValueError):
        conic_radius(ic, math.nan)
    with pytest.raises(ValueError):
        conic_radius(ic, np.array([0.0, math.inf], dtype=np.float64))
