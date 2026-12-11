"""Pengujian modul fisika gaya sentral, besaran kekal, dan elemen oskulasi."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from orbitsim.constants import AU, GM_EARTH, GM_SUN, R_EARTH, SUN_EARTH
from orbitsim.initial_conditions import make_initial_condition
from orbitsim.kepler import analytic_states
from orbitsim.physics import (
    OsculatingElements,
    central_acceleration,
    make_gravity_accel,
    osculating_elements,
    osculating_elements_array,
    specific_angular_momentum,
    specific_energy,
)


def test_central_acceleration_and_make_gravity_accel_sun_earth() -> None:
    ax, ay = central_acceleration((AU, 0.0), GM_SUN)
    expected_mag = GM_SUN / (AU * AU)
    assert ax == pytest.approx(-expected_mag, rel=1e-15)
    assert ay == 0.0

    # Titik miring (3, 4, 5) * 1e11 m
    r_val = 5.0e11
    pos = (3.0e11, 4.0e11)
    mag = GM_SUN / (r_val * r_val)
    ax_rot, ay_rot = central_acceleration(pos, GM_SUN)
    assert ax_rot == pytest.approx(-0.6 * mag, rel=1e-15)
    assert ay_rot == pytest.approx(-0.8 * mag, rel=1e-15)

    accel_fn = make_gravity_accel(GM_SUN)
    assert accel_fn((AU, 0.0)) == pytest.approx((ax, ay), rel=1e-15)
    assert accel_fn(pos) == pytest.approx((ax_rot, ay_rot), rel=1e-15)


@pytest.mark.parametrize(
    ("pos", "gm"),
    [
        ((0.0, 0.0), GM_SUN),
        ((AU, 0.0), 0.0),
        ((AU, 0.0), -GM_SUN),
        ((AU, 0.0), math.nan),
        ((AU, 0.0), math.inf),
        ((math.nan, 0.0), GM_SUN),
        ((0.0, math.inf), GM_SUN),
    ],
)
def test_central_acceleration_rejects_invalid_inputs(
    pos: tuple[float, float], gm: float
) -> None:
    with pytest.raises(ValueError):
        central_acceleration(pos, gm)


@pytest.mark.parametrize("bad_gm", [0.0, -1.0, math.nan, math.inf])
def test_make_gravity_accel_rejects_invalid_gm(bad_gm: float) -> None:
    with pytest.raises(ValueError):
        make_gravity_accel(bad_gm)


def test_make_gravity_accel_rejects_zero_radius_at_call_time() -> None:
    accel_fn = make_gravity_accel(GM_EARTH)
    with pytest.raises(ValueError):
        accel_fn((0.0, 0.0))


@pytest.mark.parametrize(
    "k",
    [0.7, 1.0, 1.2, math.sqrt(2.0), 1.6],
)
def test_specific_energy_and_angular_momentum_scalar_and_array(k: float) -> None:
    ic = make_initial_condition(SUN_EARTH, k=k)
    eps0_scalar = specific_energy(ic.x0, ic.y0, ic.vx0, ic.vy0, SUN_EARTH.GM)
    h0_scalar = specific_angular_momentum(ic.x0, ic.y0, ic.vx0, ic.vy0)

    assert isinstance(eps0_scalar, float)
    assert isinstance(h0_scalar, float)

    if ic.orbit_class == "parabolic":
        # Pada parabola v_0 = sqrt(2 GM / r0), eps_0 harus tepat atau nyaris nol
        assert abs(eps0_scalar) / (SUN_EARTH.GM / SUN_EARTH.r0) < 1e-15
    else:
        assert eps0_scalar == pytest.approx(ic.eps0, rel=1e-14)
    assert h0_scalar == pytest.approx(ic.h0, rel=1e-14)

    span = ic.T_orbit if ic.T_orbit is not None else 2.5 * ic.T_ref
    times = np.linspace(0.0, span, 20, dtype=np.float64)
    xs, ys, vxs, vys = analytic_states(ic, times)

    eps_arr = specific_energy(xs, ys, vxs, vys, SUN_EARTH.GM)
    h_arr = specific_angular_momentum(xs, ys, vxs, vys)
    assert isinstance(eps_arr, np.ndarray)
    assert isinstance(h_arr, np.ndarray)
    assert eps_arr.dtype == np.float64 and eps_arr.shape == times.shape
    assert h_arr.dtype == np.float64 and h_arr.shape == times.shape

    energy_scale = SUN_EARTH.GM / SUN_EARTH.r0 if ic.orbit_class == "parabolic" else abs(ic.eps0)
    assert np.max(np.abs(eps_arr - ic.eps0)) / energy_scale < 1e-12
    assert np.max(np.abs(h_arr - ic.h0)) / ic.h0 < 1e-12


def test_specific_energy_and_momentum_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        specific_energy(0.0, 0.0, 0.0, 100.0, GM_SUN)
    with pytest.raises(ValueError):
        specific_energy(AU, 0.0, 0.0, 100.0, -GM_SUN)
    with pytest.raises(ValueError):
        specific_energy(math.nan, 0.0, 0.0, 100.0, GM_SUN)
    with pytest.raises(ValueError):
        specific_angular_momentum(AU, math.inf, 0.0, 100.0)
    with pytest.raises(ValueError):
        specific_energy(
            np.array([AU, 0.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 100.0]),
            np.array([100.0, 0.0]),
            GM_SUN,
        )
    with pytest.raises(ValueError):
        specific_energy(
            np.array([AU, AU]),
            np.array([0.0]),
            np.array([0.0, 0.0]),
            np.array([100.0, 100.0]),
            GM_SUN,
        )
    with pytest.raises(ValueError):
        specific_angular_momentum(
            np.array([AU, AU]),
            np.array([0.0]),
            np.array([0.0, 0.0]),
            np.array([100.0, 100.0]),
        )


@pytest.mark.parametrize("k", [0.5, 1.0, 1.2, math.sqrt(2.0), 1.5])
def test_osculating_elements_match_analytic_initial_condition_and_stay_invariant(
    k: float,
) -> None:
    ic = make_initial_condition(SUN_EARTH, k=k)
    elem0 = osculating_elements(ic.x0, ic.y0, ic.vx0, ic.vy0, SUN_EARTH.GM)
    assert isinstance(elem0, OsculatingElements)

    if ic.orbit_class == "parabolic":
        assert elem0.e == pytest.approx(1.0, abs=1e-14)
        assert elem0.p == pytest.approx(ic.p, rel=1e-14)
        assert math.isinf(elem0.a) or abs(ic.scenario.r0 / elem0.a) < 1e-14
    else:
        assert elem0.a == pytest.approx(ic.a, rel=1e-13)
        assert elem0.e == pytest.approx(ic.e, abs=1e-14, rel=1e-13)
        assert elem0.p == pytest.approx(ic.p, rel=1e-14)

    span = ic.T_orbit if ic.T_orbit is not None else 2.0 * ic.T_ref
    times = np.linspace(0.0, span, 25, dtype=np.float64)
    xs, ys, vxs, vys = analytic_states(ic, times)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        a_arr, e_arr, p_arr = osculating_elements_array(xs, ys, vxs, vys, SUN_EARTH.GM)

    assert a_arr.shape == times.shape and a_arr.dtype == np.float64
    assert e_arr.shape == times.shape and e_arr.dtype == np.float64
    assert p_arr.shape == times.shape and p_arr.dtype == np.float64

    assert np.max(np.abs(p_arr - ic.p)) / ic.p < 1e-12
    if ic.orbit_class == "parabolic":
        assert np.max(np.abs(e_arr - 1.0)) < 1e-12
        # 1/a harus sangat dekat dengan 0 untuk lintasan parabola
        assert np.max(np.abs(1.0 / a_arr)) * SUN_EARTH.r0 < 1e-12
    else:
        assert np.max(np.abs(a_arr - ic.a)) / abs(ic.a) < 1e-12
        assert np.max(np.abs(e_arr - ic.e)) < 1e-12


def test_osculating_elements_circular_orbit_lrl_precision() -> None:
    # Menguji di berbagai sudut orbit lingkaran: tidak boleh DomainError atau kehilangan presisi ~1e-8
    ic = make_initial_condition(SUN_EARTH, k=1.0)
    angles = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    r = ic.r_p
    v = ic.v0
    xs = r * np.cos(angles)
    ys = r * np.sin(angles)
    vxs = -v * np.sin(angles)
    vys = v * np.cos(angles)

    a_arr, e_arr, p_arr = osculating_elements_array(xs, ys, vxs, vys, SUN_EARTH.GM)
    assert np.max(e_arr) < 1e-14
    assert np.max(np.abs(a_arr - r)) / r < 1e-14
    assert np.max(np.abs(p_arr - r)) / r < 1e-14

    for idx in range(angles.size):
        elem = osculating_elements(
            float(xs[idx]), float(ys[idx]), float(vxs[idx]), float(vys[idx]), SUN_EARTH.GM
        )
        assert elem.e < 1e-14


def test_osculating_elements_exact_parabola_returns_inf_a() -> None:
    # Pada radius & kelajuan eksak v^2 = 2 GM / r sehingga eps == 0.0 tepat
    r = R_EARTH + 400_000.0
    v_esc = math.sqrt(2.0 * GM_EARTH / r)
    # Pastikan memakai nilai exact dari math.sqrt untuk memicu eps == 0 atau nyaris 0
    elem = osculating_elements(r, 0.0, 0.0, v_esc, GM_EARTH)
    assert elem.e == pytest.approx(1.0, abs=1e-14)
    assert elem.p == pytest.approx(2.0 * r, rel=1e-14)
    if elem.a != math.inf:
        assert abs(r / elem.a) < 1e-14

    # Kasus eksak eps == 0.0 secara aljabar biner: r = 2.0, GM = 1.0, v = 1.0 -> 0.5*1 - 1/2 = 0.0
    exact_elem = osculating_elements(2.0, 0.0, 0.0, 1.0, 1.0)
    assert math.isinf(exact_elem.a)
    assert exact_elem.e == pytest.approx(1.0, abs=1e-15)
    assert exact_elem.p == pytest.approx(4.0, rel=1e-15)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        a_arr, e_arr, p_arr = osculating_elements_array(
            np.array([2.0, 2.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            1.0,
        )
    assert np.all(np.isinf(a_arr))
    assert np.allclose(e_arr, 1.0, atol=1e-15)
    assert np.allclose(p_arr, 4.0, rtol=1e-15)


def test_osculating_elements_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        osculating_elements(0.0, 0.0, 0.0, 100.0, GM_SUN)
    with pytest.raises(ValueError):
        osculating_elements(AU, 0.0, 0.0, 100.0, 0.0)
    with pytest.raises(ValueError):
        osculating_elements(AU, math.nan, 0.0, 100.0, GM_SUN)
    with pytest.raises(ValueError):
        osculating_elements_array(
            np.array([AU]),
            np.array([0.0, 0.0]),
            np.array([0.0]),
            np.array([100.0]),
            GM_SUN,
        )
