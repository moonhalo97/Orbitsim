"""Pengujian untuk kondisi awal, konversi k ↔ v0, dan besaran analitik."""

from __future__ import annotations

import math

import pytest

from orbitsim.constants import AU, EARTH_LEO, GM_SUN, R_EARTH, R_SUN, SUN_EARTH, Scenario
from orbitsim.initial_conditions import (
    classify_orbit,
    collision_k_threshold,
    escape_k_threshold,
    k_to_v0,
    make_initial_condition,
    v0_to_k,
)


@pytest.mark.parametrize("scenario", [SUN_EARTH, EARTH_LEO])
@pytest.mark.parametrize("k", [0.1, 0.7, 1.0, 1.2, math.sqrt(2.0), 1.8])
def test_k_v0_round_trip(scenario: Scenario, k: float) -> None:
    v0 = k_to_v0(k, scenario)
    assert v0 == pytest.approx(k * scenario.v_circular, rel=1e-15)
    assert v0_to_k(v0, scenario) == pytest.approx(k, rel=1e-15)


@pytest.mark.parametrize("scenario", [SUN_EARTH, EARTH_LEO])
@pytest.mark.parametrize("v0", [500.0, 7_668.579, 29_784.6918, 45_000.0])
def test_v0_k_round_trip(scenario: Scenario, v0: float) -> None:
    k = v0_to_k(v0, scenario)
    assert k_to_v0(k, scenario) == pytest.approx(v0, rel=1e-15)


def test_make_initial_condition_accepts_k_or_v0_equivalently() -> None:
    ic_from_k = make_initial_condition(SUN_EARTH, k=1.2)
    ic_from_v0 = make_initial_condition("sun_earth", v0=1.2 * SUN_EARTH.v_circular)

    assert ic_from_k.x0 == AU
    assert ic_from_k.y0 == 0.0
    assert ic_from_k.vx0 == 0.0
    assert ic_from_k.vy0 == pytest.approx(ic_from_k.v0, rel=1e-15)
    assert ic_from_k.k == pytest.approx(ic_from_v0.k, rel=1e-15)
    assert ic_from_k.v0 == pytest.approx(ic_from_v0.v0, rel=1e-15)
    assert ic_from_k.h0 == pytest.approx(1.2 * math.sqrt(GM_SUN * AU), rel=1e-15)


@pytest.mark.parametrize(
    ("kwargs"),
    [
        {},
        {"k": 1.0, "v0": 1000.0},
        {"k": 0.0},
        {"k": -0.5},
        {"k": math.nan},
        {"k": math.inf},
        {"v0": 0.0},
        {"v0": -100.0},
        {"v0": math.nan},
        {"v0": math.inf},
    ],
)
def test_make_initial_condition_rejects_invalid_inputs(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        make_initial_condition(SUN_EARTH, **kwargs)


def test_analytic_elements_subcircular_ellipse_k_0_5() -> None:
    ic = make_initial_condition(SUN_EARTH, k=0.5)
    assert ic.orbit_class == "elliptic"
    assert ic.e == pytest.approx(0.75, rel=1e-15)
    assert ic.a == pytest.approx((4.0 / 7.0) * AU, rel=1e-15)
    assert ic.p == pytest.approx(0.25 * AU, rel=1e-15)
    assert ic.r_p == pytest.approx((1.0 / 7.0) * AU, rel=1e-15)
    assert ic.r_a == pytest.approx(AU, rel=1e-15)
    assert ic.omega == math.pi
    assert ic.T_orbit == pytest.approx((4.0 / 7.0) ** 1.5 * SUN_EARTH.T_ref, rel=1e-14)
    assert ic.T_ref == SUN_EARTH.T_ref
    assert ic.eps0 == pytest.approx(-0.875 * GM_SUN / AU, rel=1e-15)


def test_analytic_elements_circular_k_1_0() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.0)
    assert ic.orbit_class == "circular"
    assert ic.e == 0.0
    assert ic.a == AU
    assert ic.p == AU
    assert ic.r_p == AU
    assert ic.r_a == AU
    assert ic.omega == 0.0
    assert ic.T_orbit == pytest.approx(SUN_EARTH.T_ref, rel=1e-15)
    assert ic.eps0 == pytest.approx(-0.5 * GM_SUN / AU, rel=1e-15)


def test_analytic_elements_supercircular_ellipse_k_1_2() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    assert ic.orbit_class == "elliptic"
    assert ic.e == pytest.approx(0.44, rel=1e-15)
    assert ic.a == pytest.approx((25.0 / 14.0) * AU, rel=1e-15)
    assert ic.p == pytest.approx(1.44 * AU, rel=1e-15)
    assert ic.r_p == AU
    assert ic.r_a == pytest.approx((18.0 / 7.0) * AU, rel=1e-15)
    assert ic.omega == 0.0
    assert ic.T_orbit == pytest.approx((25.0 / 14.0) ** 1.5 * SUN_EARTH.T_ref, rel=1e-14)
    assert ic.eps0 == pytest.approx(-0.28 * GM_SUN / AU, rel=1e-15)


def test_analytic_elements_parabolic_k_sqrt2() -> None:
    ic = make_initial_condition(SUN_EARTH, k=math.sqrt(2.0))
    assert ic.orbit_class == "parabolic"
    assert ic.e == 1.0
    assert ic.p == pytest.approx(2.0 * AU, rel=1e-15)
    assert math.isinf(ic.a)
    assert ic.r_p == AU
    assert ic.r_a is None
    assert ic.T_orbit is None
    assert ic.omega == 0.0
    assert ic.eps0 == 0.0


def test_analytic_elements_hyperbolic_k_1_5() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.5)
    assert ic.orbit_class == "hyperbolic"
    assert ic.e == pytest.approx(1.25, rel=1e-15)
    assert ic.a == pytest.approx(-4.0 * AU, rel=1e-15)
    assert ic.p == pytest.approx(2.25 * AU, rel=1e-15)
    assert ic.r_p == AU
    assert ic.r_a is None
    assert ic.T_orbit is None
    assert ic.omega == 0.0
    assert ic.eps0 == pytest.approx(0.125 * GM_SUN / AU, rel=1e-15)


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1.0 + 5e-13, "circular"),
        (1.0 - 5e-13, "circular"),
        (1.0 + 1e-11, "elliptic"),
        (math.sqrt(2.0) + 1e-13, "parabolic"),
        (math.sqrt(2.0) - 1e-10, "elliptic"),
        (math.sqrt(2.0) + 1e-10, "hyperbolic"),
    ],
)
def test_classify_orbit_tolerance_boundaries(k: float, expected: str) -> None:
    assert classify_orbit(k) == expected


@pytest.mark.parametrize("bad_k", [0.0, -1.0, math.nan, math.inf])
def test_classify_orbit_rejects_invalid_k(bad_k: float) -> None:
    with pytest.raises(ValueError):
        classify_orbit(bad_k)


def test_analytic_collision_thresholds_for_earth_leo_and_sun_earth() -> None:
    leo_threshold = collision_k_threshold(EARTH_LEO)
    assert leo_threshold == pytest.approx(0.9846807, rel=1e-6)
    assert leo_threshold < 0.985

    leo_0_95 = make_initial_condition(EARTH_LEO, k=0.95)
    assert leo_0_95.collides_analytically is True
    assert leo_0_95.r_p < R_EARTH

    leo_0_984 = make_initial_condition(EARTH_LEO, k=0.984)
    assert leo_0_984.collides_analytically is True
    assert leo_0_984.r_p < R_EARTH

    leo_0_985 = make_initial_condition(EARTH_LEO, k=0.985)
    assert leo_0_985.collides_analytically is False
    assert leo_0_985.r_p >= R_EARTH

    assert make_initial_condition(EARTH_LEO, k=1.0).collides_analytically is False

    sun_threshold = collision_k_threshold(SUN_EARTH)
    assert sun_threshold == pytest.approx(0.096218, rel=1e-4)

    sun_0_095 = make_initial_condition(SUN_EARTH, k=0.095)
    assert sun_0_095.collides_analytically is True
    assert sun_0_095.r_p < R_SUN

    assert make_initial_condition(SUN_EARTH, k=0.097).collides_analytically is False
    assert make_initial_condition(SUN_EARTH, k=0.5).collides_analytically is False


def test_analytic_escape_k_threshold_and_round_trip() -> None:
    assert escape_k_threshold(50.0) == pytest.approx(1.40028008402801, rel=1e-12)
    assert escape_k_threshold(50.0) == pytest.approx(1.40028, abs=1e-5)

    factors = (10.0, 20.0, 50.0, 100.0, 200.0)
    thresholds = [escape_k_threshold(f) for f in factors]
    for f, k_star in zip(factors, thresholds, strict=True):
        expected = math.sqrt(2.0 * f / (f + 1.0))
        assert k_star == pytest.approx(expected, rel=1e-15)
        assert k_star < math.sqrt(2.0)
        ic = make_initial_condition(SUN_EARTH, k=k_star)
        assert ic.orbit_class == "elliptic"
        assert ic.r_a == pytest.approx(f * AU, rel=1e-12)

    assert thresholds == sorted(thresholds)
    assert len(set(thresholds)) == len(factors)


@pytest.mark.parametrize("bad_factor", [1.0, 0.5, 0.0, -10.0, math.nan, math.inf, True])
def test_escape_k_threshold_rejects_invalid_r_max_factor(bad_factor: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        escape_k_threshold(bad_factor)  # type: ignore[arg-type]

