"""Pengujian untuk konstanta SI dan registri skenario."""

from __future__ import annotations

import math

import pytest

from orbitsim.constants import (
    AU,
    EARTH_LEO,
    GM_EARTH,
    GM_SUN,
    LEO_ALTITUDE,
    R_EARTH,
    R_SUN,
    SCENARIOS,
    SUN_EARTH,
    Scenario,
    get_scenario,
)


def test_si_constants_match_iau_iers_values() -> None:
    assert GM_SUN == 1.32712440018e20
    assert GM_EARTH == 3.986004418e14
    assert AU == 1.495978707e11
    assert R_SUN == 6.957e8
    assert R_EARTH == 6.3781e6
    assert LEO_ALTITUDE == 400_000.0


def test_sun_earth_scenario_si_and_derived_scales() -> None:
    scenario = get_scenario("sun_earth")
    assert scenario == SUN_EARTH
    assert scenario.name == "sun_earth"
    assert scenario.GM == GM_SUN
    assert scenario.r0 == AU
    assert scenario.R_central == R_SUN

    # T_acuan Matahari-Bumi ~ 365,256 hari; v_lingkar ~ 29,785 km/s
    assert scenario.T_ref / 86_400.0 == pytest.approx(365.25636, rel=1e-5)
    assert scenario.v_circular == pytest.approx(29_784.6918, rel=1e-6)
    assert scenario.v_escape == pytest.approx(math.sqrt(2.0) * scenario.v_circular, rel=1e-15)


def test_earth_leo_scenario_si_and_derived_scales() -> None:
    scenario = get_scenario("earth_leo")
    assert scenario == EARTH_LEO
    assert scenario.name == "earth_leo"
    assert scenario.GM == GM_EARTH
    assert scenario.r0 == pytest.approx(R_EARTH + 400_000.0, rel=1e-15)
    assert scenario.R_central == R_EARTH

    # T_acuan Bumi-LEO (400 km) ~ 92,56 menit; v_lingkar ~ 7,669 km/s
    assert scenario.T_ref / 60.0 == pytest.approx(92.5597, rel=1e-4)
    assert scenario.v_circular == pytest.approx(7_668.579, rel=1e-5)
    assert scenario.v_escape == pytest.approx(math.sqrt(2.0) * scenario.v_circular, rel=1e-15)


def test_scenario_registry_contains_both_scenarios_and_rejects_unknown() -> None:
    assert set(SCENARIOS.keys()) == {"sun_earth", "earth_leo"}
    with pytest.raises(ValueError, match="skenario"):
        get_scenario("unknown")


@pytest.mark.parametrize(
    ("kwargs"),
    [
        {"name": "", "GM": 1.0, "r0": 2.0, "R_central": 1.0},
        {"name": "bad_gm", "GM": 0.0, "r0": 2.0, "R_central": 1.0},
        {"name": "neg_gm", "GM": -1.0, "r0": 2.0, "R_central": 1.0},
        {"name": "bad_r0", "GM": 1.0, "r0": 0.0, "R_central": 1.0},
        {"name": "bad_rc", "GM": 1.0, "r0": 2.0, "R_central": 0.0},
        {"name": "inside_central", "GM": 1.0, "r0": 1.0, "R_central": 1.0},
        {"name": "below_surface", "GM": 1.0, "r0": 0.5, "R_central": 1.0},
        {"name": "nan_gm", "GM": math.nan, "r0": 2.0, "R_central": 1.0},
        {"name": "inf_r0", "GM": 1.0, "r0": math.inf, "R_central": 1.0},
    ],
)
def test_scenario_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Scenario(**kwargs)  # type: ignore[arg-type]
