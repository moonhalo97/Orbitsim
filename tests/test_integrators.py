"""Pengujian kontrak seragam, registri, dan sifat langkah tunggal keempat integrator."""

from __future__ import annotations

import pytest

from orbitsim.integrators import (
    DEFAULT_INTEGRATOR,
    INTEGRATORS,
    IntegratorName,
    IntegratorSpec,
    euler_cromer_step,
    euler_step,
    get_integrator,
    rk4_step,
    verlet_step,
)
from orbitsim.physics import Vec2


def _const_gravity_accel(_pos: Vec2) -> Vec2:
    return (0.0, -9.8)


def _sho_accel(pos: Vec2) -> Vec2:
    return (-pos[0], -pos[1])


def test_integrator_registry_and_metadata_match_prd_spec() -> None:
    assert DEFAULT_INTEGRATOR == "verlet"
    assert set(INTEGRATORS.keys()) == {"euler", "euler_cromer", "verlet", "rk4"}

    default_spec = get_integrator()
    assert default_spec == INTEGRATORS["verlet"]
    assert isinstance(default_spec, IntegratorSpec)

    expected_props: dict[IntegratorName, tuple[int, bool, bool, object]] = {
        "euler": (1, False, False, euler_step),
        "euler_cromer": (1, True, True, euler_cromer_step),
        "verlet": (2, True, True, verlet_step),
        "rk4": (4, False, False, rk4_step),
    }

    for name, (order, symplectic, conserves_h, fn) in expected_props.items():
        spec = get_integrator(name)
        assert spec.id == name
        assert spec.label
        assert spec.order == order
        assert spec.symplectic is symplectic
        assert spec.conserves_h_exactly is conserves_h
        assert spec.step is fn


def test_get_integrator_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="integrator"):
        get_integrator("leapfrog_unknown")


def test_constant_acceleration_single_step_against_kinematic_literals() -> None:
    x0: Vec2 = (1.0, 2.0)
    v0: Vec2 = (3.0, 4.0)
    dt = 0.5

    x_eu, v_eu = euler_step(x0, v0, dt, _const_gravity_accel)
    assert x_eu == pytest.approx((2.5, 4.0), rel=1e-15)
    assert v_eu == pytest.approx((3.0, -0.9), rel=1e-15)

    x_ec, v_ec = euler_cromer_step(x0, v0, dt, _const_gravity_accel)
    assert v_ec == pytest.approx((3.0, -0.9), rel=1e-15)
    assert x_ec == pytest.approx((2.5, 1.55), rel=1e-15)

    # Verlet dan RK4 eksak untuk percepatan konstan (polinomial kuadrat)
    for step_fn in (verlet_step, rk4_step):
        x_new, v_new = step_fn(x0, v0, dt, _const_gravity_accel)
        assert x_new == pytest.approx((2.5, 2.775), rel=1e-15)
        assert v_new == pytest.approx((3.0, -0.9), rel=1e-15)


def test_harmonic_oscillator_single_step_against_analytic_series() -> None:
    x0: Vec2 = (1.0, 0.0)
    v0: Vec2 = (0.0, 1.0)
    dt = 0.1

    x_eu, v_eu = euler_step(x0, v0, dt, _sho_accel)
    assert x_eu == pytest.approx((1.0, 0.1), rel=1e-15)
    assert v_eu == pytest.approx((-0.1, 1.0), rel=1e-15)

    x_ec, v_ec = euler_cromer_step(x0, v0, dt, _sho_accel)
    assert x_ec == pytest.approx((0.99, 0.1), rel=1e-15)
    assert v_ec == pytest.approx((-0.1, 1.0), rel=1e-15)

    x_vv, v_vv = verlet_step(x0, v0, dt, _sho_accel)
    assert x_vv == pytest.approx((0.995, 0.1), rel=1e-15)
    assert v_vv == pytest.approx((-0.09975, 0.995), rel=1e-15)

    # RK4 pada sistem linear cocok dengan deret Taylor orde-4 untuk (cos dt, sin dt)
    x_rk, v_rk = rk4_step(x0, v0, dt, _sho_accel)
    cos_t4 = 1.0 - (dt**2) / 2.0 + (dt**4) / 24.0
    sin_t4 = dt - (dt**3) / 6.0
    assert x_rk == pytest.approx((cos_t4, sin_t4), rel=1e-15)
    assert v_rk == pytest.approx((-sin_t4, cos_t4), rel=1e-15)


def test_verlet_step_is_time_reversible() -> None:
    x0: Vec2 = (1.5e11, -0.4e11)
    v0: Vec2 = (1.2e4, 2.8e4)
    dt = 3600.0

    def _inverse_sq(pos: Vec2) -> Vec2:
        r2 = pos[0] * pos[0] + pos[1] * pos[1]
        inv_r3 = -1.32712440018e20 / (r2 * (r2**0.5))
        return (inv_r3 * pos[0], inv_r3 * pos[1])

    x1, v1 = verlet_step(x0, v0, dt, _inverse_sq)
    x_back, v_back = verlet_step(x1, v1, -dt, _inverse_sq)
    assert x_back == pytest.approx(x0, rel=1e-15, abs=1e-4)
    assert v_back == pytest.approx(v0, rel=1e-15, abs=1e-11)


def test_all_integrators_share_uniform_step_signature_via_registry() -> None:
    x0: Vec2 = (1.0, 0.0)
    v0: Vec2 = (0.0, 1.0)
    dt = 0.05

    for spec in INTEGRATORS.values():
        x1, v1 = spec.step(x0, v0, dt, _sho_accel)
        assert len(x1) == 2 and len(v1) == 2
        assert all(isinstance(val, float) for val in (*x1, *v1))
