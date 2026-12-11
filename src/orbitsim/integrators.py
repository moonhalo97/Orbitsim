"""Empat integrator langkah waktu tetap dengan kontrak step(x, v, dt, accel) seragam."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from orbitsim.physics import Vec2

IntegratorName = Literal["euler", "euler_cromer", "verlet", "rk4"]
AccelFn = Callable[[Vec2], Vec2]
StepFn = Callable[[Vec2, Vec2, float, AccelFn], tuple[Vec2, Vec2]]

DEFAULT_INTEGRATOR: IntegratorName = "verlet"


@dataclass(frozen=True, slots=True)
class IntegratorSpec:
    """Spesifikasi dan fungsi langkah untuk satu integrator numerik."""

    id: IntegratorName
    label: str
    order: int
    symplectic: bool
    conserves_h_exactly: bool
    step: StepFn


def euler_step(x: Vec2, v: Vec2, dt: float, accel: AccelFn) -> tuple[Vec2, Vec2]:
    """Majukan keadaan satu langkah memakai integrator Euler eksplisit (orde 1)."""
    rx, ry = x
    vx, vy = v
    ax, ay = accel(x)
    x_new = (rx + vx * dt, ry + vy * dt)
    v_new = (vx + ax * dt, vy + ay * dt)
    return x_new, v_new


def euler_cromer_step(x: Vec2, v: Vec2, dt: float, accel: AccelFn) -> tuple[Vec2, Vec2]:
    """Majukan keadaan satu langkah memakai integrator Euler-Cromer (orde 1, simplektik)."""
    rx, ry = x
    vx, vy = v
    ax, ay = accel(x)
    vx_new = vx + ax * dt
    vy_new = vy + ay * dt
    x_new = (rx + vx_new * dt, ry + vy_new * dt)
    return x_new, (vx_new, vy_new)


def verlet_step(x: Vec2, v: Vec2, dt: float, accel: AccelFn) -> tuple[Vec2, Vec2]:
    """Majukan keadaan satu langkah memakai integrator Velocity Verlet (orde 2, simplektik)."""
    rx, ry = x
    vx, vy = v
    half_dt = 0.5 * dt
    ax, ay = accel(x)
    vx_half = vx + ax * half_dt
    vy_half = vy + ay * half_dt
    x_new = (rx + vx_half * dt, ry + vy_half * dt)
    ax_new, ay_new = accel(x_new)
    v_new = (vx_half + ax_new * half_dt, vy_half + ay_new * half_dt)
    return x_new, v_new


def rk4_step(x: Vec2, v: Vec2, dt: float, accel: AccelFn) -> tuple[Vec2, Vec2]:
    """Majukan keadaan satu langkah memakai integrator Runge-Kutta klasik orde 4 (RK4)."""
    rx, ry = x
    vx, vy = v
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    k1_ax, k1_ay = accel(x)
    k1_vx, k1_vy = vx, vy

    k2_vx = vx + k1_ax * half_dt
    k2_vy = vy + k1_ay * half_dt
    k2_ax, k2_ay = accel((rx + k1_vx * half_dt, ry + k1_vy * half_dt))

    k3_vx = vx + k2_ax * half_dt
    k3_vy = vy + k2_ay * half_dt
    k3_ax, k3_ay = accel((rx + k2_vx * half_dt, ry + k2_vy * half_dt))

    k4_vx = vx + k3_ax * dt
    k4_vy = vy + k3_ay * dt
    k4_ax, k4_ay = accel((rx + k3_vx * dt, ry + k3_vy * dt))

    x_new = (
        rx + sixth_dt * (k1_vx + 2.0 * (k2_vx + k3_vx) + k4_vx),
        ry + sixth_dt * (k1_vy + 2.0 * (k2_vy + k3_vy) + k4_vy),
    )
    v_new = (
        vx + sixth_dt * (k1_ax + 2.0 * (k2_ax + k3_ax) + k4_ax),
        vy + sixth_dt * (k1_ay + 2.0 * (k2_ay + k3_ay) + k4_ay),
    )
    return x_new, v_new


INTEGRATORS: Mapping[str, IntegratorSpec] = MappingProxyType(
    {
        "euler": IntegratorSpec(
            id="euler",
            label="Euler eksplisit",
            order=1,
            symplectic=False,
            conserves_h_exactly=False,
            step=euler_step,
        ),
        "euler_cromer": IntegratorSpec(
            id="euler_cromer",
            label="Euler–Cromer",
            order=1,
            symplectic=True,
            conserves_h_exactly=True,
            step=euler_cromer_step,
        ),
        "verlet": IntegratorSpec(
            id="verlet",
            label="Velocity Verlet",
            order=2,
            symplectic=True,
            conserves_h_exactly=True,
            step=verlet_step,
        ),
        "rk4": IntegratorSpec(
            id="rk4",
            label="RK4",
            order=4,
            symplectic=False,
            conserves_h_exactly=False,
            step=rk4_step,
        ),
    }
)


def get_integrator(name: str = DEFAULT_INTEGRATOR) -> IntegratorSpec:
    """Ambil spesifikasi integrator dari registri berdasarkan nama id-nya."""
    try:
        return INTEGRATORS[name]
    except KeyError as exc:
        available = ", ".join(INTEGRATORS.keys())
        raise ValueError(
            f"Nama integrator tidak dikenal: {name!r}. Pilihan tersedia: {available}."
        ) from exc


__all__ = [
    "DEFAULT_INTEGRATOR",
    "INTEGRATORS",
    "AccelFn",
    "IntegratorName",
    "IntegratorSpec",
    "StepFn",
    "euler_cromer_step",
    "euler_step",
    "get_integrator",
    "rk4_step",
    "verlet_step",
]
