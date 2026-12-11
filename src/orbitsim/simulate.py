"""Mesin simulasi in-memory langkah waktu tetap beserta kondisi berhenti dan stride."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from orbitsim.initial_conditions import InitialCondition
from orbitsim.integrators import DEFAULT_INTEGRATOR, IntegratorName, get_integrator
from orbitsim.physics import Vec2, make_gravity_accel

TerminationReason = Literal["t_end", "escaped", "collision", "apocenter_reached"]

DEFAULT_R_MAX_FACTOR: float = 50.0
DEFAULT_MAX_OUTPUT_POINTS: int = 5000


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Hasil lengkap satu run simulasi orbit dalam memori (satuan SI, float64)."""

    initial_condition: InitialCondition
    integrator: IntegratorName
    N: int
    dt_s: float
    t_end_s: float
    r_max: float
    n_steps: int
    output_stride: int
    termination_reason: TerminationReason
    t_stop_s: float
    t: npt.NDArray[np.float64]
    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    vx: npt.NDArray[np.float64]
    vy: npt.NDArray[np.float64]


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} harus berupa bilangan bulat >= 1, diterima {value!r}.")
    return value


def _validate_positive_float(name: str, value: float) -> float:
    val = float(value)
    if isinstance(value, bool) or not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} harus bernilai positif dan berhingga, diterima {value!r}.")
    return val


def _resolve_t_end(
    ic: InitialCondition,
    *,
    t_end_s: float | None,
    orbits: float | None,
    ref_periods: float | None,
) -> float:
    provided = (t_end_s is not None) + (orbits is not None) + (ref_periods is not None)
    if provided != 1:
        raise ValueError(
            "Tentukan tepat satu antara parameter 't_end_s', 'orbits', atau 'ref_periods'."
        )

    if t_end_s is not None:
        return _validate_positive_float("t_end_s", t_end_s)

    if orbits is not None:
        n_orbits = _validate_positive_float("orbits", orbits)
        if ic.T_orbit is None:
            raise ValueError(
                "Parameter 'orbits' hanya berlaku untuk orbit terikat (lingkaran atau elips), "
                f"bukan lintasan {ic.orbit_class!r}."
            )
        return n_orbits * ic.T_orbit

    assert ref_periods is not None
    n_ref = _validate_positive_float("ref_periods", ref_periods)
    return n_ref * ic.T_ref


def _resolve_r_max(
    ic: InitialCondition,
    *,
    r_max: float | None,
    r_max_factor: float | None,
) -> float:
    if r_max is not None and r_max_factor is not None:
        raise ValueError("Tentukan paling banyak satu antara 'r_max' atau 'r_max_factor'.")

    r0 = ic.scenario.r0
    if r_max is not None:
        r_max_val = _validate_positive_float("r_max", r_max)
        if r_max_val <= r0:
            raise ValueError(
                f"Jarak batas lepas r_max ({r_max_val}) harus lebih besar daripada r0 ({r0})."
            )
        return r_max_val

    if r_max_factor is not None:
        factor_val = _validate_positive_float("r_max_factor", r_max_factor)
        if factor_val <= 1.0:
            raise ValueError(f"r_max_factor harus lebih besar daripada 1.0, diterima {factor_val}.")
        return factor_val * r0

    return DEFAULT_R_MAX_FACTOR * r0


def simulate(
    ic: InitialCondition,
    *,
    N: int,
    integrator: str = DEFAULT_INTEGRATOR,
    t_end_s: float | None = None,
    orbits: float | None = None,
    ref_periods: float | None = None,
    r_max: float | None = None,
    r_max_factor: float | None = None,
    output_stride: int | None = None,
    stop_at_apocenter: bool = False,
) -> SimulationResult:
    """Jalankan satu run simulasi orbit langkah tetap dalam memori."""
    n_per_ref = _validate_positive_int("N", N)
    spec = get_integrator(integrator)
    t_end_resolved = _resolve_t_end(
        ic,
        t_end_s=t_end_s,
        orbits=orbits,
        ref_periods=ref_periods,
    )
    r_max_resolved = _resolve_r_max(ic, r_max=r_max, r_max_factor=r_max_factor)

    dt = ic.T_ref / n_per_ref
    t_tol = max(1e-12 * dt, 16.0 * sys.float_info.epsilon * t_end_resolved)
    n_steps_planned = max(1, math.ceil((t_end_resolved - t_tol) / dt))

    if output_stride is not None:
        stride = _validate_positive_int("output_stride", output_stride)
    else:
        stride = max(1, math.ceil(n_steps_planned / (DEFAULT_MAX_OUTPUT_POINTS - 1)))

    accel = make_gravity_accel(ic.scenario.GM)
    step_fn = spec.step
    r_central = ic.scenario.R_central
    hypot = math.hypot
    isfinite = math.isfinite

    pos: Vec2 = (ic.x0, ic.y0)
    vel: Vec2 = (ic.vx0, ic.vy0)

    ts: list[float] = [0.0]
    xs: list[float] = [ic.x0]
    ys: list[float] = [ic.y0]
    vxs: list[float] = [ic.vx0]
    vys: list[float] = [ic.vy0]

    had_positive_vr = False
    termination_reason: TerminationReason = "t_end"
    n_steps_actual = n_steps_planned

    for step in range(1, n_steps_planned + 1):
        pos, vel = step_fn(pos, vel, dt, accel)
        rx, ry = pos
        vx, vy = vel
        if not (isfinite(rx) and isfinite(ry) and isfinite(vx) and isfinite(vy)):
            raise RuntimeError(
                f"Keadaan simulasi menjadi non-berhingga pada langkah {step} "
                f"(integrator={spec.id}, N={n_per_ref})."
            )

        r = hypot(rx, ry)
        stop_reason: TerminationReason | None = None
        if r < r_central:
            stop_reason = "collision"
        elif r > r_max_resolved:
            stop_reason = "escaped"
        elif stop_at_apocenter:
            rv = rx * vx + ry * vy
            if rv > 0.0:
                had_positive_vr = True
            elif had_positive_vr and rv < 0.0:
                stop_reason = "apocenter_reached"

        if stop_reason is None and step == n_steps_planned:
            stop_reason = "t_end"

        if step % stride == 0 or stop_reason is not None:
            ts.append(step * dt)
            xs.append(rx)
            ys.append(ry)
            vxs.append(vx)
            vys.append(vy)

        if stop_reason is not None:
            termination_reason = stop_reason
            n_steps_actual = step
            break

    return SimulationResult(
        initial_condition=ic,
        integrator=spec.id,
        N=n_per_ref,
        dt_s=dt,
        t_end_s=t_end_resolved,
        r_max=r_max_resolved,
        n_steps=n_steps_actual,
        output_stride=stride,
        termination_reason=termination_reason,
        t_stop_s=n_steps_actual * dt,
        t=np.asarray(ts, dtype=np.float64),
        x=np.asarray(xs, dtype=np.float64),
        y=np.asarray(ys, dtype=np.float64),
        vx=np.asarray(vxs, dtype=np.float64),
        vy=np.asarray(vys, dtype=np.float64),
    )


__all__ = [
    "DEFAULT_MAX_OUTPUT_POINTS",
    "DEFAULT_R_MAX_FACTOR",
    "SimulationResult",
    "TerminationReason",
    "simulate",
]
