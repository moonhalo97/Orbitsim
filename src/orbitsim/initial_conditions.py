"""Konversi kondisi awal berbasis rasio kecepatan k, klasifikasi, dan besaran analitik."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from orbitsim.constants import Scenario, get_scenario

ORBIT_CLASS_TOL: float = 1e-12
OrbitClass = Literal["circular", "elliptic", "parabolic", "hyperbolic"]


def _validate_positive_finite(name: str, value: float) -> float:
    val = float(value)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} harus bernilai positif dan berhingga, diterima {value!r}.")
    return val


def k_to_v0(k: float, scenario: Scenario) -> float:
    """Konversi rasio kecepatan k menjadi kelajuan awal v0 (m/s)."""
    k_val = _validate_positive_finite("k", k)
    return k_val * scenario.v_circular


def v0_to_k(v0: float, scenario: Scenario) -> float:
    """Konversi kelajuan awal v0 (m/s) menjadi rasio kecepatan k."""
    v0_val = _validate_positive_finite("v0", v0)
    return v0_val / scenario.v_circular


def classify_orbit(k: float) -> OrbitClass:
    """Klasifikasikan jenis lintasan berdasarkan rasio kecepatan k."""
    k_val = _validate_positive_finite("k", k)
    if abs(k_val - 1.0) < ORBIT_CLASS_TOL:
        return "circular"
    k2 = k_val * k_val
    if abs(k2 - 2.0) < ORBIT_CLASS_TOL:
        return "parabolic"
    if k2 < 2.0:
        return "elliptic"
    return "hyperbolic"


def collision_k_threshold(scenario: Scenario) -> float:
    """Batas bawah rasio kecepatan k sebelum terjadi tumbukan (r_p < R_central)."""
    return math.sqrt(2.0 * scenario.R_central / (scenario.r0 + scenario.R_central))


def escape_k_threshold(r_max_factor: float) -> float:
    """Ambang lepas teoretis kriteria r_maks/r0: k*_ana = sqrt(2 f / (f + 1))."""
    if isinstance(r_max_factor, bool):
        raise TypeError(
            f"r_max_factor harus berupa angka > 1.0, bukan bool ({r_max_factor!r})."
        )
    factor = float(r_max_factor)
    if not (math.isfinite(factor) and factor > 1.0):
        raise ValueError(f"r_max_factor harus bernilai berhingga > 1.0, diterima {r_max_factor!r}.")
    return math.sqrt((2.0 * factor) / (factor + 1.0))


@dataclass(frozen=True, slots=True)
class InitialCondition:
    """Kondisi awal di apsis beserta besaran analitik awal untuk satu run."""

    scenario: Scenario
    k: float
    v0: float
    x0: float
    y0: float
    vx0: float
    vy0: float
    eps0: float
    h0: float
    e: float
    p: float
    a: float
    r_p: float
    r_a: float | None
    T_orbit: float | None
    T_ref: float
    omega: float
    orbit_class: OrbitClass
    collides_analytically: bool


def make_initial_condition(
    scenario: Scenario | str,
    *,
    k: float | None = None,
    v0: float | None = None,
) -> InitialCondition:
    """Bangun kondisi awal di (r0, 0) dengan kecepatan tegak lurus (0, k * v_lingkar)."""
    resolved = get_scenario(scenario) if isinstance(scenario, str) else scenario

    if (k is None) == (v0 is None):
        raise ValueError("Tentukan tepat satu antara parameter 'k' atau 'v0'.")

    if k is not None:
        k_val = float(k)
        v0_val = k_to_v0(k_val, resolved)
    else:
        assert v0 is not None
        v0_val = float(v0)
        k_val = v0_to_k(v0_val, resolved)

    GM = resolved.GM
    r0 = resolved.r0
    h0 = k_val * math.sqrt(GM * r0)
    orbit_class = classify_orbit(k_val)

    if orbit_class == "parabolic":
        eps0 = 0.0
        e = 1.0
        p = 2.0 * r0
        a = math.inf
        r_p = r0
        r_a: float | None = None
        T_orbit: float | None = None
        omega = 0.0
    else:
        k2 = k_val * k_val
        eps0 = (0.5 * k2 - 1.0) * GM / r0
        e = abs(k2 - 1.0)
        p = k2 * r0
        a = r0 / (2.0 - k2)
        if orbit_class == "hyperbolic":
            r_p = r0
            r_a = None
            T_orbit = None
            omega = 0.0
        else:
            r_other = r0 * k2 / (2.0 - k2)
            if k_val < 1.0:
                r_p = r_other
                r_a = r0
                omega = math.pi
            else:
                r_p = r0
                r_a = r_other
                omega = 0.0
            T_orbit = 2.0 * math.pi * math.sqrt((a**3) / GM)

    return InitialCondition(
        scenario=resolved,
        k=k_val,
        v0=v0_val,
        x0=r0,
        y0=0.0,
        vx0=0.0,
        vy0=v0_val,
        eps0=eps0,
        h0=h0,
        e=e,
        p=p,
        a=a,
        r_p=r_p,
        r_a=r_a,
        T_orbit=T_orbit,
        T_ref=resolved.T_ref,
        omega=omega,
        orbit_class=orbit_class,
        collides_analytically=r_p < resolved.R_central,
    )


__all__ = [
    "ORBIT_CLASS_TOL",
    "InitialCondition",
    "OrbitClass",
    "classify_orbit",
    "collision_k_threshold",
    "escape_k_threshold",
    "k_to_v0",
    "make_initial_condition",
    "v0_to_k",
]
