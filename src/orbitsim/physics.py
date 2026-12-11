"""Fisika gaya sentral 2D, besaran kekal, dan elemen oskulasi (SI, float64)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import overload

import numpy as np
import numpy.typing as npt

Vec2 = tuple[float, float]


@dataclass(frozen=True, slots=True)
class OsculatingElements:
    """Elemen oskulasi sesaat (a, e, p) dari keadaan posisi dan kecepatan."""

    a: float
    e: float
    p: float


def _validate_gm(GM: float) -> float:
    gm_val = float(GM)
    if not (math.isfinite(gm_val) and gm_val > 0.0):
        raise ValueError(f"Parameter gravitasi GM harus positif dan berhingga, diterima {GM!r}.")
    return gm_val


def _validate_finite_scalar(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} harus berhingga, diterima {value!r}.")
    return val


def _validate_state_scalars(
    x: float,
    y: float,
    vx: float,
    vy: float,
) -> tuple[float, float, float, float]:
    return (
        _validate_finite_scalar("x", x),
        _validate_finite_scalar("y", y),
        _validate_finite_scalar("vx", vx),
        _validate_finite_scalar("vy", vy),
    )


def _as_validated_state_arrays(
    x: npt.NDArray[np.float64] | Sequence[float] | float,
    y: npt.NDArray[np.float64] | Sequence[float] | float,
    vx: npt.NDArray[np.float64] | Sequence[float] | float,
    vy: npt.NDArray[np.float64] | Sequence[float] | float,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    vx_arr = np.asarray(vx, dtype=np.float64)
    vy_arr = np.asarray(vy, dtype=np.float64)

    shapes = {x_arr.shape, y_arr.shape, vx_arr.shape, vy_arr.shape}
    if len(shapes) != 1:
        raise ValueError(
            "Bentuk array (x, y, vx, vy) harus sama: "
            f"{x_arr.shape}, {y_arr.shape}, {vx_arr.shape}, {vy_arr.shape}."
        )

    for label, arr in (("x", x_arr), ("y", y_arr), ("vx", vx_arr), ("vy", vy_arr)):
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Semua komponen {label} harus berhingga.")

    return x_arr, y_arr, vx_arr, vy_arr


def central_acceleration(position: Vec2, GM: float) -> Vec2:
    """Hitung vektor percepatan gravitasi benda pusat a(r) = -GM r / |r|^3."""
    gm_val = _validate_gm(GM)
    rx = _validate_finite_scalar("x", position[0])
    ry = _validate_finite_scalar("y", position[1])
    r = math.hypot(rx, ry)
    if r == 0.0:
        raise ValueError("Jarak benda uji ke benda pusat tidak boleh nol (r = 0).")
    neg_gm_over_r3 = -gm_val / (r * r * r)
    return (neg_gm_over_r3 * rx, neg_gm_over_r3 * ry)


def make_gravity_accel(GM: float) -> Callable[[Vec2], Vec2]:
    """Buat fungsi percepatan cepat berbasis skalar float untuk loop integrasi."""
    neg_gm = -_validate_gm(GM)
    hypot = math.hypot

    def _accel(pos: Vec2) -> Vec2:
        rx, ry = pos
        r = hypot(rx, ry)
        if r == 0.0:
            raise ValueError("Jarak benda uji ke benda pusat tidak boleh nol (r = 0).")
        neg_gm_over_r3 = neg_gm / (r * r * r)
        return (neg_gm_over_r3 * rx, neg_gm_over_r3 * ry)

    return _accel


@overload
def specific_energy(
    x: float,
    y: float,
    vx: float,
    vy: float,
    GM: float,
) -> float: ...


@overload
def specific_energy(
    x: npt.NDArray[np.float64] | Sequence[float],
    y: npt.NDArray[np.float64] | Sequence[float],
    vx: npt.NDArray[np.float64] | Sequence[float],
    vy: npt.NDArray[np.float64] | Sequence[float],
    GM: float,
) -> npt.NDArray[np.float64]: ...


def specific_energy(
    x: float | npt.NDArray[np.float64] | Sequence[float],
    y: float | npt.NDArray[np.float64] | Sequence[float],
    vx: float | npt.NDArray[np.float64] | Sequence[float],
    vy: float | npt.NDArray[np.float64] | Sequence[float],
    GM: float,
) -> float | npt.NDArray[np.float64]:
    """Hitung energi mekanik spesifik epsilon = v^2 / 2 - GM / r."""
    gm_val = _validate_gm(GM)

    if (
        isinstance(x, (int, float, np.floating))
        and isinstance(y, (int, float, np.floating))
        and isinstance(vx, (int, float, np.floating))
        and isinstance(vy, (int, float, np.floating))
    ):
        rx, ry, vx_val, vy_val = _validate_state_scalars(
            float(x), float(y), float(vx), float(vy)
        )
        r = math.hypot(rx, ry)
        if r == 0.0:
            raise ValueError("Jarak benda uji ke benda pusat tidak boleh nol (r = 0).")
        return 0.5 * (vx_val * vx_val + vy_val * vy_val) - gm_val / r

    x_arr, y_arr, vx_arr, vy_arr = _as_validated_state_arrays(x, y, vx, vy)
    r_arr = np.hypot(x_arr, y_arr)
    if bool(np.any(r_arr <= 0.0)):
        raise ValueError("Semua jarak benda uji ke benda pusat harus positif (r > 0).")
    return np.asarray(
        0.5 * (vx_arr * vx_arr + vy_arr * vy_arr) - gm_val / r_arr,
        dtype=np.float64,
    )


@overload
def specific_angular_momentum(
    x: float,
    y: float,
    vx: float,
    vy: float,
) -> float: ...


@overload
def specific_angular_momentum(
    x: npt.NDArray[np.float64] | Sequence[float],
    y: npt.NDArray[np.float64] | Sequence[float],
    vx: npt.NDArray[np.float64] | Sequence[float],
    vy: npt.NDArray[np.float64] | Sequence[float],
) -> npt.NDArray[np.float64]: ...


def specific_angular_momentum(
    x: float | npt.NDArray[np.float64] | Sequence[float],
    y: float | npt.NDArray[np.float64] | Sequence[float],
    vx: float | npt.NDArray[np.float64] | Sequence[float],
    vy: float | npt.NDArray[np.float64] | Sequence[float],
) -> float | npt.NDArray[np.float64]:
    """Hitung momentum sudut spesifik h = x * vy - y * vx."""
    if (
        isinstance(x, (int, float, np.floating))
        and isinstance(y, (int, float, np.floating))
        and isinstance(vx, (int, float, np.floating))
        and isinstance(vy, (int, float, np.floating))
    ):
        rx, ry, vx_val, vy_val = _validate_state_scalars(
            float(x), float(y), float(vx), float(vy)
        )
        return rx * vy_val - ry * vx_val

    x_arr, y_arr, vx_arr, vy_arr = _as_validated_state_arrays(x, y, vx, vy)
    return np.asarray(x_arr * vy_arr - y_arr * vx_arr, dtype=np.float64)


def osculating_elements(
    x: float,
    y: float,
    vx: float,
    vy: float,
    GM: float,
) -> OsculatingElements:
    """Hitung elemen oskulasi sesaat (a, e, p) untuk satu keadaan benda uji."""
    gm_val = _validate_gm(GM)
    rx, ry, vx_val, vy_val = _validate_state_scalars(x, y, vx, vy)

    r = math.hypot(rx, ry)
    if r == 0.0:
        raise ValueError("Jarak benda uji ke benda pusat tidak boleh nol (r = 0).")

    eps = 0.5 * (vx_val * vx_val + vy_val * vy_val) - gm_val / r
    h = rx * vy_val - ry * vx_val
    p = (h * h) / gm_val

    # Pakai vektor Laplace-Runge-Lenz agar bebas galat akar negatif dan presisi tinggi di e ~ 0
    ex = (vy_val * h) / gm_val - rx / r
    ey = -(vx_val * h) / gm_val - ry / r
    e = math.hypot(ex, ey)
    a = math.inf if eps == 0.0 else -gm_val / (2.0 * eps)

    return OsculatingElements(a=a, e=e, p=p)


def osculating_elements_array(
    x: npt.NDArray[np.float64] | Sequence[float],
    y: npt.NDArray[np.float64] | Sequence[float],
    vx: npt.NDArray[np.float64] | Sequence[float],
    vy: npt.NDArray[np.float64] | Sequence[float],
    GM: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Hitung array elemen oskulasi sesaat (a, e, p) sepanjang lintasan."""
    gm_val = _validate_gm(GM)
    x_arr, y_arr, vx_arr, vy_arr = _as_validated_state_arrays(x, y, vx, vy)
    r_arr = np.hypot(x_arr, y_arr)
    if bool(np.any(r_arr <= 0.0)):
        raise ValueError("Semua jarak benda uji ke benda pusat harus positif (r > 0).")

    eps = 0.5 * (vx_arr * vx_arr + vy_arr * vy_arr) - gm_val / r_arr
    h = x_arr * vy_arr - y_arr * vx_arr
    p = (h * h) / gm_val

    ex = (vy_arr * h) / gm_val - x_arr / r_arr
    ey = -(vx_arr * h) / gm_val - y_arr / r_arr
    e = np.hypot(ex, ey)

    with np.errstate(divide="ignore"):
        a = np.where(eps == 0.0, np.inf, -gm_val / (2.0 * eps))

    return (
        np.asarray(a, dtype=np.float64),
        np.asarray(e, dtype=np.float64),
        np.asarray(p, dtype=np.float64),
    )


__all__ = [
    "OsculatingElements",
    "Vec2",
    "central_acceleration",
    "make_gravity_accel",
    "osculating_elements",
    "osculating_elements_array",
    "specific_angular_momentum",
    "specific_energy",
]
