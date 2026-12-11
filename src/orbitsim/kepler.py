"""Tolok ukur analitik Kepler mandiri (elips, hiperbola, parabola) tanpa scipy."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import overload

import numpy as np
import numpy.typing as npt

from orbitsim.initial_conditions import InitialCondition

_EPS = sys.float_info.epsilon
_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, slots=True)
class KeplerState:
    """Keadaan analitik benda uji (posisi dan kecepatan SI) pada satu waktu t."""

    x: float
    y: float
    vx: float
    vy: float


def _safeguarded_newton(
    x0: float,
    lo: float,
    hi: float,
    eval_fn: Callable[[float], tuple[float, float]],
    *,
    tol: float,
    max_iter: int,
    error_message: str,
) -> float:
    """Jalankan iterasi Newton berpagar biseksi pada selang [lo, hi]."""
    x = x0
    for _ in range(max_iter):
        f, fp = eval_fn(x)
        if f == 0.0:
            return x
        if f < 0.0:
            lo = x
        else:
            hi = x

        x_next = x - f / fp
        if x_next <= lo or x_next >= hi:
            x_next = 0.5 * (lo + hi)

        step = abs(x_next - x)
        x = x_next
        if step <= max(tol, 4.0 * _EPS) * abs(x) or (hi - lo) <= 4.0 * _EPS * abs(x):
            return x
    raise RuntimeError(error_message)


def _sin_minus_linear_small(x: float) -> float:
    """Hitung x - sin(x) secara akurat tanpa pembatalan angka untuk |x| < 0,05."""
    x2 = x * x
    return (x * x2 / 6.0) * (1.0 - (x2 / 20.0) * (1.0 - (x2 / 42.0) * (1.0 - x2 / 72.0)))


def solve_kepler_elliptic(
    M: float,
    e: float,
    *,
    tol: float = 1e-14,
    max_iter: int = 100,
) -> float:
    """Selesaikan persamaan Kepler eliptik M = E - e sin E memakai iterasi Newton."""
    if not math.isfinite(M):
        raise ValueError(f"Anomali rata-rata M harus berhingga, diterima {M!r}.")
    if not (math.isfinite(e) and 0.0 <= e < 1.0):
        raise ValueError(f"Eksentrisitas elips e harus memenuhi 0 <= e < 1, diterima {e!r}.")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"Toleransi harus bernilai positif dan berhingga, diterima {tol!r}.")

    if e == 0.0:
        return M

    wraps = round(M / _TWO_PI)
    shift = wraps * _TWO_PI
    M_local = M - shift

    # Pastikan M_local berada di [-pi, pi] setelah pengurangan kelipatan 2*pi
    if M_local > math.pi:
        wraps += 1
        shift = wraps * _TWO_PI
        M_local = M - shift
    elif M_local < -math.pi:
        wraps -= 1
        shift = wraps * _TWO_PI
        M_local = M - shift

    if M_local == 0.0:
        return shift

    sign = -1.0 if M_local < 0.0 else 1.0
    M_pos = abs(M_local)

    if M_pos == math.pi:
        return shift + sign * math.pi

    def _eval_elliptic(E_pos: float) -> tuple[float, float]:
        if abs(E_pos) < 0.05:
            f = (1.0 - e) * E_pos + e * _sin_minus_linear_small(E_pos) - M_pos
        else:
            f = E_pos - e * math.sin(E_pos) - M_pos
        sin_half = math.sin(0.5 * E_pos)
        fp = (1.0 - e) + 2.0 * e * (sin_half * sin_half)
        return f, fp

    # Tebakan awal sesuai PRD §6.1: pi bila e > 0,8, selainnya M
    E_pos = _safeguarded_newton(
        math.pi if e > 0.8 else M_pos,
        0.0,
        math.pi,
        _eval_elliptic,
        tol=tol,
        max_iter=max_iter,
        error_message=f"Iterasi Newton Kepler elips tidak konvergen untuk M={M!r}, e={e!r}.",
    )

    return shift + sign * E_pos


def _sinh_minus_linear_small(x: float) -> float:
    """Hitung sinh(x) - x secara akurat tanpa pembatalan angka untuk |x| < 0,05."""
    x2 = x * x
    return (x * x2 / 6.0) * (1.0 + (x2 / 20.0) * (1.0 + (x2 / 42.0) * (1.0 + x2 / 72.0)))


def solve_kepler_hyperbolic(
    M_h: float,
    e: float,
    *,
    tol: float = 1e-14,
    max_iter: int = 100,
) -> float:
    """Selesaikan persamaan Kepler hiperbolik M_h = e sinh H - H memakai iterasi Newton."""
    if not math.isfinite(M_h):
        raise ValueError(f"Anomali rata-rata hiperbolik M_h harus berhingga, diterima {M_h!r}.")
    if not (math.isfinite(e) and e > 1.0):
        raise ValueError(f"Eksentrisitas hiperbola e harus memenuhi e > 1, diterima {e!r}.")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"Toleransi harus bernilai positif dan berhingga, diterima {tol!r}.")

    if M_h == 0.0:
        return 0.0

    sign = -1.0 if M_h < 0.0 else 1.0
    M_pos = abs(M_h)

    # Batas atas teoretis yang dijamin tidak lebih kecil dari akar untuk M_pos > 0
    upper = min(math.asinh(M_pos / (e - 1.0)), math.cbrt(6.0 * M_pos / e))
    H0 = min(upper, math.log(2.0 * M_pos / e + 1.8)) if M_pos >= 1.0 else upper

    def _eval_hyperbolic(H_pos: float) -> tuple[float, float]:
        if abs(H_pos) < 0.05:
            f = (e - 1.0) * H_pos + e * _sinh_minus_linear_small(H_pos) - M_pos
        else:
            f = e * math.sinh(H_pos) - H_pos - M_pos
        sinh_half = math.sinh(0.5 * H_pos)
        fp = (e - 1.0) + 2.0 * e * (sinh_half * sinh_half)
        return f, fp

    H_pos = _safeguarded_newton(
        H0,
        0.0,
        upper,
        _eval_hyperbolic,
        tol=tol,
        max_iter=max_iter,
        error_message=(
            f"Iterasi Newton Kepler hiperbola tidak konvergen untuk M_h={M_h!r}, e={e!r}."
        ),
    )

    return sign * H_pos


def solve_barker(t: float, p: float, GM: float) -> float:
    """Selesaikan persamaan Barker secara tertutup (Cardano) untuk D = tan(nu/2)."""
    if not math.isfinite(t):
        raise ValueError(f"Waktu t harus berhingga, diterima {t!r}.")
    if not (math.isfinite(p) and p > 0.0):
        raise ValueError(f"Parameter semi-latus rektum p harus positif, diterima {p!r}.")
    if not (math.isfinite(GM) and GM > 0.0):
        raise ValueError(f"Parameter gravitasi GM harus positif, diterima {GM!r}.")

    if t == 0.0:
        return 0.0

    B = 3.0 * t * (math.sqrt(GM / p) / p)
    abs_b = abs(B)
    W = math.cbrt(abs_b + math.hypot(abs_b, 1.0))
    W2 = W * W
    D_pos = (2.0 * abs_b) / (W2 + 1.0 + 1.0 / W2)
    return math.copysign(D_pos, B)


def analytic_state(ic: InitialCondition, t: float) -> KeplerState:
    """Hitung posisi dan kecepatan tolok ukur analitik pada waktu t (s)."""
    t_val = float(t)
    if not math.isfinite(t_val):
        raise ValueError(f"Waktu t harus berhingga, diterima {t!r}.")

    GM = ic.scenario.GM

    if ic.orbit_class == "parabolic":
        p = ic.p
        D = solve_barker(t_val, p, GM)
        d2 = D * D
        denom = 1.0 + d2
        x = 0.5 * p * (1.0 - d2)
        y = p * D
        scale = 2.0 * math.sqrt(GM / p) / denom
        vx = -scale * D
        vy = scale
        return KeplerState(x=x, y=y, vx=vx, vy=vy)

    if ic.orbit_class == "hyperbolic":
        a_abs = -ic.a
        n = math.sqrt(GM / a_abs) / a_abs
        H = solve_kepler_hyperbolic(n * t_val, ic.e)
        sinh_half = math.sinh(0.5 * H)
        sinh_half_sq = sinh_half * sinh_half
        x = ic.r_p - 2.0 * a_abs * sinh_half_sq
        y = math.sqrt(a_abs * ic.p) * math.sinh(H)
        r = ic.r_p + 2.0 * a_abs * ic.e * sinh_half_sq
        vx = -math.sqrt(GM * a_abs) * math.sinh(H) / r
        vy = math.sqrt(GM * ic.p) * math.cosh(H) / r
        return KeplerState(x=x, y=y, vx=vx, vy=vy)

    # Lingkaran atau elips
    a = ic.a
    n = math.sqrt(GM / a) / a
    M = ic.omega + n * t_val
    E = solve_kepler_elliptic(M, ic.e)
    sin_half = math.sin(0.5 * E)
    sin_half_sq = sin_half * sin_half
    xi = ic.r_p - 2.0 * a * sin_half_sq
    eta = math.sqrt(a * ic.p) * math.sin(E)
    r = ic.r_p + 2.0 * a * ic.e * sin_half_sq
    v_xi = -math.sqrt(GM * a) * math.sin(E) / r
    v_eta = math.sqrt(GM * ic.p) * math.cos(E) / r

    if ic.omega == 0.0:
        return KeplerState(x=xi, y=eta, vx=v_xi, vy=v_eta)

    cos_w = math.cos(ic.omega)
    sin_w = math.sin(ic.omega)
    return KeplerState(
        x=cos_w * xi - sin_w * eta,
        y=sin_w * xi + cos_w * eta,
        vx=cos_w * v_xi - sin_w * v_eta,
        vy=sin_w * v_xi + cos_w * v_eta,
    )


def analytic_states(
    ic: InitialCondition,
    t: npt.ArrayLike,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Hitung array (x, y, vx, vy) tolok ukur analitik untuk deretan waktu t."""
    t_arr = np.asarray(t, dtype=np.float64)
    shape = t_arr.shape
    flat_t = t_arr.ravel()
    n_pts = flat_t.size

    xs = np.empty(n_pts, dtype=np.float64)
    ys = np.empty(n_pts, dtype=np.float64)
    vxs = np.empty(n_pts, dtype=np.float64)
    vys = np.empty(n_pts, dtype=np.float64)

    for idx in range(n_pts):
        state = analytic_state(ic, float(flat_t[idx]))
        xs[idx] = state.x
        ys[idx] = state.y
        vxs[idx] = state.vx
        vys[idx] = state.vy

    return (
        xs.reshape(shape),
        ys.reshape(shape),
        vxs.reshape(shape),
        vys.reshape(shape),
    )


@overload
def conic_radius(ic: InitialCondition, theta: float) -> float: ...


@overload
def conic_radius(
    ic: InitialCondition, theta: npt.NDArray[np.float64] | Sequence[float]
) -> npt.NDArray[np.float64]: ...


def conic_radius(
    ic: InitialCondition,
    theta: float | npt.NDArray[np.float64] | Sequence[float],
) -> float | npt.NDArray[np.float64]:
    """Hitung jarak radial analitik r(theta) = p / (1 + e cos(theta - omega))."""
    if isinstance(theta, (int, float, np.floating)):
        theta_val = float(theta)
        if not math.isfinite(theta_val):
            raise ValueError(f"Sudut theta harus berhingga, diterima {theta!r}.")
        denom = 1.0 + ic.e * math.cos(theta_val - ic.omega)
        if denom <= 0.0:
            raise ValueError(
                f"Sudut theta={theta_val!r} berada pada atau di luar asimtot lintasan lepas."
            )
        return ic.p / denom

    theta_arr = np.asarray(theta, dtype=np.float64)
    if not bool(np.all(np.isfinite(theta_arr))):
        raise ValueError("Semua nilai sudut theta harus berhingga.")
    denom_arr = 1.0 + ic.e * np.cos(theta_arr - ic.omega)
    if bool(np.any(denom_arr <= 0.0)):
        raise ValueError("Terdapat sudut theta pada atau di luar asimtot lintasan lepas.")
    return np.asarray(ic.p / denom_arr, dtype=np.float64)


__all__ = [
    "KeplerState",
    "analytic_state",
    "analytic_states",
    "conic_radius",
    "solve_barker",
    "solve_kepler_elliptic",
    "solve_kepler_hyperbolic",
]
