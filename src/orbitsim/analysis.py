"""Tahap analisis murni dari data mentah (ADR 0003) untuk menghasilkan data turunan."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from orbitsim.constants import Scenario
from orbitsim.initial_conditions import OrbitClass, make_initial_condition
from orbitsim.integrators import IntegratorName
from orbitsim.io import DERIVED_SUBDIR, RawRun, TerminationReason, list_runs, read_run
from orbitsim.kepler import analytic_states
from orbitsim.physics import (
    osculating_elements_array,
    specific_angular_momentum,
    specific_energy,
)

PARABOLIC_ENERGY_TOL: float = 1e-3
CIRCULAR_TOL: float = 1e-2

F1_FILENAME: str = "F1.csv"
F2_FILENAME: str = "F2.csv"

F1_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "orbit_class_analytic",
    "orbit_class_numeric",
    "parabolic_sensitive",
    "termination_reason",
    "r0_m",
    "R_central_m",
    "t_s",
    "x_m",
    "y_m",
    "r_m",
    "eps",
    "rel_eps_err",
    "h",
    "rel_h_err",
    "closure_err_over_r0",
    "git_commit",
)

F2_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "termination_reason",
    "r0_m",
    "a_m",
    "T_orbit_s",
    "t_s",
    "x_m",
    "y_m",
    "x_ana_m",
    "y_ana_m",
    "r_m",
    "pos_err_over_a",
    "eps",
    "rel_eps_err",
    "h",
    "rel_h_err",
    "git_commit",
)

_INTEGRATOR_ORDER: dict[IntegratorName, int] = {
    "euler": 0,
    "euler_cromer": 1,
    "verlet": 2,
    "rk4": 3,
}


@dataclass(frozen=True, slots=True)
class E1aRunSummary:
    """Ringkasan validasi untuk satu run dalam eksperimen E1a (galeri lintasan)."""

    run_id: str
    scenario: str
    k: float
    integrator: IntegratorName
    N: int
    orbit_class_analytic: OrbitClass
    orbit_class_numeric: OrbitClass
    classification_matches: bool
    parabolic_sensitive: bool
    termination_reason: TerminationReason
    closure_err_over_r0: float | None
    max_abs_rel_eps_err: float
    max_abs_rel_h_err: float
    final_eps: float


@dataclass(frozen=True, slots=True)
class E1aAnalysisResult:
    """Keluaran analisis eksperimen E1a beserta path data turunan F1.csv."""

    experiment: str
    derived_csv: Path
    runs: tuple[E1aRunSummary, ...]


@dataclass(frozen=True, slots=True)
class E1bRunSummary:
    """Ringkasan validasi untuk satu run dalam eksperimen E1b (perbandingan integrator)."""

    run_id: str
    scenario: str
    k: float
    integrator: IntegratorName
    N: int
    termination_reason: TerminationReason
    final_rel_eps_err: float
    max_abs_rel_eps_err: float
    max_abs_rel_h_err: float
    max_pos_err_over_a: float
    final_pos_err_over_a: float
    min_r_over_r0: float
    max_r_over_r0: float
    is_bound_throughout: bool
    is_radially_closed: bool


@dataclass(frozen=True, slots=True)
class E1bAnalysisResult:
    """Keluaran analisis eksperimen E1b beserta path data turunan F2.csv."""

    experiment: str
    derived_csv: Path
    runs: tuple[E1bRunSummary, ...]

    def by_integrator(self) -> dict[IntegratorName, E1bRunSummary]:
        """Petakan ringkasan E1b berdasarkan nama id integrator."""
        return {run.integrator: run for run in self.runs}


AnalysisResult = E1aAnalysisResult | E1bAnalysisResult


def _fmt_float(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.17g}"


def _fmt_bool(value: bool) -> str:
    return "true" if value else "false"


def relative_energy_error(
    eps: npt.NDArray[np.float64],
    eps0: float,
    *,
    GM: float,
    r0: float,
    orbit_class: OrbitClass,
) -> npt.NDArray[np.float64]:
    """Hitung galat energi mekanik spesifik relatif δε(t) sesuai PRD §6.2."""
    eps_arr = np.asarray(eps, dtype=np.float64)
    denom = (GM / r0) if (orbit_class == "parabolic" or eps0 == 0.0) else abs(eps0)
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError(f"Penyebut galat energi relatif harus positif berhingga, diterima {denom!r}.")
    return np.asarray((eps_arr - eps0) / denom, dtype=np.float64)


def relative_angular_momentum_error(
    h: npt.NDArray[np.float64],
    h0: float,
) -> npt.NDArray[np.float64]:
    """Hitung galat momentum sudut spesifik relatif δh(t) = (h(t) - h0) / h0."""
    if not (math.isfinite(h0) and h0 != 0.0):
        raise ValueError(
            f"Momentum sudut spesifik awal h0 harus berhingga dan bukan nol, diterima {h0!r}."
        )
    h_arr = np.asarray(h, dtype=np.float64)
    return np.asarray((h_arr - h0) / h0, dtype=np.float64)


def classify_trajectory_numeric(run: RawRun) -> tuple[OrbitClass, bool]:
    """Klasifikasikan jenis lintasan secara murni dari data mentah numerik."""
    meta = run.metadata
    eps = specific_energy(run.x, run.y, run.vx, run.vy, meta.GM)
    _, e_osc, _ = osculating_elements_array(run.x, run.y, run.vx, run.vy, meta.GM)
    r = np.hypot(run.x, run.y)

    eps_scale = meta.GM / meta.r0
    eps_final_norm = float(eps[-1]) / eps_scale
    e_mean = float(np.mean(e_osc))
    r_span_norm = float(np.max(r) - np.min(r)) / meta.r0

    if abs(eps_final_norm) < PARABOLIC_ENERGY_TOL:
        return ("parabolic", True)
    if eps_final_norm >= PARABOLIC_ENERGY_TOL:
        return ("hyperbolic", False)
    if e_mean < CIRCULAR_TOL and r_span_norm < CIRCULAR_TOL and meta.termination_reason != "collision":
        return ("circular", False)
    return ("elliptic", False)


def closure_error_at_orbit(run: RawRun) -> float | None:
    """Hitung |r(T_orbit) - r(0)| / r0 untuk orbit terikat menggunakan interpolasi Hermite."""
    meta = run.metadata
    T_orbit = meta.analytic.T_orbit
    if T_orbit is None or float(run.t[-1]) < T_orbit - 1e-9 * meta.dt_s:
        return None

    if run.t.size == 1:
        return 0.0

    if T_orbit >= float(run.t[-1]):
        idx = run.t.size - 2
    else:
        idx = int(np.searchsorted(run.t, T_orbit, side="right")) - 1
        idx = max(0, min(idx, run.t.size - 2))

    t0 = float(run.t[idx])
    t1 = float(run.t[idx + 1])
    dt_seg = t1 - t0
    if dt_seg <= 0.0:
        x_t = float(run.x[idx])
        y_t = float(run.y[idx])
    else:
        s = (T_orbit - t0) / dt_seg
        s2 = s * s
        one_minus_s = 1.0 - s
        h00 = (1.0 + 2.0 * s) * one_minus_s * one_minus_s
        h10 = s * one_minus_s * one_minus_s
        h01 = s2 * (3.0 - 2.0 * s)
        h11 = s2 * (s - 1.0)
        x_t = (
            h00 * float(run.x[idx])
            + h10 * dt_seg * float(run.vx[idx])
            + h01 * float(run.x[idx + 1])
            + h11 * dt_seg * float(run.vx[idx + 1])
        )
        y_t = (
            h00 * float(run.y[idx])
            + h10 * dt_seg * float(run.vy[idx])
            + h01 * float(run.y[idx + 1])
            + h11 * dt_seg * float(run.vy[idx + 1])
        )

    return math.hypot(x_t - float(run.x[0]), y_t - float(run.y[0])) / meta.r0


def _load_experiment_runs(data_dir: Path, experiment: str) -> list[RawRun]:
    run_dirs = list_runs(data_dir=data_dir, experiment=experiment)
    if not run_dirs:
        raise FileNotFoundError(
            f"Tidak ditemukan data mentah untuk eksperimen {experiment!r} "
            f"di {data_dir / 'runs'}."
        )
    return [read_run(run_dir) for run_dir in run_dirs]


@dataclass(frozen=True, slots=True)
class _ConservationSeries:
    r: npt.NDArray[np.float64]
    eps: npt.NDArray[np.float64]
    h: npt.NDArray[np.float64]
    rel_eps: npt.NDArray[np.float64]
    rel_h: npt.NDArray[np.float64]


def _compute_conservation_series(run: RawRun) -> _ConservationSeries:
    meta = run.metadata
    r_arr = np.hypot(run.x, run.y)
    eps_arr = specific_energy(run.x, run.y, run.vx, run.vy, meta.GM)
    h_arr = specific_angular_momentum(run.x, run.y, run.vx, run.vy)
    rel_eps = relative_energy_error(
        eps_arr,
        meta.analytic.eps0,
        GM=meta.GM,
        r0=meta.r0,
        orbit_class=meta.analytic.orbit_class,
    )
    rel_h = relative_angular_momentum_error(h_arr, meta.analytic.h0)
    return _ConservationSeries(r=r_arr, eps=eps_arr, h=h_arr, rel_eps=rel_eps, rel_h=rel_h)


def analyze_e1a(*, data_dir: Path | str = Path("data")) -> E1aAnalysisResult:
    """Analisis eksperimen E1a dari data mentah dan tulis data turunan F1.csv."""
    root = Path(data_dir)
    raw_runs = _load_experiment_runs(root, "e1a")
    raw_runs.sort(
        key=lambda r: (
            r.metadata.scenario,
            r.metadata.k,
            _INTEGRATOR_ORDER.get(r.metadata.integrator, 99),
            r.metadata.N,
        )
    )

    derived_dir = root / DERIVED_SUBDIR
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_csv = derived_dir / F1_FILENAME

    summaries: list[E1aRunSummary] = []
    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(F1_COLUMNS) + "\n")

        for run in raw_runs:
            meta = run.metadata
            series = _compute_conservation_series(run)
            orbit_num, parabolic_sensitive = classify_trajectory_numeric(run)
            closure_err = closure_error_at_orbit(run)

            closure_str = _fmt_float(closure_err)
            parabolic_str = _fmt_bool(parabolic_sensitive)
            r0_str = _fmt_float(meta.r0)
            rc_str = _fmt_float(meta.R_central)
            k_str = _fmt_float(meta.k)

            for idx in range(run.t.size):
                row = (
                    meta.run_id,
                    meta.scenario,
                    k_str,
                    meta.integrator,
                    str(meta.N),
                    meta.analytic.orbit_class,
                    orbit_num,
                    parabolic_str,
                    meta.termination_reason,
                    r0_str,
                    rc_str,
                    _fmt_float(float(run.t[idx])),
                    _fmt_float(float(run.x[idx])),
                    _fmt_float(float(run.y[idx])),
                    _fmt_float(float(series.r[idx])),
                    _fmt_float(float(series.eps[idx])),
                    _fmt_float(float(series.rel_eps[idx])),
                    _fmt_float(float(series.h[idx])),
                    _fmt_float(float(series.rel_h[idx])),
                    closure_str,
                    meta.git_commit,
                )
                fh.write(",".join(row) + "\n")

            summaries.append(
                E1aRunSummary(
                    run_id=meta.run_id,
                    scenario=meta.scenario,
                    k=meta.k,
                    integrator=meta.integrator,
                    N=meta.N,
                    orbit_class_analytic=meta.analytic.orbit_class,
                    orbit_class_numeric=orbit_num,
                    classification_matches=(orbit_num == meta.analytic.orbit_class),
                    parabolic_sensitive=parabolic_sensitive,
                    termination_reason=meta.termination_reason,
                    closure_err_over_r0=closure_err,
                    max_abs_rel_eps_err=float(np.max(np.abs(series.rel_eps))),
                    max_abs_rel_h_err=float(np.max(np.abs(series.rel_h))),
                    final_eps=float(series.eps[-1]),
                )
            )

    return E1aAnalysisResult(experiment="e1a", derived_csv=out_csv, runs=tuple(summaries))


def analyze_e1b(*, data_dir: Path | str = Path("data")) -> E1bAnalysisResult:
    """Analisis eksperimen E1b dari data mentah dan tulis data turunan F2.csv."""
    root = Path(data_dir)
    raw_runs = _load_experiment_runs(root, "e1b")
    raw_runs.sort(
        key=lambda r: (
            _INTEGRATOR_ORDER.get(r.metadata.integrator, 99),
            r.metadata.scenario,
            r.metadata.k,
            r.metadata.N,
        )
    )

    derived_dir = root / DERIVED_SUBDIR
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_csv = derived_dir / F2_FILENAME

    summaries: list[E1bRunSummary] = []
    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(F2_COLUMNS) + "\n")

        for run in raw_runs:
            meta = run.metadata
            scenario = Scenario(
                name=meta.scenario,
                GM=meta.GM,
                r0=meta.r0,
                R_central=meta.R_central,
            )
            ic = make_initial_condition(scenario, k=meta.k)
            x_ana, y_ana, _, _ = analytic_states(ic, run.t)
            series = _compute_conservation_series(run)

            a_scale = abs(ic.a) if math.isfinite(ic.a) else meta.r0
            pos_err_over_a = np.hypot(run.x - x_ana, run.y - y_ana) / a_scale

            k_str = _fmt_float(meta.k)
            r0_str = _fmt_float(meta.r0)
            a_str = _fmt_float(meta.analytic.a)
            t_orb_str = _fmt_float(meta.analytic.T_orbit)

            for idx in range(run.t.size):
                row = (
                    meta.run_id,
                    meta.scenario,
                    k_str,
                    meta.integrator,
                    str(meta.N),
                    meta.termination_reason,
                    r0_str,
                    a_str,
                    t_orb_str,
                    _fmt_float(float(run.t[idx])),
                    _fmt_float(float(run.x[idx])),
                    _fmt_float(float(run.y[idx])),
                    _fmt_float(float(x_ana[idx])),
                    _fmt_float(float(y_ana[idx])),
                    _fmt_float(float(series.r[idx])),
                    _fmt_float(float(pos_err_over_a[idx])),
                    _fmt_float(float(series.eps[idx])),
                    _fmt_float(float(series.rel_eps[idx])),
                    _fmt_float(float(series.h[idx])),
                    _fmt_float(float(series.rel_h[idx])),
                    meta.git_commit,
                )
                fh.write(",".join(row) + "\n")

            min_r_over_r0 = float(np.min(series.r) / meta.r0)
            max_r_over_r0 = float(np.max(series.r) / meta.r0)
            is_bound = meta.termination_reason == "t_end" and bool(np.all(series.eps < 0.0))
            if is_bound and ic.r_a is not None:
                rp_over_r0 = ic.r_p / meta.r0
                ra_over_r0 = ic.r_a / meta.r0
                is_radially_closed = (
                    abs(min_r_over_r0 - rp_over_r0) < 0.05
                    and abs(max_r_over_r0 - ra_over_r0) < 0.05
                )
            else:
                is_radially_closed = False

            summaries.append(
                E1bRunSummary(
                    run_id=meta.run_id,
                    scenario=meta.scenario,
                    k=meta.k,
                    integrator=meta.integrator,
                    N=meta.N,
                    termination_reason=meta.termination_reason,
                    final_rel_eps_err=float(series.rel_eps[-1]),
                    max_abs_rel_eps_err=float(np.max(np.abs(series.rel_eps))),
                    max_abs_rel_h_err=float(np.max(np.abs(series.rel_h))),
                    max_pos_err_over_a=float(np.max(pos_err_over_a)),
                    final_pos_err_over_a=float(pos_err_over_a[-1]),
                    min_r_over_r0=min_r_over_r0,
                    max_r_over_r0=max_r_over_r0,
                    is_bound_throughout=is_bound,
                    is_radially_closed=is_radially_closed,
                )
            )

    return E1bAnalysisResult(experiment="e1b", derived_csv=out_csv, runs=tuple(summaries))


def _run_e1a(data_dir: Path) -> AnalysisResult:
    return analyze_e1a(data_dir=data_dir)


def _run_e1b(data_dir: Path) -> AnalysisResult:
    return analyze_e1b(data_dir=data_dir)


_ANALYZERS: Mapping[str, Callable[[Path], AnalysisResult]] = MappingProxyType(
    {
        "e1a": _run_e1a,
        "e1b": _run_e1b,
    }
)

SUPPORTED_EXPERIMENTS: tuple[str, ...] = tuple(_ANALYZERS.keys())


def analyze_experiment(
    target: str,
    *,
    data_dir: Path | str = Path("data"),
) -> list[AnalysisResult]:
    """Jalankan analisis untuk satu eksperimen atau 'all' dari data mentah saja."""
    key = target.strip().lower()
    root = Path(data_dir)

    if key in _ANALYZERS:
        return [_ANALYZERS[key](root)]

    if key == "all":
        results = [
            analyzer(root)
            for exp_id, analyzer in _ANALYZERS.items()
            if list_runs(data_dir=root, experiment=exp_id)
        ]
        if not results:
            raise FileNotFoundError(
                f"Tidak ada data mentah eksperimen yang siap dianalisis di {root / 'runs'}."
            )
        return results

    available = ", ".join((*SUPPORTED_EXPERIMENTS, "all"))
    raise ValueError(
        f"Target eksperimen tidak dikenal: {target!r}. Pilihan tersedia: {available}."
    )


__all__ = [
    "CIRCULAR_TOL",
    "F1_COLUMNS",
    "F1_FILENAME",
    "F2_COLUMNS",
    "F2_FILENAME",
    "PARABOLIC_ENERGY_TOL",
    "SUPPORTED_EXPERIMENTS",
    "AnalysisResult",
    "E1aAnalysisResult",
    "E1aRunSummary",
    "E1bAnalysisResult",
    "E1bRunSummary",
    "analyze_e1a",
    "analyze_e1b",
    "analyze_experiment",
    "classify_trajectory_numeric",
    "closure_error_at_orbit",
    "relative_angular_momentum_error",
    "relative_energy_error",
]
