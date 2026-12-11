"""Tahap analisis murni dari data mentah (ADR 0003) untuk menghasilkan data turunan."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Literal, NamedTuple, TextIO, cast

import numpy as np
import numpy.typing as npt

from orbitsim import __version__
from orbitsim.constants import Scenario
from orbitsim.initial_conditions import (
    InitialCondition,
    OrbitClass,
    escape_k_threshold,
    make_initial_condition,
)
from orbitsim.integrators import INTEGRATORS, IntegratorName, get_integrator
from orbitsim.io import (
    DERIVED_SUBDIR,
    METADATA_FILENAME,
    RawRun,
    RunMetadata,
    SearchKind,
    TerminationReason,
    format_k_token,
    get_git_provenance,
    list_runs,
    read_run,
    read_search_results,
    search_results_path,
)
from orbitsim.kepler import analytic_states, conic_radius
from orbitsim.physics import (
    osculating_elements_array,
    specific_angular_momentum,
    specific_energy,
)

PARABOLIC_ENERGY_TOL: float = 1e-3
CIRCULAR_TOL: float = 1e-2
E2B_CONIC_TARGET: float = 1e-3
E2B_OSCULATING_TARGET: float = 1e-3
E3A_RESIDUAL_TARGET: float = 1e-3
CONVERGENCE_UPPER_ERR_LIMIT: float = 1e-1
CONVERGENCE_ROUND_OFF_FLOOR: float = 1e-11
CONVERGENCE_MIN_POINTS: int = 3
CONVERGENCE_ORDER_TOL: float = 0.15
KEPLER2_SECTOR_COUNT: int = 12
_E2B_SOURCE_EXPERIMENTS: tuple[str, ...] = ("e2b", "e1a", "e3a")

F1_FILENAME: str = "F1.csv"
F2_FILENAME: str = "F2.csv"
F3_FILENAME: str = "F3.csv"
F4_FILENAME: str = "F4.csv"
F5_FILENAME: str = "F5.csv"
F6_FILENAME: str = "F6.csv"
F7_FILENAME: str = "F7.csv"
F8_FILENAME: str = "F8.csv"
F9_FILENAME: str = "F9.csv"
F10_FILENAME: str = "F10.csv"
SUMMARY_JSON_FILENAME: str = "summary.json"
SUMMARY_MD_FILENAME: str = "summary.md"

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

F3_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "termination_reason",
    "T_orbit_s",
    "t_stop_s",
    "escaped_at_s",
    "escaped_at_orbits",
    "annotation",
    "t_s",
    "t_orbits",
    "eps",
    "rel_eps_err",
    "abs_rel_eps_err",
    "h",
    "rel_h_err",
    "abs_rel_h_err",
    "max_abs_rel_eps_err",
    "max_abs_rel_h_err",
    "first_10_orbits_max_abs_rel_eps_err",
    "last_10_orbits_max_abs_rel_eps_err",
    "abs_rel_eps_drift_slope_per_orbit",
    "git_commit",
)

F4_COLUMNS: tuple[str, ...] = (
    "run_id",
    "source_experiment",
    "scenario",
    "k",
    "integrator",
    "N",
    "orbit_class",
    "r0_m",
    "p_m",
    "e_analytic",
    "a_analytic_m",
    "omega_rad",
    "t_s",
    "t_orbits",
    "theta_rad",
    "r_m",
    "r_conic_m",
    "conic_residual_over_p",
    "conic_residual_osc_omega_over_p",
    "e_osc",
    "a_osc_m",
    "max_abs_conic_residual_over_p",
    "max_abs_conic_residual_osc_omega_over_p",
    "mean_e_osc",
    "abs_mean_e_osc_err",
    "rel_mean_e_osc_err",
    "mean_a_osc_m",
    "rel_mean_a_osc_err",
    "apsidal_precession_rad",
    "meets_target_conic",
    "meets_target_osculating",
    "calibration_note",
    "git_commit",
)

F5_COLUMNS: tuple[str, ...] = (
    "row_type",
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "T_orbit_s",
    "h0_half_m2_s",
    "t_start_s",
    "t_end_s",
    "t_mid_s",
    "t_mid_orbits",
    "x_start_m",
    "y_start_m",
    "x_end_m",
    "y_end_m",
    "dA_dt_m2_s",
    "rel_dA_dt_err",
    "abs_rel_dA_dt_err",
    "max_abs_rel_dA_dt_err",
    "sector_id",
    "sector_area_m2",
    "sector_area_analytic_m2",
    "sector_area_rel_err",
    "git_commit",
)

F6_COLUMNS: tuple[str, ...] = (
    "scenario",
    "k",
    "integrator",
    "N_low",
    "N_high",
    "run_id_low",
    "run_id_high",
    "a_analytic_m",
    "a_measured_m",
    "a_measured_low_m",
    "u_a_m",
    "T_analytic_s",
    "T_measured_s",
    "T_measured_low_s",
    "u_T_s",
    "log10_a",
    "log10_T",
    "n_crossings_high",
    "slope",
    "sigma_slope",
    "intercept",
    "sigma_intercept",
    "b_fixed_slope",
    "sigma_b_fixed_slope",
    "GM_ref",
    "GM_measured",
    "sigma_GM",
    "GM_rel_err",
    "git_commit",
)

F7_COLUMNS: tuple[str, ...] = (
    "row_type",
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "orbit_class",
    "termination_reason",
    "r0_m",
    "GM",
    "e_analytic",
    "e_sim",
    "e_residual",
    "e_rel_err",
    "inv_a_analytic_m_inv",
    "inv_a_sim_m_inv",
    "inv_a_residual_m_inv",
    "inv_a_rel_err",
    "rp_analytic_m",
    "rp_sim_m",
    "rp_residual_m",
    "rp_rel_err",
    "ra_analytic_m",
    "ra_sim_m",
    "ra_residual_m",
    "ra_rel_err",
    "T_analytic_s",
    "T_sim_s",
    "T_residual_s",
    "T_rel_err",
    "eps_analytic_J_kg",
    "eps_sim_J_kg",
    "eps_residual_J_kg",
    "eps_rel_err",
    "max_abs_rel_residual",
    "meets_target",
    "calibration_note",
    "git_commit",
)

F8_COLUMNS: tuple[str, ...] = (
    "row_type",
    "sub_experiment",
    "kind",
    "scenario",
    "integrator",
    "N",
    "r_max_factor",
    "r_max_m",
    "tol",
    "k_true",
    "k_analytic",
    "k_num",
    "criteria_bias",
    "abs_criteria_bias",
    "numerical_error",
    "abs_numerical_error",
    "total_error",
    "abs_total_error",
    "u_richardson",
    "richardson_pair_N",
    "bracket_width",
    "objective_value",
    "k_found_termination",
    "n_iterations",
    "n_evaluations",
    "run_id",
    "git_commit",
)

F9_COLUMNS: tuple[str, ...] = (
    "experiment",
    "orbit_type",
    "run_id",
    "scenario",
    "k",
    "integrator",
    "expected_order",
    "N",
    "dt_s",
    "dt_over_T_ref",
    "t_end_s",
    "t_stop_s",
    "termination_reason",
    "a_abs_m",
    "e_glob",
    "log10_dt_s",
    "log10_e_glob",
    "max_pos_err_over_a",
    "max_abs_rel_eps_err",
    "included_in_fit",
    "exclusion_reason",
    "fit_status",
    "n_points_total",
    "n_points_used",
    "n_points_excluded",
    "p_observed",
    "sigma_p",
    "fit_intercept",
    "sigma_intercept",
    "within_order_tol",
    "p_max_pos",
    "sigma_p_max_pos",
    "calibration_note",
    "git_commit",
)

F10_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "termination_reason",
    "a_m",
    "T_orbit_s",
    "t_stop_s",
    "escaped_at_s",
    "escaped_at_orbits",
    "annotation",
    "t_s",
    "t_orbits",
    "x_m",
    "y_m",
    "x_ana_m",
    "y_ana_m",
    "pos_err_over_a",
    "max_pos_err_over_a",
    "final_pos_err_over_a",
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

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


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

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


@dataclass(frozen=True, slots=True)
class E2aRunSummary:
    """Ringkasan validasi kekekalan jangka panjang untuk satu run E2a."""

    run_id: str
    scenario: str
    k: float
    integrator: IntegratorName
    N: int
    termination_reason: TerminationReason
    t_stop_s: float
    escaped_at_s: float | None
    escaped_at_orbits: float | None
    annotation: str
    max_abs_rel_eps_err: float
    max_abs_rel_h_err: float
    first_10_orbits_max_abs_rel_eps_err: float | None
    last_10_orbits_max_abs_rel_eps_err: float | None
    abs_rel_eps_drift_slope_per_s: float | None
    abs_rel_eps_drift_slope_per_orbit: float | None
    max_pos_err_over_a: float
    final_pos_err_over_a: float


@dataclass(frozen=True, slots=True)
class E2aAnalysisResult:
    """Keluaran analisis eksperimen E2a beserta path data turunan F3.csv dan F10.csv."""

    experiment: str
    derived_csv: Path
    position_error_csv: Path
    runs: tuple[E2aRunSummary, ...]

    def by_integrator(self) -> dict[IntegratorName, E2aRunSummary]:
        """Petakan ringkasan E2a berdasarkan nama id integrator."""
        return {run.integrator: run for run in self.runs}

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv, self.position_error_csv)


@dataclass(frozen=True, slots=True)
class E2bRunSummary:
    """Ringkasan validasi Hukum Kepler I (bentuk konik dan elemen oskulasi) untuk satu run."""

    run_id: str
    source_experiment: str
    scenario: str
    k: float
    integrator: IntegratorName
    N: int
    orbit_class: OrbitClass
    p_analytic_m: float
    e_analytic: float
    a_analytic_m: float
    max_abs_conic_residual_over_p: float
    max_abs_conic_residual_osc_omega_over_p: float
    mean_e_osc: float
    abs_mean_e_osc_err: float
    rel_mean_e_osc_err: float | None
    mean_a_osc_m: float
    rel_mean_a_osc_err: float
    apsidal_precession_rad: float | None
    meets_target_conic: bool
    meets_target_osculating: bool
    calibration_note: str


@dataclass(frozen=True, slots=True)
class E2bAnalysisResult:
    """Keluaran analisis eksperimen E2b beserta path data turunan F4.csv."""

    experiment: str
    derived_csv: Path
    runs: tuple[E2bRunSummary, ...]

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


@dataclass(frozen=True, slots=True)
class E2cRunSummary:
    """Ringkasan validasi Hukum Kepler II (kecepatan sektor) untuk satu run E2c."""

    run_id: str
    scenario: str
    k: float
    integrator: IntegratorName
    N: int
    h0_half_m2_s: float
    max_abs_rel_dA_dt_err: float
    mean_dA_dt_m2_s: float
    n_intervals: int


@dataclass(frozen=True, slots=True)
class E2cSectorSummary:
    """Ringkasan luas satu juring sama-waktu (selang T_orbit / 12) pada E2c."""

    sector_id: int
    t_start_s: float
    t_end_s: float
    x_start_m: float
    y_start_m: float
    x_end_m: float
    y_end_m: float
    sector_area_m2: float
    sector_area_analytic_m2: float
    sector_area_rel_err: float


@dataclass(frozen=True, slots=True)
class E2cAnalysisResult:
    """Keluaran analisis eksperimen E2c beserta path data turunan F5.csv."""

    experiment: str
    derived_csv: Path
    runs: tuple[E2cRunSummary, ...]
    sectors: tuple[E2cSectorSummary, ...]

    def by_integrator(self) -> dict[IntegratorName, E2cRunSummary]:
        """Petakan ringkasan E2c berdasarkan nama id integrator."""
        return {run.integrator: run for run in self.runs}

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


@dataclass(frozen=True, slots=True)
class E2dOrbitPoint:
    """Satu titik (a, T) terukur beserta ketidakpastian Richardson pada E2d."""

    scenario: str
    k: float
    integrator: IntegratorName
    N_low: int
    N_high: int
    run_id_low: str
    run_id_high: str
    a_analytic_m: float
    a_measured_m: float
    a_measured_low_m: float
    u_a_m: float
    T_analytic_s: float
    T_measured_s: float
    T_measured_low_s: float
    u_T_s: float
    log10_a: float
    log10_T: float
    n_crossings_high: int
    git_commit: str


@dataclass(frozen=True, slots=True)
class E2dScenarioSummary:
    """Hasil regresi Hukum Kepler III dan pengukuran GM untuk satu skenario."""

    scenario: str
    GM_ref: float
    n_points: int
    slope: float
    sigma_slope: float
    intercept: float
    sigma_intercept: float
    b_fixed_slope: float
    sigma_b_fixed_slope: float
    GM_measured: float
    sigma_GM: float
    GM_rel_err: float
    slope_within_3sigma: bool


@dataclass(frozen=True, slots=True)
class E2dAnalysisResult:
    """Keluaran analisis eksperimen E2d beserta path data turunan F6.csv."""

    experiment: str
    derived_csv: Path
    points: tuple[E2dOrbitPoint, ...]
    scenarios: tuple[E2dScenarioSummary, ...]

    def by_scenario(self) -> dict[str, E2dScenarioSummary]:
        """Petakan ringkasan regresi E2d berdasarkan nama skenario."""
        return {scen.scenario: scen for scen in self.scenarios}

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


@dataclass(frozen=True, slots=True)
class E3aRunSummary:
    """Ringkasan teori vs simulasi dan residual untuk satu run sapuan k (E3a)."""

    run_id: str
    scenario: str
    k: float
    integrator: IntegratorName
    N: int
    orbit_class: OrbitClass
    termination_reason: TerminationReason
    e_analytic: float
    e_sim: float
    e_residual: float
    e_rel_err: float | None
    inv_a_analytic_m_inv: float
    inv_a_sim_m_inv: float
    inv_a_residual_m_inv: float
    inv_a_rel_err: float
    rp_analytic_m: float
    rp_sim_m: float
    rp_residual_m: float
    rp_rel_err: float
    ra_analytic_m: float | None
    ra_sim_m: float | None
    ra_residual_m: float | None
    ra_rel_err: float | None
    T_analytic_s: float | None
    T_sim_s: float | None
    T_residual_s: float | None
    T_rel_err: float | None
    eps_analytic_J_kg: float
    eps_sim_J_kg: float
    eps_residual_J_kg: float
    eps_rel_err: float
    max_abs_rel_residual: float
    meets_target: bool
    calibration_note: str


@dataclass(frozen=True, slots=True)
class E3aAnalysisResult:
    """Keluaran analisis eksperimen E3a beserta path data turunan F7.csv."""

    experiment: str
    derived_csv: Path
    runs: tuple[E3aRunSummary, ...]
    eps_changes_sign_at_sqrt2: bool

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


@dataclass(frozen=True, slots=True)
class E3bSearchSummary:
    """Ringkasan pencarian E3b beserta pemisahan bias kriteria dan galat numerik."""

    sub_experiment: str
    kind: SearchKind
    scenario: str
    integrator: IntegratorName
    N: int
    r_max_factor: float
    r_max_m: float
    tol: float
    k_true: float
    k_analytic: float
    k_num: float
    criteria_bias: float
    abs_criteria_bias: float
    numerical_error: float
    abs_numerical_error: float
    total_error: float
    abs_total_error: float
    u_richardson: float | None
    richardson_pair_N: int | None
    bracket_width: float
    objective_value: float | None
    k_found_termination: TerminationReason
    n_iterations: int
    n_evaluations: int
    run_id: str


@dataclass(frozen=True, slots=True)
class E3bAnalysisResult:
    """Keluaran analisis eksperimen E3b beserta path data turunan F8.csv."""

    experiment: str
    derived_csv: Path
    summaries: tuple[E3bSearchSummary, ...]

    def by_sub_experiment(self) -> dict[str, tuple[E3bSearchSummary, ...]]:
        """Kelompokkan ringkasan E3b berdasarkan ID sub-eksperimen (e3b_1, e3b_2, e3b_3)."""
        grouped: dict[str, list[E3bSearchSummary]] = {}
        for item in self.summaries:
            grouped.setdefault(item.sub_experiment, []).append(item)
        return {k: tuple(v) for k, v in grouped.items()}

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


ConvergenceExclusionReason = Literal[
    "",
    "early_termination",
    "non_asymptotic",
    "round_off_floor",
]
ConvergenceStatus = Literal["ok", "tidak cukup"]


@dataclass(frozen=True, slots=True)
class ConvergencePointFilter:
    """Status penyertaan atau pengecualian satu titik (dt, e_glob) pada regresi orde."""

    dt_s: float
    e_glob: float
    termination_reason: TerminationReason
    included_in_fit: bool
    exclusion_reason: ConvergenceExclusionReason


@dataclass(frozen=True, slots=True)
class ConvergenceFitResult:
    """Hasil regresi orde teramati p beserta catatan pengecualian titik otomatis."""

    status: ConvergenceStatus
    expected_order: int | None
    n_total: int
    n_used: int
    n_excluded: int
    p: float | None
    sigma_p: float | None
    intercept: float | None
    sigma_intercept: float | None
    within_order_tol: bool | None
    points: tuple[ConvergencePointFilter, ...]


@dataclass(frozen=True, slots=True)
class ConvergencePoint:
    """Satu titik uji konvergensi (experiment, integrator, N) untuk data turunan F9."""

    experiment: str
    orbit_type: OrbitClass
    run_id: str
    scenario: str
    k: float
    integrator: IntegratorName
    expected_order: int
    N: int
    dt_s: float
    dt_over_T_ref: float
    t_end_s: float
    t_stop_s: float
    termination_reason: TerminationReason
    a_abs_m: float
    e_glob: float
    log10_dt_s: float
    log10_e_glob: float | None
    max_pos_err_over_a: float
    max_abs_rel_eps_err: float
    included_in_fit: bool
    exclusion_reason: ConvergenceExclusionReason
    git_commit: str


@dataclass(frozen=True, slots=True)
class ConvergenceIntegratorSummary:
    """Ringkasan regresi orde teramati p untuk satu (experiment, integrator) di F9."""

    experiment: str
    orbit_type: OrbitClass
    scenario: str
    k: float
    integrator: IntegratorName
    expected_order: int
    fit_status: ConvergenceStatus
    n_points_total: int
    n_points_used: int
    n_points_excluded: int
    p_observed: float | None
    sigma_p: float | None
    fit_intercept: float | None
    sigma_intercept: float | None
    within_order_tol: bool | None
    p_max_pos: float | None
    sigma_p_max_pos: float | None
    calibration_note: str
    points: tuple[ConvergencePoint, ...]


@dataclass(frozen=True, slots=True)
class ConvergenceAnalysisResult:
    """Keluaran analisis uji konvergensi E3c atau E3d beserta path data turunan F9.csv."""

    experiment: str
    derived_csv: Path
    points: tuple[ConvergencePoint, ...]
    integrators: tuple[ConvergenceIntegratorSummary, ...]

    def by_integrator(self) -> dict[IntegratorName, ConvergenceIntegratorSummary]:
        """Petakan ringkasan regresi konvergensi berdasarkan nama id integrator."""
        return {item.integrator: item for item in self.integrators}

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas data turunan yang dihasilkan."""
        return (self.derived_csv,)


@dataclass(frozen=True, slots=True)
class SummaryAnalysisResult:
    """Keluaran ringkasan terpadu (summary.json dan summary.md) dari data turunan E1-E3."""

    experiment: str
    summary_json: Path
    summary_md: Path
    payload: Mapping[str, object]

    @property
    def derived_files(self) -> tuple[Path, ...]:
        """Daftar berkas ringkasan yang dihasilkan."""
        return (self.summary_json, self.summary_md)


AnalysisResult = (
    E1aAnalysisResult
    | E1bAnalysisResult
    | E2aAnalysisResult
    | E2bAnalysisResult
    | E2cAnalysisResult
    | E2dAnalysisResult
    | E3aAnalysisResult
    | E3bAnalysisResult
    | ConvergenceAnalysisResult
    | SummaryAnalysisResult
)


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


def _make_ic_from_meta(meta: RunMetadata) -> InitialCondition:
    scenario = Scenario(
        name=meta.scenario,
        GM=meta.GM,
        r0=meta.r0,
        R_central=meta.R_central,
    )
    return make_initial_condition(scenario, k=meta.k)


def _compute_position_error_over_a(
    run: RawRun,
    ic: InitialCondition,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    x_ana, y_ana, _, _ = analytic_states(ic, run.t)
    a_scale = abs(ic.a) if math.isfinite(ic.a) else run.metadata.r0
    pos_err_over_a = np.asarray(
        np.hypot(run.x - x_ana, run.y - y_ana) / a_scale,
        dtype=np.float64,
    )
    return x_ana, y_ana, pos_err_over_a


def _escape_annotation(meta: RunMetadata) -> tuple[float | None, float | None, str]:
    if meta.termination_reason != "escaped":
        return (None, None, "")
    t_orb = meta.analytic.T_orbit
    if t_orb is not None and t_orb > 0.0:
        t_stop_orbits = meta.t_stop_s / t_orb
        return (meta.t_stop_s, t_stop_orbits, f"lepas pada t = {t_stop_orbits:.2f} T_orbit")
    return (meta.t_stop_s, None, f"lepas pada t = {meta.t_stop_s:.3g} s")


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
            ic = _make_ic_from_meta(meta)
            x_ana, y_ana, pos_err_over_a = _compute_position_error_over_a(run, ic)
            series = _compute_conservation_series(run)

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


def analyze_e2a(*, data_dir: Path | str = Path("data")) -> E2aAnalysisResult:
    """Analisis kekekalan jangka panjang E2a dari data mentah dan tulis F3.csv + F10.csv."""
    root = Path(data_dir)
    raw_runs = _load_experiment_runs(root, "e2a")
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
    f3_csv = derived_dir / F3_FILENAME
    f10_csv = derived_dir / F10_FILENAME

    summaries: list[E2aRunSummary] = []
    with (
        f3_csv.open("w", encoding="utf-8", newline="\n") as fh_f3,
        f10_csv.open("w", encoding="utf-8", newline="\n") as fh_f10,
    ):
        fh_f3.write(",".join(F3_COLUMNS) + "\n")
        fh_f10.write(",".join(F10_COLUMNS) + "\n")

        for run in raw_runs:
            meta = run.metadata
            ic = _make_ic_from_meta(meta)
            series = _compute_conservation_series(run)
            abs_rel_eps = np.abs(series.rel_eps)
            abs_rel_h = np.abs(series.rel_h)
            x_ana, y_ana, pos_err_over_a = _compute_position_error_over_a(run, ic)

            escaped_at_s, escaped_at_orbits, annotation = _escape_annotation(meta)
            max_abs_rel_eps = float(np.max(abs_rel_eps))
            max_abs_rel_h = float(np.max(abs_rel_h))
            max_pos_err = float(np.max(pos_err_over_a))
            final_pos_err = float(pos_err_over_a[-1])

            t_orb = meta.analytic.T_orbit
            t_orbits_arr: npt.NDArray[np.float64] | None = None
            first_10: float | None = None
            last_10: float | None = None
            slope_per_orbit: float | None = None
            slope_per_s: float | None = None

            if t_orb is not None and t_orb > 0.0:
                t_orbits_arr = run.t / t_orb
                window = min(10.0 * t_orb, 0.5 * meta.t_end_s)
                first_mask = run.t <= window + 1e-9 * meta.dt_s
                last_mask = run.t >= meta.t_end_s - window - 1e-9 * meta.dt_s
                if bool(np.any(first_mask)):
                    first_10 = float(np.max(abs_rel_eps[first_mask]))
                if bool(np.any(last_mask)):
                    last_10 = float(np.max(abs_rel_eps[last_mask]))
                if run.t.size >= 2:
                    coeffs = np.polyfit(t_orbits_arr, abs_rel_eps, 1)
                    slope_orb_val = float(coeffs[0])
                    slope_per_orbit = slope_orb_val
                    slope_per_s = slope_orb_val / t_orb
            elif run.t.size >= 2:
                slope_per_s = float(np.polyfit(run.t, abs_rel_eps, 1)[0])

            k_str = _fmt_float(meta.k)
            a_str = _fmt_float(meta.analytic.a)
            t_orb_str = _fmt_float(t_orb)
            t_stop_str = _fmt_float(meta.t_stop_s)
            esc_s_str = _fmt_float(escaped_at_s)
            esc_orb_str = _fmt_float(escaped_at_orbits)
            max_eps_str = _fmt_float(max_abs_rel_eps)
            max_h_str = _fmt_float(max_abs_rel_h)
            first_10_str = _fmt_float(first_10)
            last_10_str = _fmt_float(last_10)
            slope_orb_str = _fmt_float(slope_per_orbit)
            max_pos_str = _fmt_float(max_pos_err)
            final_pos_str = _fmt_float(final_pos_err)

            for idx in range(run.t.size):
                t_str = _fmt_float(float(run.t[idx]))
                t_orb_pt_str = "" if t_orbits_arr is None else _fmt_float(float(t_orbits_arr[idx]))

                f3_row = (
                    meta.run_id,
                    meta.scenario,
                    k_str,
                    meta.integrator,
                    str(meta.N),
                    meta.termination_reason,
                    t_orb_str,
                    t_stop_str,
                    esc_s_str,
                    esc_orb_str,
                    annotation,
                    t_str,
                    t_orb_pt_str,
                    _fmt_float(float(series.eps[idx])),
                    _fmt_float(float(series.rel_eps[idx])),
                    _fmt_float(float(abs_rel_eps[idx])),
                    _fmt_float(float(series.h[idx])),
                    _fmt_float(float(series.rel_h[idx])),
                    _fmt_float(float(abs_rel_h[idx])),
                    max_eps_str,
                    max_h_str,
                    first_10_str,
                    last_10_str,
                    slope_orb_str,
                    meta.git_commit,
                )
                fh_f3.write(",".join(f3_row) + "\n")

                f10_row = (
                    meta.run_id,
                    meta.scenario,
                    k_str,
                    meta.integrator,
                    str(meta.N),
                    meta.termination_reason,
                    a_str,
                    t_orb_str,
                    t_stop_str,
                    esc_s_str,
                    esc_orb_str,
                    annotation,
                    t_str,
                    t_orb_pt_str,
                    _fmt_float(float(run.x[idx])),
                    _fmt_float(float(run.y[idx])),
                    _fmt_float(float(x_ana[idx])),
                    _fmt_float(float(y_ana[idx])),
                    _fmt_float(float(pos_err_over_a[idx])),
                    max_pos_str,
                    final_pos_str,
                    meta.git_commit,
                )
                fh_f10.write(",".join(f10_row) + "\n")

            summaries.append(
                E2aRunSummary(
                    run_id=meta.run_id,
                    scenario=meta.scenario,
                    k=meta.k,
                    integrator=meta.integrator,
                    N=meta.N,
                    termination_reason=meta.termination_reason,
                    t_stop_s=meta.t_stop_s,
                    escaped_at_s=escaped_at_s,
                    escaped_at_orbits=escaped_at_orbits,
                    annotation=annotation,
                    max_abs_rel_eps_err=max_abs_rel_eps,
                    max_abs_rel_h_err=max_abs_rel_h,
                    first_10_orbits_max_abs_rel_eps_err=first_10,
                    last_10_orbits_max_abs_rel_eps_err=last_10,
                    abs_rel_eps_drift_slope_per_s=slope_per_s,
                    abs_rel_eps_drift_slope_per_orbit=slope_per_orbit,
                    max_pos_err_over_a=max_pos_err,
                    final_pos_err_over_a=final_pos_err,
                )
            )

    return E2aAnalysisResult(
        experiment="e2a",
        derived_csv=f3_csv,
        position_error_csv=f10_csv,
        runs=tuple(summaries),
    )


def _is_bound_noncollision_orbit(orbit_class: object, termination_reason: object) -> bool:
    return orbit_class in {"circular", "elliptic"} and termination_reason != "collision"


def _select_e2b_runs(root: Path) -> list[RawRun]:
    seen: set[tuple[str, str, IntegratorName, int]] = set()
    selected: list[RawRun] = []

    for exp_id in _E2B_SOURCE_EXPERIMENTS:
        for run_dir in list_runs(data_dir=root, experiment=exp_id):
            run = read_run(run_dir)
            meta = run.metadata
            if not _is_bound_noncollision_orbit(
                meta.analytic.orbit_class, meta.termination_reason
            ):
                continue
            dedup_key = (meta.scenario, format_k_token(meta.k), meta.integrator, meta.N)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            selected.append(run)

    if not selected:
        joined = ", ".join(_E2B_SOURCE_EXPERIMENTS)
        raise FileNotFoundError(
            f"Tidak ditemukan data mentah orbit terikat non-tumbukan untuk E2b "
            f"(sumber: {joined}) di {root / 'runs'}."
        )

    selected.sort(
        key=lambda r: (
            r.metadata.scenario,
            r.metadata.k,
            _INTEGRATOR_ORDER.get(r.metadata.integrator, 99),
            r.metadata.N,
        )
    )
    return selected


def analyze_e2b(*, data_dir: Path | str = Path("data")) -> E2bAnalysisResult:
    """Analisis Hukum Kepler I (E2b) pada orbit terikat dan tulis F4.csv."""
    root = Path(data_dir)
    raw_runs = _select_e2b_runs(root)

    derived_dir = root / DERIVED_SUBDIR
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_csv = derived_dir / F4_FILENAME

    summaries: list[E2bRunSummary] = []
    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(F4_COLUMNS) + "\n")

        for run in raw_runs:
            meta = run.metadata
            ic = _make_ic_from_meta(meta)
            r_arr = np.hypot(run.x, run.y)
            theta_arr = np.arctan2(run.y, run.x)
            r_conic = conic_radius(ic, theta_arr)
            conic_res = (r_arr - r_conic) / ic.p

            a_osc, e_osc, _ = osculating_elements_array(
                run.x, run.y, run.vx, run.vy, meta.GM
            )

            apsidal_precession_rad: float | None
            if ic.e > 0.0:
                h_arr = specific_angular_momentum(run.x, run.y, run.vx, run.vy)
                ex_arr = (run.vy * h_arr) / meta.GM - run.x / r_arr
                ey_arr = -(run.vx * h_arr) / meta.GM - run.y / r_arr
                omega_osc = np.arctan2(ey_arr, ex_arr)
                omega_unwrapped = np.unwrap(omega_osc)
                apsidal_precession_rad = float(omega_unwrapped[-1] - omega_unwrapped[0])
                r_conic_osc = ic.p / (1.0 + ic.e * np.cos(theta_arr - omega_osc))
                conic_res_osc = (r_arr - r_conic_osc) / ic.p
            else:
                apsidal_precession_rad = None
                conic_res_osc = conic_res

            max_abs_conic = float(np.max(np.abs(conic_res)))
            max_abs_conic_osc = float(np.max(np.abs(conic_res_osc)))
            mean_e_osc = float(np.mean(e_osc))
            abs_mean_e_err = abs(mean_e_osc - ic.e)
            rel_mean_e_err = None if ic.e == 0.0 else abs_mean_e_err / ic.e
            mean_a_osc = float(np.mean(a_osc))
            rel_mean_a_err = abs(mean_a_osc - ic.a) / abs(ic.a)

            meets_conic = max_abs_conic < E2B_CONIC_TARGET
            e_ok = (
                abs_mean_e_err < E2B_OSCULATING_TARGET
                if rel_mean_e_err is None
                else rel_mean_e_err < E2B_OSCULATING_TARGET
            )
            meets_osculating = e_ok and (rel_mean_a_err < E2B_OSCULATING_TARGET)

            if not meets_conic:
                if meets_osculating and max_abs_conic_osc < E2B_CONIC_TARGET:
                    calibration_note = (
                        "presesi apsis numerik pada perisentrum kecil; bentuk konik oskulasi < 1e-3"
                    )
                else:
                    calibration_note = "deviasi bentuk konik/oskulasi melampaui target 1e-3"
            elif not meets_osculating:
                calibration_note = "deviasi elemen oskulasi melampaui target 1e-3"
            else:
                calibration_note = ""

            t_orb = meta.analytic.T_orbit
            t_orbits_arr = None if (t_orb is None or t_orb <= 0.0) else run.t / t_orb

            k_str = _fmt_float(meta.k)
            r0_str = _fmt_float(meta.r0)
            p_str = _fmt_float(ic.p)
            e_ana_str = _fmt_float(ic.e)
            a_ana_str = _fmt_float(ic.a)
            omega_str = _fmt_float(ic.omega)
            max_conic_str = _fmt_float(max_abs_conic)
            max_conic_osc_str = _fmt_float(max_abs_conic_osc)
            mean_e_str = _fmt_float(mean_e_osc)
            abs_e_err_str = _fmt_float(abs_mean_e_err)
            rel_e_err_str = _fmt_float(rel_mean_e_err)
            mean_a_str = _fmt_float(mean_a_osc)
            rel_a_err_str = _fmt_float(rel_mean_a_err)
            prec_str = _fmt_float(apsidal_precession_rad)
            meets_conic_str = _fmt_bool(meets_conic)
            meets_osc_str = _fmt_bool(meets_osculating)

            for idx in range(run.t.size):
                t_orb_pt_str = "" if t_orbits_arr is None else _fmt_float(float(t_orbits_arr[idx]))
                row = (
                    meta.run_id,
                    meta.experiment,
                    meta.scenario,
                    k_str,
                    meta.integrator,
                    str(meta.N),
                    meta.analytic.orbit_class,
                    r0_str,
                    p_str,
                    e_ana_str,
                    a_ana_str,
                    omega_str,
                    _fmt_float(float(run.t[idx])),
                    t_orb_pt_str,
                    _fmt_float(float(theta_arr[idx])),
                    _fmt_float(float(r_arr[idx])),
                    _fmt_float(float(r_conic[idx])),
                    _fmt_float(float(conic_res[idx])),
                    _fmt_float(float(conic_res_osc[idx])),
                    _fmt_float(float(e_osc[idx])),
                    _fmt_float(float(a_osc[idx])),
                    max_conic_str,
                    max_conic_osc_str,
                    mean_e_str,
                    abs_e_err_str,
                    rel_e_err_str,
                    mean_a_str,
                    rel_a_err_str,
                    prec_str,
                    meets_conic_str,
                    meets_osc_str,
                    calibration_note,
                    meta.git_commit,
                )
                fh.write(",".join(row) + "\n")

            summaries.append(
                E2bRunSummary(
                    run_id=meta.run_id,
                    source_experiment=meta.experiment,
                    scenario=meta.scenario,
                    k=meta.k,
                    integrator=meta.integrator,
                    N=meta.N,
                    orbit_class=meta.analytic.orbit_class,
                    p_analytic_m=ic.p,
                    e_analytic=ic.e,
                    a_analytic_m=ic.a,
                    max_abs_conic_residual_over_p=max_abs_conic,
                    max_abs_conic_residual_osc_omega_over_p=max_abs_conic_osc,
                    mean_e_osc=mean_e_osc,
                    abs_mean_e_osc_err=abs_mean_e_err,
                    rel_mean_e_osc_err=rel_mean_e_err,
                    mean_a_osc_m=mean_a_osc,
                    rel_mean_a_osc_err=rel_mean_a_err,
                    apsidal_precession_rad=apsidal_precession_rad,
                    meets_target_conic=meets_conic,
                    meets_target_osculating=meets_osculating,
                    calibration_note=calibration_note,
                )
            )

    return E2bAnalysisResult(experiment="e2b", derived_csv=out_csv, runs=tuple(summaries))


def _validate_unit_stride_run(run: RawRun) -> None:
    meta = run.metadata
    if meta.output_stride != 1:
        raise ValueError(
            f"Analisis Kepler II (E2c) mewajibkan output_stride = 1, "
            f"diterima output_stride={meta.output_stride} pada run {meta.run_id!r}."
        )
    expected_rows = meta.n_steps + 1
    if run.t.size < 2 or run.t.size != expected_rows:
        raise ValueError(
            f"Data mentah E2c wajib menyimpan setiap langkah (output_stride = 1): "
            f"jumlah baris {run.t.size} != {expected_rows} pada run {meta.run_id!r}."
        )
    if not bool(np.allclose(np.diff(run.t), meta.dt_s, rtol=1e-9, atol=0.0)):
        raise ValueError(
            f"Selang waktu pada trajectory.csv tidak seragam terhadap dt_s (stride != 1) "
            f"pada run {meta.run_id!r}."
        )


def _swept_sector_areas(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    return np.asarray(0.5 * np.abs(x[:-1] * y[1:] - x[1:] * y[:-1]), dtype=np.float64)


def compute_sector_velocities(
    run: RawRun,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Hitung kecepatan sektor dA/dt tiap langkah waktu dari data mentah dengan stride = 1."""
    _validate_unit_stride_run(run)
    meta = run.metadata
    h0_half = 0.5 * meta.analytic.h0
    if not (math.isfinite(h0_half) and h0_half > 0.0):
        raise ValueError(f"Nilai acuan h0/2 harus positif berhingga, diterima {h0_half!r}.")

    areas = _swept_sector_areas(run.x, run.y)
    # Bagi dengan meta.dt_s (bukan np.diff(run.t)) agar bebas pembatalan angka di t besar
    dA_dt = np.asarray(areas / meta.dt_s, dtype=np.float64)
    t_mid = np.asarray(0.5 * (run.t[:-1] + run.t[1:]), dtype=np.float64)
    rel_err = np.asarray((dA_dt - h0_half) / h0_half, dtype=np.float64)
    return t_mid, dA_dt, rel_err


def _interp_xy_linear(run: RawRun, t_query: float) -> tuple[float, float]:
    if t_query <= float(run.t[0]):
        return (float(run.x[0]), float(run.y[0]))
    if t_query >= float(run.t[-1]):
        return (float(run.x[-1]), float(run.y[-1]))

    idx = int(np.searchsorted(run.t, t_query, side="right")) - 1
    idx = max(0, min(idx, run.t.size - 2))
    dt_seg = float(run.t[idx + 1] - run.t[idx])
    frac = 0.0 if dt_seg <= 0.0 else (t_query - float(run.t[idx])) / dt_seg
    x_q = float(run.x[idx]) + frac * float(run.x[idx + 1] - run.x[idx])
    y_q = float(run.y[idx]) + frac * float(run.y[idx + 1] - run.y[idx])
    return (x_q, y_q)


def compute_equal_time_sectors(
    run: RawRun,
    *,
    n_sectors: int = KEPLER2_SECTOR_COUNT,
) -> tuple[E2cSectorSummary, ...]:
    """Hitung luas n_sectors juring ber-selang T_orbit / n_sectors untuk Hukum Kepler II."""
    if isinstance(n_sectors, bool) or n_sectors < 1:
        raise ValueError(f"n_sectors harus bilangan bulat >= 1, diterima {n_sectors!r}.")

    _validate_unit_stride_run(run)
    meta = run.metadata
    T_orbit = meta.analytic.T_orbit
    if T_orbit is None or not (math.isfinite(T_orbit) and T_orbit > 0.0):
        raise ValueError(
            f"Perhitungan juring E2c memerlukan T_orbit terikat yang valid pada {meta.run_id!r}."
        )
    if float(run.t[-1]) < T_orbit - 1e-6 * meta.dt_s:
        raise ValueError(
            f"Lintasan {meta.run_id!r} berhenti di t={float(run.t[-1])} s sebelum 1 T_orbit ({T_orbit} s)."
        )

    dt_sector = T_orbit / n_sectors
    area_analytic = 0.5 * meta.analytic.h0 * dt_sector
    t_end_max = float(run.t[-1])

    sectors: list[E2cSectorSummary] = []
    for j in range(n_sectors):
        t_a = j * dt_sector
        t_b = min((j + 1) * dt_sector, t_end_max)
        p_a = _interp_xy_linear(run, t_a)
        p_b = _interp_xy_linear(run, t_b)

        idx_start = int(np.searchsorted(run.t, t_a, side="right"))
        idx_end = int(np.searchsorted(run.t, t_b, side="left"))
        pts_x = [p_a[0], *(float(run.x[idx]) for idx in range(idx_start, idx_end)), p_b[0]]
        pts_y = [p_a[1], *(float(run.y[idx]) for idx in range(idx_start, idx_end)), p_b[1]]
        area = float(
            np.sum(
                _swept_sector_areas(
                    np.asarray(pts_x, dtype=np.float64),
                    np.asarray(pts_y, dtype=np.float64),
                )
            )
        )

        rel_err = (area - area_analytic) / area_analytic
        sectors.append(
            E2cSectorSummary(
                sector_id=j + 1,
                t_start_s=t_a,
                t_end_s=t_b,
                x_start_m=p_a[0],
                y_start_m=p_a[1],
                x_end_m=p_b[0],
                y_end_m=p_b[1],
                sector_area_m2=area,
                sector_area_analytic_m2=area_analytic,
                sector_area_rel_err=rel_err,
            )
        )

    return tuple(sectors)


def analyze_e2c(*, data_dir: Path | str = Path("data")) -> E2cAnalysisResult:
    """Analisis Hukum Kepler II (E2c, wajib stride = 1) dan tulis data turunan F5.csv."""
    root = Path(data_dir)
    raw_runs = _load_experiment_runs(root, "e2c")
    raw_runs.sort(
        key=lambda r: (
            _INTEGRATOR_ORDER.get(r.metadata.integrator, 99),
            r.metadata.scenario,
            r.metadata.k,
            r.metadata.N,
        )
    )

    ref_run = next((r for r in raw_runs if r.metadata.integrator == "verlet"), raw_runs[0])
    sectors = compute_equal_time_sectors(ref_run, n_sectors=KEPLER2_SECTOR_COUNT)

    derived_dir = root / DERIVED_SUBDIR
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_csv = derived_dir / F5_FILENAME

    summaries: list[E2cRunSummary] = []
    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(F5_COLUMNS) + "\n")

        for run in raw_runs:
            meta = run.metadata
            t_mid, dA_dt, rel_err = compute_sector_velocities(run)
            abs_rel_err = np.abs(rel_err)
            max_abs_rel = float(np.max(abs_rel_err))
            mean_dA_dt = float(np.mean(dA_dt))

            h0_half = 0.5 * meta.analytic.h0
            t_orb = meta.analytic.T_orbit
            t_mid_orbits = None if (t_orb is None or t_orb <= 0.0) else t_mid / t_orb

            k_str = _fmt_float(meta.k)
            t_orb_str = _fmt_float(t_orb)
            h0_half_str = _fmt_float(h0_half)
            max_abs_str = _fmt_float(max_abs_rel)

            for idx in range(dA_dt.size):
                t_mid_orb_str = "" if t_mid_orbits is None else _fmt_float(float(t_mid_orbits[idx]))
                row = (
                    "step",
                    meta.run_id,
                    meta.scenario,
                    k_str,
                    meta.integrator,
                    str(meta.N),
                    t_orb_str,
                    h0_half_str,
                    _fmt_float(float(run.t[idx])),
                    _fmt_float(float(run.t[idx + 1])),
                    _fmt_float(float(t_mid[idx])),
                    t_mid_orb_str,
                    _fmt_float(float(run.x[idx])),
                    _fmt_float(float(run.y[idx])),
                    _fmt_float(float(run.x[idx + 1])),
                    _fmt_float(float(run.y[idx + 1])),
                    _fmt_float(float(dA_dt[idx])),
                    _fmt_float(float(rel_err[idx])),
                    _fmt_float(float(abs_rel_err[idx])),
                    max_abs_str,
                    "",
                    "",
                    "",
                    "",
                    meta.git_commit,
                )
                fh.write(",".join(row) + "\n")

            summaries.append(
                E2cRunSummary(
                    run_id=meta.run_id,
                    scenario=meta.scenario,
                    k=meta.k,
                    integrator=meta.integrator,
                    N=meta.N,
                    h0_half_m2_s=h0_half,
                    max_abs_rel_dA_dt_err=max_abs_rel,
                    mean_dA_dt_m2_s=mean_dA_dt,
                    n_intervals=int(dA_dt.size),
                )
            )

        ref_meta = ref_run.metadata
        ref_t_orb = ref_meta.analytic.T_orbit
        ref_h0_half = 0.5 * ref_meta.analytic.h0
        ref_k_str = _fmt_float(ref_meta.k)
        ref_t_orb_str = _fmt_float(ref_t_orb)
        ref_h0_half_str = _fmt_float(ref_h0_half)

        for sec in sectors:
            t_mid_sec = 0.5 * (sec.t_start_s + sec.t_end_s)
            t_mid_orb_sec = (
                "" if (ref_t_orb is None or ref_t_orb <= 0.0) else _fmt_float(t_mid_sec / ref_t_orb)
            )
            sector_row = (
                "sector",
                ref_meta.run_id,
                ref_meta.scenario,
                ref_k_str,
                ref_meta.integrator,
                str(ref_meta.N),
                ref_t_orb_str,
                ref_h0_half_str,
                _fmt_float(sec.t_start_s),
                _fmt_float(sec.t_end_s),
                _fmt_float(t_mid_sec),
                t_mid_orb_sec,
                _fmt_float(sec.x_start_m),
                _fmt_float(sec.y_start_m),
                _fmt_float(sec.x_end_m),
                _fmt_float(sec.y_end_m),
                "",
                "",
                "",
                "",
                str(sec.sector_id),
                _fmt_float(sec.sector_area_m2),
                _fmt_float(sec.sector_area_analytic_m2),
                _fmt_float(sec.sector_area_rel_err),
                ref_meta.git_commit,
            )
            fh.write(",".join(sector_row) + "\n")

    return E2cAnalysisResult(
        experiment="e2c",
        derived_csv=out_csv,
        runs=tuple(summaries),
        sectors=sectors,
    )


def _as_1d_finite_equal_arrays(
    *arrays: npt.NDArray[np.float64] | Sequence[float],
    min_size: int,
    names: tuple[str, ...],
) -> list[npt.NDArray[np.float64]]:
    converted = [np.asarray(arr, dtype=np.float64) for arr in arrays]
    shapes = {arr.shape for arr in converted}
    if len(shapes) != 1 or converted[0].ndim != 1 or converted[0].size < min_size:
        raise ValueError(
            f"Array {', '.join(names)} harus 1D, sama panjang, dan berjumlah >= {min_size}."
        )
    for name, arr in zip(names, converted, strict=True):
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Array {name!r} memuat nilai non-berhingga.")
    return converted


def find_positive_x_upward_crossings(
    t: npt.NDArray[np.float64] | Sequence[float],
    x: npt.NDArray[np.float64] | Sequence[float],
    y: npt.NDArray[np.float64] | Sequence[float],
    *,
    include_initial_crossing: bool = True,
) -> npt.NDArray[np.float64]:
    """Cari waktu perlintasan sumbu +x ke atas (y: - -> +, x > 0) dengan interpolasi linear."""
    t_arr, x_arr, y_arr = _as_1d_finite_equal_arrays(
        t, x, y, min_size=2, names=("t", "x", "y")
    )
    if bool(np.any(np.diff(t_arr) <= 0.0)):
        raise ValueError("Deret waktu t harus naik secara ketat.")

    crossings: list[float] = []
    n = t_arr.size

    if (
        include_initial_crossing
        and float(y_arr[0]) == 0.0
        and float(x_arr[0]) > 0.0
        and float(y_arr[1]) > 0.0
    ):
        crossings.append(float(t_arr[0]))

    for idx in range(n - 1):
        y0 = float(y_arr[idx])
        y1 = float(y_arr[idx + 1])
        if y0 < 0.0 and y1 > 0.0:
            frac = -y0 / (y1 - y0)
            x_c = float(x_arr[idx]) + frac * float(x_arr[idx + 1] - x_arr[idx])
            if x_c > 0.0:
                t_c = float(t_arr[idx]) + frac * float(t_arr[idx + 1] - t_arr[idx])
                crossings.append(t_c)
        elif y0 < 0.0 and y1 == 0.0:
            is_upward_continuation = idx + 2 == n or float(y_arr[idx + 2]) > 0.0
            if is_upward_continuation and float(x_arr[idx + 1]) > 0.0:
                crossings.append(float(t_arr[idx + 1]))

    return np.asarray(crossings, dtype=np.float64)


def measure_orbital_period(
    t: npt.NDArray[np.float64] | Sequence[float],
    x: npt.NDArray[np.float64] | Sequence[float],
    y: npt.NDArray[np.float64] | Sequence[float],
    *,
    include_initial_crossing: bool = True,
) -> tuple[float, int]:
    """Ukur periode orbit sebagai rata-rata selisih waktu perlintasan sumbu +x ke atas."""
    crossings = find_positive_x_upward_crossings(
        t, x, y, include_initial_crossing=include_initial_crossing
    )
    if crossings.size < 2:
        raise ValueError(
            f"Dibutuhkan minimal 2 perlintasan sumbu +x ke atas untuk mengukur T_orbit, "
            f"ditemukan {crossings.size}."
        )
    period = float(np.mean(np.diff(crossings)))
    return period, int(crossings.size)


def linear_regression_with_stderr(
    x: npt.NDArray[np.float64] | Sequence[float],
    y: npt.NDArray[np.float64] | Sequence[float],
) -> tuple[float, float, float, float]:
    """Hitung regresi linear y = s*x + b dengan galat baku dari numpy.polyfit(..., cov=True)."""
    x_arr, y_arr = _as_1d_finite_equal_arrays(x, y, min_size=3, names=("x", "y"))
    if float(np.ptp(x_arr)) <= 0.0:
        raise ValueError("Nilai x harus memiliki sebaran positif untuk regresi linear.")

    coeffs, cov = np.polyfit(x_arr, y_arr, 1, cov=True)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    sigma_slope = float(math.sqrt(max(0.0, float(cov[0, 0]))))
    sigma_intercept = float(math.sqrt(max(0.0, float(cov[1, 1]))))
    return slope, sigma_slope, intercept, sigma_intercept


def fixed_slope_intercept_with_stderr(
    x: npt.NDArray[np.float64] | Sequence[float],
    y: npt.NDArray[np.float64] | Sequence[float],
    *,
    slope: float,
) -> tuple[float, float]:
    """Hitung intersep b dan galat bakunya untuk regresi linear dengan kemiringan tetap."""
    if not math.isfinite(slope):
        raise ValueError(f"Kemiringan tetap harus berhingga, diterima {slope!r}.")
    x_arr, y_arr = _as_1d_finite_equal_arrays(x, y, min_size=2, names=("x", "y"))
    residuals = y_arr - float(slope) * x_arr
    b = float(np.mean(residuals))
    n = residuals.size
    var_b = float(np.sum((residuals - b) ** 2)) / ((n - 1) * n)
    sigma_b = math.sqrt(max(0.0, var_b))
    return b, sigma_b


def fit_convergence_order(
    dt_s: npt.NDArray[np.float64] | Sequence[float],
    e_glob: npt.NDArray[np.float64] | Sequence[float],
    *,
    termination_reasons: Sequence[TerminationReason] | None = None,
    expected_order: int | None = None,
    upper_limit: float = CONVERGENCE_UPPER_ERR_LIMIT,
    round_off_floor: float = CONVERGENCE_ROUND_OFF_FLOOR,
    min_points: int = CONVERGENCE_MIN_POINTS,
    order_tol: float = CONVERGENCE_ORDER_TOL,
) -> ConvergenceFitResult:
    """Regresi orde teramati p dari log10(e_glob) vs log10(dt) dengan pengecualian otomatis."""
    dt_arr = np.asarray(dt_s, dtype=np.float64)
    e_arr = np.asarray(e_glob, dtype=np.float64)
    if dt_arr.ndim != 1 or e_arr.ndim != 1 or dt_arr.shape != e_arr.shape or dt_arr.size < 1:
        raise ValueError("Array dt_s dan e_glob harus 1D, sama panjang, dan berjumlah >= 1.")
    if not bool(np.all(np.isfinite(dt_arr) & (dt_arr > 0.0))):
        raise ValueError("Semua nilai dt_s harus positif dan berhingga.")

    if not (math.isfinite(upper_limit) and upper_limit > 0.0):
        raise ValueError(f"upper_limit harus positif berhingga, diterima {upper_limit!r}.")
    if not (math.isfinite(round_off_floor) and 0.0 <= round_off_floor < upper_limit):
        raise ValueError(
            f"round_off_floor harus memenuhi 0 <= floor < upper_limit, diterima {round_off_floor!r}."
        )
    if isinstance(min_points, bool) or min_points < 3:
        raise ValueError(f"min_points harus bilangan bulat >= 3, diterima {min_points!r}.")
    if not (math.isfinite(order_tol) and order_tol > 0.0):
        raise ValueError(f"order_tol harus positif berhingga, diterima {order_tol!r}.")
    if expected_order is not None and (isinstance(expected_order, bool) or expected_order < 1):
        raise ValueError(f"expected_order harus bilangan bulat >= 1, diterima {expected_order!r}.")

    terms: tuple[TerminationReason, ...]
    if termination_reasons is None:
        terms = tuple("t_end" for _ in range(dt_arr.size))
    else:
        if len(termination_reasons) != dt_arr.size:
            raise ValueError(
                "Panjang termination_reasons harus sama dengan dt_s dan e_glob "
                f"({len(termination_reasons)} != {dt_arr.size})."
            )
        terms = tuple(termination_reasons)

    points: list[ConvergencePointFilter] = []
    used_dts: list[float] = []
    used_errs: list[float] = []

    for idx in range(dt_arr.size):
        dt_val = float(dt_arr[idx])
        err_val = float(e_arr[idx])
        term = terms[idx]

        if term != "t_end":
            included = False
            reason: ConvergenceExclusionReason = "early_termination"
        elif not math.isfinite(err_val) or err_val > upper_limit:
            included = False
            reason = "non_asymptotic"
        elif err_val < round_off_floor:
            included = False
            reason = "round_off_floor"
        else:
            included = True
            reason = ""
            used_dts.append(dt_val)
            used_errs.append(err_val)

        points.append(
            ConvergencePointFilter(
                dt_s=dt_val,
                e_glob=err_val,
                termination_reason=term,
                included_in_fit=included,
                exclusion_reason=reason,
            )
        )

    n_total = len(points)
    n_used = len(used_dts)
    n_excluded = n_total - n_used

    log_dt = np.log10(np.asarray(used_dts, dtype=np.float64)) if n_used >= min_points else np.empty(0)
    if n_used < min_points or float(np.ptp(log_dt)) <= 0.0:
        return ConvergenceFitResult(
            status="tidak cukup",
            expected_order=expected_order,
            n_total=n_total,
            n_used=n_used,
            n_excluded=n_excluded,
            p=None,
            sigma_p=None,
            intercept=None,
            sigma_intercept=None,
            within_order_tol=None,
            points=tuple(points),
        )

    log_e = np.log10(np.asarray(used_errs, dtype=np.float64))
    p, sigma_p, intercept, sigma_intercept = linear_regression_with_stderr(log_dt, log_e)
    within_tol = None if expected_order is None else (abs(p - expected_order) <= order_tol)

    return ConvergenceFitResult(
        status="ok",
        expected_order=expected_order,
        n_total=n_total,
        n_used=n_used,
        n_excluded=n_excluded,
        p=p,
        sigma_p=sigma_p,
        intercept=intercept,
        sigma_intercept=sigma_intercept,
        within_order_tol=within_tol,
        points=tuple(points),
    )


def analyze_e2d(*, data_dir: Path | str = Path("data")) -> E2dAnalysisResult:
    """Analisis Hukum Kepler III (E2d) dari data mentah dan tulis data turunan F6.csv."""
    root = Path(data_dir)
    raw_runs = _load_experiment_runs(root, "e2d")

    grouped: dict[tuple[str, str, IntegratorName], list[RawRun]] = {}
    for run in raw_runs:
        meta = run.metadata
        key = (meta.scenario, format_k_token(meta.k), meta.integrator)
        grouped.setdefault(key, []).append(run)

    points: list[E2dOrbitPoint] = []
    gm_by_scenario: dict[str, float] = {}

    for (scenario, k_tok, integrator), group_runs in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0],
            float(item[1][0].metadata.k),
            _INTEGRATOR_ORDER.get(item[0][2], 99),
        ),
    ):
        runs_by_n = {run.metadata.N: run for run in group_runs}
        if len(runs_by_n) < 2:
            raise ValueError(
                f"Analisis E2d memerlukan pasangan resolusi Richardson (N dan 2N) "
                f"untuk {scenario} k={k_tok} integrator={integrator}."
            )
        n_high = max(runs_by_n)
        if n_high % 2 != 0 or (n_high // 2) not in runs_by_n:
            raise ValueError(
                f"Pasangan Richardson N_low = {n_high / 2} untuk N_high = {n_high} "
                f"tidak ditemukan pada {scenario} k={k_tok} integrator={integrator}."
            )
        n_low = n_high // 2
        run_high = runs_by_n[n_high]
        run_low = runs_by_n[n_low]

        meta_high = run_high.metadata
        meta_low = run_low.metadata
        for r_check in (run_high, run_low):
            m_check = r_check.metadata
            if (
                m_check.analytic.T_orbit is None
                or m_check.analytic.a is None
                or m_check.analytic.a <= 0.0
                or m_check.termination_reason == "collision"
            ):
                raise ValueError(
                    f"Run {m_check.run_id!r} bukan orbit terikat non-tumbukan yang valid untuk E2d."
                )

        assert meta_high.analytic.a is not None
        assert meta_high.analytic.T_orbit is not None

        r_high = np.hypot(run_high.x, run_high.y)
        r_low = np.hypot(run_low.x, run_low.y)
        a_high = 0.5 * (float(np.max(r_high)) + float(np.min(r_high)))
        a_low = 0.5 * (float(np.max(r_low)) + float(np.min(r_low)))
        T_high, n_cross_high = measure_orbital_period(run_high.t, run_high.x, run_high.y)
        T_low, _ = measure_orbital_period(run_low.t, run_low.x, run_low.y)

        u_a = abs(a_low - a_high)
        u_T = abs(T_low - T_high)
        gm_by_scenario[scenario] = meta_high.GM

        points.append(
            E2dOrbitPoint(
                scenario=scenario,
                k=meta_high.k,
                integrator=integrator,
                N_low=meta_low.N,
                N_high=meta_high.N,
                run_id_low=meta_low.run_id,
                run_id_high=meta_high.run_id,
                a_analytic_m=meta_high.analytic.a,
                a_measured_m=a_high,
                a_measured_low_m=a_low,
                u_a_m=u_a,
                T_analytic_s=meta_high.analytic.T_orbit,
                T_measured_s=T_high,
                T_measured_low_s=T_low,
                u_T_s=u_T,
                log10_a=math.log10(a_high),
                log10_T=math.log10(T_high),
                n_crossings_high=n_cross_high,
                git_commit=meta_high.git_commit,
            )
        )

    points_by_scenario: dict[str, list[E2dOrbitPoint]] = {}
    for pt in points:
        points_by_scenario.setdefault(pt.scenario, []).append(pt)

    scenario_order = {"sun_earth": 0, "earth_leo": 1}
    sorted_scenarios = sorted(
        points_by_scenario.keys(),
        key=lambda name: (scenario_order.get(name, 99), name),
    )

    scenario_summaries: list[E2dScenarioSummary] = []
    summary_by_scenario: dict[str, E2dScenarioSummary] = {}

    for scen_name in sorted_scenarios:
        scen_pts = points_by_scenario[scen_name]
        integrators_in_scenario = sorted({pt.integrator for pt in scen_pts})
        if len(integrators_in_scenario) > 1:
            raise ValueError(
                f"Regresi Hukum Kepler III pada skenario {scen_name!r} tidak boleh mencampur "
                f"beberapa integrator ({', '.join(integrators_in_scenario)})."
            )
        if len(scen_pts) < 3:
            raise ValueError(
                f"Regresi Hukum Kepler III pada skenario {scen_name!r} membutuhkan minimal 3 orbit, "
                f"ditemukan {len(scen_pts)}."
            )
        log_a_arr = np.array([pt.log10_a for pt in scen_pts], dtype=np.float64)
        log_T_arr = np.array([pt.log10_T for pt in scen_pts], dtype=np.float64)

        slope, sigma_slope, intercept, sigma_intercept = linear_regression_with_stderr(
            log_a_arr, log_T_arr
        )
        b_fixed, sigma_b_fixed = fixed_slope_intercept_with_stderr(
            log_a_arr, log_T_arr, slope=1.5
        )
        gm_ref = gm_by_scenario[scen_name]
        gm_measured = (4.0 * math.pi * math.pi) / (10.0 ** (2.0 * b_fixed))
        sigma_gm = gm_measured * (2.0 * math.log(10.0) * sigma_b_fixed)
        gm_rel_err = (gm_measured - gm_ref) / gm_ref
        slope_within_3sigma = abs(slope - 1.5) <= 3.0 * sigma_slope

        scen_summary = E2dScenarioSummary(
            scenario=scen_name,
            GM_ref=gm_ref,
            n_points=len(scen_pts),
            slope=slope,
            sigma_slope=sigma_slope,
            intercept=intercept,
            sigma_intercept=sigma_intercept,
            b_fixed_slope=b_fixed,
            sigma_b_fixed_slope=sigma_b_fixed,
            GM_measured=gm_measured,
            sigma_GM=sigma_gm,
            GM_rel_err=gm_rel_err,
            slope_within_3sigma=slope_within_3sigma,
        )
        scenario_summaries.append(scen_summary)
        summary_by_scenario[scen_name] = scen_summary

    ordered_points = [
        pt
        for scen_name in sorted_scenarios
        for pt in sorted(points_by_scenario[scen_name], key=lambda p: p.k)
    ]

    derived_dir = root / DERIVED_SUBDIR
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_csv = derived_dir / F6_FILENAME

    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(F6_COLUMNS) + "\n")
        for pt in ordered_points:
            scen_summary = summary_by_scenario[pt.scenario]
            row = (
                pt.scenario,
                _fmt_float(pt.k),
                pt.integrator,
                str(pt.N_low),
                str(pt.N_high),
                pt.run_id_low,
                pt.run_id_high,
                _fmt_float(pt.a_analytic_m),
                _fmt_float(pt.a_measured_m),
                _fmt_float(pt.a_measured_low_m),
                _fmt_float(pt.u_a_m),
                _fmt_float(pt.T_analytic_s),
                _fmt_float(pt.T_measured_s),
                _fmt_float(pt.T_measured_low_s),
                _fmt_float(pt.u_T_s),
                _fmt_float(pt.log10_a),
                _fmt_float(pt.log10_T),
                str(pt.n_crossings_high),
                _fmt_float(scen_summary.slope),
                _fmt_float(scen_summary.sigma_slope),
                _fmt_float(scen_summary.intercept),
                _fmt_float(scen_summary.sigma_intercept),
                _fmt_float(scen_summary.b_fixed_slope),
                _fmt_float(scen_summary.sigma_b_fixed_slope),
                _fmt_float(scen_summary.GM_ref),
                _fmt_float(scen_summary.GM_measured),
                _fmt_float(scen_summary.sigma_GM),
                _fmt_float(scen_summary.GM_rel_err),
                pt.git_commit,
            )
            fh.write(",".join(row) + "\n")

    return E2dAnalysisResult(
        experiment="e2d",
        derived_csv=out_csv,
        points=tuple(ordered_points),
        scenarios=tuple(scenario_summaries),
    )


def _e3a_calibration_note(checks: Sequence[tuple[str, float | None]]) -> str:
    exceeded = [
        name
        for name, err in checks
        if err is not None and abs(err) >= E3A_RESIDUAL_TARGET
    ]
    if not exceeded:
        return ""
    return f"deviasi residual melampaui target 1e-3 pada: {', '.join(exceeded)}"


def _write_e3a_analytic_curves(
    fh: TextIO,
    raw_runs: list[RawRun],
) -> None:
    # Emit kurva teori mulus per skenario unik dengan cabang terikat berhenti sebelum sqrt(2)
    by_scenario: dict[str, list[RawRun]] = {}
    for run in raw_runs:
        by_scenario.setdefault(run.metadata.scenario, []).append(run)

    sqrt2 = math.sqrt(2.0)
    bound_cutoff = sqrt2 - 0.02

    for runs_scen in by_scenario.values():
        meta0 = runs_scen[0].metadata
        scen = Scenario(
            name=meta0.scenario,
            GM=meta0.GM,
            r0=meta0.r0,
            R_central=meta0.R_central,
        )
        k_min = min(r.metadata.k for r in runs_scen)
        k_max = max(r.metadata.k for r in runs_scen)
        k_grid = {float(v) for v in np.linspace(k_min, k_max, 201)}
        if k_min <= 1.0 <= k_max:
            k_grid.add(1.0)
        if k_min <= sqrt2 <= k_max:
            k_grid.add(sqrt2)

        r0_str = _fmt_float(meta0.r0)
        gm_str = _fmt_float(meta0.GM)
        for k_val in sorted(k_grid):
            ic = make_initial_condition(scen, k=k_val)
            inv_a_ana = 0.0 if not math.isfinite(ic.a) else 1.0 / ic.a
            emit_bound = k_val <= bound_cutoff
            ra_str = _fmt_float(ic.r_a) if emit_bound else ""
            t_str = _fmt_float(ic.T_orbit) if emit_bound else ""
            row = (
                "analytic_curve",
                "",
                scen.name,
                _fmt_float(k_val),
                "",
                "",
                ic.orbit_class,
                "",
                r0_str,
                gm_str,
                _fmt_float(ic.e),
                "",
                "",
                "",
                _fmt_float(inv_a_ana),
                "",
                "",
                "",
                _fmt_float(ic.r_p),
                "",
                "",
                "",
                ra_str,
                "",
                "",
                "",
                t_str,
                "",
                "",
                "",
                _fmt_float(ic.eps0),
                "",
                "",
                "",
                "",
                "",
                "",
                meta0.git_commit,
            )
            fh.write(",".join(row) + "\n")


def analyze_e3a(*, data_dir: Path | str = Path("data")) -> E3aAnalysisResult:
    """Analisis sapuan rasio kecepatan k (E3a) dari data mentah dan tulis F7.csv."""
    root = Path(data_dir)
    raw_runs = _load_experiment_runs(root, "e3a")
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
    out_csv = derived_dir / F7_FILENAME

    summaries: list[E3aRunSummary] = []
    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(F7_COLUMNS) + "\n")

        for run in raw_runs:
            meta = run.metadata
            ic = _make_ic_from_meta(meta)
            r_arr = np.hypot(run.x, run.y)
            eps_arr = specific_energy(run.x, run.y, run.vx, run.vy, meta.GM)
            _, e_osc, _ = osculating_elements_array(run.x, run.y, run.vx, run.vy, meta.GM)

            e_analytic = ic.e
            e_sim = float(np.mean(e_osc))
            e_residual = e_sim - e_analytic
            e_rel_err = None if e_analytic == 0.0 else e_residual / e_analytic

            inv_a_analytic = 0.0 if not math.isfinite(ic.a) else 1.0 / ic.a
            inv_a_sim = float(np.mean(-2.0 * eps_arr / meta.GM))
            inv_a_residual = inv_a_sim - inv_a_analytic
            inv_a_scale = (1.0 / meta.r0) if inv_a_analytic == 0.0 else abs(inv_a_analytic)
            inv_a_rel_err = inv_a_residual / inv_a_scale

            rp_analytic = ic.r_p
            rp_sim = float(np.min(r_arr))
            rp_residual = rp_sim - rp_analytic
            rp_rel_err = rp_residual / rp_analytic

            is_bound_uncollided = (
                ic.r_a is not None
                and ic.T_orbit is not None
                and meta.termination_reason != "collision"
            )
            if is_bound_uncollided:
                assert ic.r_a is not None
                assert ic.T_orbit is not None
                ra_ana_val = ic.r_a
                ra_sim_val = float(np.max(r_arr))
                ra_res_val = ra_sim_val - ra_ana_val
                ra_rel_val = ra_res_val / ra_ana_val

                t_ana_val = ic.T_orbit
                t_sim_val, _ = measure_orbital_period(run.t, run.x, run.y)
                t_res_val = t_sim_val - t_ana_val
                t_rel_val = t_res_val / t_ana_val

                ra_analytic: float | None = ra_ana_val
                ra_sim: float | None = ra_sim_val
                ra_residual: float | None = ra_res_val
                ra_rel_err: float | None = ra_rel_val
                t_analytic: float | None = t_ana_val
                t_sim: float | None = t_sim_val
                t_residual: float | None = t_res_val
                t_rel_err: float | None = t_rel_val
            else:
                ra_analytic = None
                ra_sim = None
                ra_residual = None
                ra_rel_err = None
                t_analytic = None
                t_sim = None
                t_residual = None
                t_rel_err = None

            eps_analytic = ic.eps0
            eps_sim = float(np.mean(eps_arr))
            eps_residual = eps_sim - eps_analytic
            eps_scale = (
                (meta.GM / meta.r0)
                if (ic.orbit_class == "parabolic" or eps_analytic == 0.0)
                else abs(eps_analytic)
            )
            eps_rel_err = eps_residual / eps_scale

            rel_candidates = [inv_a_rel_err, rp_rel_err, eps_rel_err]
            if e_rel_err is not None:
                rel_candidates.append(e_rel_err)
            if ra_rel_err is not None:
                rel_candidates.append(ra_rel_err)
            if t_rel_err is not None:
                rel_candidates.append(t_rel_err)

            max_abs_rel = max(abs(val) for val in rel_candidates)
            e_err_for_target = e_residual if e_rel_err is None else e_rel_err
            meets_target = (abs(e_err_for_target) < E3A_RESIDUAL_TARGET) and (
                max_abs_rel < E3A_RESIDUAL_TARGET
            )
            calibration_note = _e3a_calibration_note(
                (
                    ("e", e_err_for_target),
                    ("1/a", inv_a_rel_err),
                    ("r_p", rp_rel_err),
                    ("r_a", ra_rel_err),
                    ("T_orbit", t_rel_err),
                    ("eps", eps_rel_err),
                )
            )

            row = (
                "simulation",
                meta.run_id,
                meta.scenario,
                _fmt_float(meta.k),
                meta.integrator,
                str(meta.N),
                ic.orbit_class,
                meta.termination_reason,
                _fmt_float(meta.r0),
                _fmt_float(meta.GM),
                _fmt_float(e_analytic),
                _fmt_float(e_sim),
                _fmt_float(e_residual),
                _fmt_float(e_rel_err),
                _fmt_float(inv_a_analytic),
                _fmt_float(inv_a_sim),
                _fmt_float(inv_a_residual),
                _fmt_float(inv_a_rel_err),
                _fmt_float(rp_analytic),
                _fmt_float(rp_sim),
                _fmt_float(rp_residual),
                _fmt_float(rp_rel_err),
                _fmt_float(ra_analytic),
                _fmt_float(ra_sim),
                _fmt_float(ra_residual),
                _fmt_float(ra_rel_err),
                _fmt_float(t_analytic),
                _fmt_float(t_sim),
                _fmt_float(t_residual),
                _fmt_float(t_rel_err),
                _fmt_float(eps_analytic),
                _fmt_float(eps_sim),
                _fmt_float(eps_residual),
                _fmt_float(eps_rel_err),
                _fmt_float(max_abs_rel),
                _fmt_bool(meets_target),
                calibration_note,
                meta.git_commit,
            )
            fh.write(",".join(row) + "\n")

            summaries.append(
                E3aRunSummary(
                    run_id=meta.run_id,
                    scenario=meta.scenario,
                    k=meta.k,
                    integrator=meta.integrator,
                    N=meta.N,
                    orbit_class=ic.orbit_class,
                    termination_reason=meta.termination_reason,
                    e_analytic=e_analytic,
                    e_sim=e_sim,
                    e_residual=e_residual,
                    e_rel_err=e_rel_err,
                    inv_a_analytic_m_inv=inv_a_analytic,
                    inv_a_sim_m_inv=inv_a_sim,
                    inv_a_residual_m_inv=inv_a_residual,
                    inv_a_rel_err=inv_a_rel_err,
                    rp_analytic_m=rp_analytic,
                    rp_sim_m=rp_sim,
                    rp_residual_m=rp_residual,
                    rp_rel_err=rp_rel_err,
                    ra_analytic_m=ra_analytic,
                    ra_sim_m=ra_sim,
                    ra_residual_m=ra_residual,
                    ra_rel_err=ra_rel_err,
                    T_analytic_s=t_analytic,
                    T_sim_s=t_sim,
                    T_residual_s=t_residual,
                    T_rel_err=t_rel_err,
                    eps_analytic_J_kg=eps_analytic,
                    eps_sim_J_kg=eps_sim,
                    eps_residual_J_kg=eps_residual,
                    eps_rel_err=eps_rel_err,
                    max_abs_rel_residual=max_abs_rel,
                    meets_target=meets_target,
                    calibration_note=calibration_note,
                )
            )

        _write_e3a_analytic_curves(fh, raw_runs)

    sqrt2 = math.sqrt(2.0)
    sub_par = [s for s in summaries if s.k < sqrt2 - 1e-12]
    sup_par = [s for s in summaries if s.k > sqrt2 + 1e-12]
    eps_changes_sign = (
        bool(sub_par)
        and bool(sup_par)
        and all(s.eps_sim_J_kg < 0.0 for s in sub_par)
        and all(s.eps_sim_J_kg > 0.0 for s in sup_par)
    )

    return E3aAnalysisResult(
        experiment="e3a",
        derived_csv=out_csv,
        runs=tuple(summaries),
        eps_changes_sign_at_sqrt2=eps_changes_sign,
    )


class _RichardsonKey(NamedTuple):
    sub_experiment: str
    kind: SearchKind
    scenario: str
    integrator: IntegratorName
    r_max_token: str
    N: int


def analyze_e3b(*, data_dir: Path | str = Path("data")) -> E3bAnalysisResult:
    """Analisis hasil pencarian kondisi awal numerik (E3b) dan tulis data turunan F8.csv."""
    root = Path(data_dir)
    search_results = read_search_results(search_results_path("e3b", data_dir=root))

    k_found_by_key: dict[_RichardsonKey, float] = {}
    r0_by_sub_scen: dict[tuple[str, str], float] = {}
    for rec in search_results.records:
        key = _RichardsonKey(
            sub_experiment=rec.sub_experiment,
            kind=rec.kind,
            scenario=rec.scenario,
            integrator=rec.integrator,
            r_max_token=format_k_token(rec.r_max_factor),
            N=rec.N,
        )
        k_found_by_key[key] = rec.k_found
        r0_by_sub_scen[(rec.sub_experiment, rec.scenario)] = rec.r0

    primary_records = [rec for rec in search_results.records if not rec.is_richardson_companion]
    primary_records.sort(
        key=lambda r: (
            r.sub_experiment,
            r.scenario,
            _INTEGRATOR_ORDER.get(r.integrator, 99),
            r.r_max_factor,
            r.N,
        )
    )

    sqrt2 = math.sqrt(2.0)
    summaries: list[E3bSearchSummary] = []

    derived_dir = root / DERIVED_SUBDIR
    derived_dir.mkdir(parents=True, exist_ok=True)
    out_csv = derived_dir / F8_FILENAME

    with out_csv.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(F8_COLUMNS) + "\n")

        for rec in primary_records:
            k_true = 1.0 if rec.kind == "circular" else sqrt2
            k_analytic = 1.0 if rec.kind == "circular" else escape_k_threshold(rec.r_max_factor)
            criteria_bias = k_analytic - k_true
            abs_criteria_bias = abs(criteria_bias)
            numerical_error = rec.k_found - k_analytic
            abs_numerical_error = abs(numerical_error)
            total_error = rec.k_found - k_true
            abs_total_error = abs(total_error)

            rmax_tok = format_k_token(rec.r_max_factor)
            u_richardson: float | None = None
            richardson_pair_n: int | None = None
            double_key = _RichardsonKey(
                rec.sub_experiment, rec.kind, rec.scenario, rec.integrator, rmax_tok, 2 * rec.N
            )
            half_key = _RichardsonKey(
                rec.sub_experiment, rec.kind, rec.scenario, rec.integrator, rmax_tok, rec.N // 2
            )
            if double_key in k_found_by_key:
                richardson_pair_n = 2 * rec.N
                u_richardson = abs(rec.k_found - k_found_by_key[double_key])
            elif rec.N % 2 == 0 and half_key in k_found_by_key:
                richardson_pair_n = rec.N // 2
                u_richardson = abs(k_found_by_key[half_key] - rec.k_found)

            row = (
                "search",
                rec.sub_experiment,
                rec.kind,
                rec.scenario,
                rec.integrator,
                str(rec.N),
                _fmt_float(rec.r_max_factor),
                _fmt_float(rec.r_max),
                _fmt_float(rec.tol),
                _fmt_float(k_true),
                _fmt_float(k_analytic),
                _fmt_float(rec.k_found),
                _fmt_float(criteria_bias),
                _fmt_float(abs_criteria_bias),
                _fmt_float(numerical_error),
                _fmt_float(abs_numerical_error),
                _fmt_float(total_error),
                _fmt_float(abs_total_error),
                _fmt_float(u_richardson),
                "" if richardson_pair_n is None else str(richardson_pair_n),
                _fmt_float(rec.bracket_width),
                _fmt_float(rec.objective_value),
                rec.k_found_termination,
                str(rec.n_iterations),
                str(rec.n_evaluations),
                rec.run_id,
                search_results.git_commit,
            )
            fh.write(",".join(row) + "\n")

            summaries.append(
                E3bSearchSummary(
                    sub_experiment=rec.sub_experiment,
                    kind=rec.kind,
                    scenario=rec.scenario,
                    integrator=rec.integrator,
                    N=rec.N,
                    r_max_factor=rec.r_max_factor,
                    r_max_m=rec.r_max,
                    tol=rec.tol,
                    k_true=k_true,
                    k_analytic=k_analytic,
                    k_num=rec.k_found,
                    criteria_bias=criteria_bias,
                    abs_criteria_bias=abs_criteria_bias,
                    numerical_error=numerical_error,
                    abs_numerical_error=abs_numerical_error,
                    total_error=total_error,
                    abs_total_error=abs_total_error,
                    u_richardson=u_richardson,
                    richardson_pair_N=richardson_pair_n,
                    bracket_width=rec.bracket_width,
                    objective_value=rec.objective_value,
                    k_found_termination=rec.k_found_termination,
                    n_iterations=rec.n_iterations,
                    n_evaluations=rec.n_evaluations,
                    run_id=rec.run_id,
                )
            )

        # Kurva analitik k*_ana(r_maks) untuk sub-eksperimen yang menyapu variasi r_maks (E3b-3)
        by_sub_scen: dict[tuple[str, str], list[E3bSearchSummary]] = {}
        for item in summaries:
            if item.kind == "escape_threshold":
                by_sub_scen.setdefault((item.sub_experiment, item.scenario), []).append(item)

        for (sub_exp, scen_name), items in by_sub_scen.items():
            distinct_rmfs = sorted({s.r_max_factor for s in items})
            if len(distinct_rmfs) <= 1:
                continue
            r0_val = r0_by_sub_scen[(sub_exp, scen_name)]
            rmf_grid = sorted(
                {float(v) for v in np.geomspace(distinct_rmfs[0], distinct_rmfs[-1], 100)}
                | set(distinct_rmfs)
            )
            for rmf in rmf_grid:
                k_ana = escape_k_threshold(rmf)
                bias = k_ana - sqrt2
                curve_row = (
                    "analytic_curve",
                    sub_exp,
                    "escape_threshold",
                    scen_name,
                    "",
                    "",
                    _fmt_float(rmf),
                    _fmt_float(rmf * r0_val),
                    "",
                    _fmt_float(sqrt2),
                    _fmt_float(k_ana),
                    "",
                    _fmt_float(bias),
                    _fmt_float(abs(bias)),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    search_results.git_commit,
                )
                fh.write(",".join(curve_row) + "\n")

    return E3bAnalysisResult(
        experiment="e3b",
        derived_csv=out_csv,
        summaries=tuple(summaries),
    )


def _convergence_calibration_note(
    integrator: IntegratorName,
    orbit_type: OrbitClass,
    expected_order: int,
    fit: ConvergenceFitResult,
    max_pos_fit: ConvergenceFitResult,
) -> str:
    if fit.status == "tidak cukup":
        return "titik regresi < 3 setelah pengecualian otomatis (e_glob > 1e-1 / < 1e-11 / henti dini)"
    if fit.within_order_tol is False:
        if (
            integrator == "euler_cromer"
            and orbit_type == "elliptic"
            and max_pos_fit.p is not None
            and abs(max_pos_fit.p - 1.0) <= CONVERGENCE_ORDER_TOL
        ):
            return (
                "superkonvergensi titik akhir 1 T_orbit dari apsis (konjugasi Verlet); "
                "p_max_pos sepanjang orbit sesuai orde 1"
            )
        if fit.p is not None and fit.p > expected_order + CONVERGENCE_ORDER_TOL:
            return "titik N kecil pra-asimtotik menaikkan kemiringan regresi di atas orde teoretis + 0.15"
        return "orde teramati melampaui toleransi +-0.15 dari orde teoretis"
    return ""


@dataclass(frozen=True, slots=True)
class _ConvergenceRunMetric:
    """Metrik terukur per run sebelum regresi orde konvergensi."""

    run: RawRun
    e_glob: float
    max_pos_err_over_a: float
    max_abs_rel_eps_err: float
    a_abs: float
    orbit_class: OrbitClass


def _compute_convergence_experiment(
    root: Path,
    experiment: str,
) -> tuple[list[ConvergencePoint], list[ConvergenceIntegratorSummary]]:
    raw_runs = _load_experiment_runs(root, experiment)
    raw_runs.sort(
        key=lambda r: (
            _INTEGRATOR_ORDER.get(r.metadata.integrator, 99),
            r.metadata.N,
        )
    )

    grouped: dict[IntegratorName, list[_ConvergenceRunMetric]] = {}
    for run in raw_runs:
        meta = run.metadata
        ic = _make_ic_from_meta(meta)
        if not math.isfinite(ic.a) or ic.a == 0.0:
            raise ValueError(
                f"Uji konvergensi {experiment!r} memerlukan setengah sumbu panjang |a| berhingga, "
                f"diterima a={ic.a!r} pada run {meta.run_id!r}."
            )
        a_abs = abs(ic.a)
        _, _, pos_err_arr = _compute_position_error_over_a(run, ic)
        e_glob = float(pos_err_arr[-1])
        max_pos_err_over_a = float(np.max(pos_err_arr))
        series = _compute_conservation_series(run)
        max_abs_rel_eps_err = float(np.max(np.abs(series.rel_eps)))
        grouped.setdefault(meta.integrator, []).append(
            _ConvergenceRunMetric(
                run=run,
                e_glob=e_glob,
                max_pos_err_over_a=max_pos_err_over_a,
                max_abs_rel_eps_err=max_abs_rel_eps_err,
                a_abs=a_abs,
                orbit_class=ic.orbit_class,
            )
        )

    all_points: list[ConvergencePoint] = []
    summaries: list[ConvergenceIntegratorSummary] = []

    for integ, entries in sorted(
        grouped.items(),
        key=lambda item: _INTEGRATOR_ORDER.get(item[0], 99),
    ):
        entries.sort(key=lambda item: item.run.metadata.N)
        scenarios_in_group = {item.run.metadata.scenario for item in entries}
        ks_in_group = {format_k_token(item.run.metadata.k) for item in entries}
        if len(scenarios_in_group) > 1 or len(ks_in_group) > 1:
            raise ValueError(
                f"Eksperimen konvergensi {experiment!r} untuk integrator {integ!r} "
                "tidak boleh mencampur skenario atau nilai k."
            )

        first_meta = entries[0].run.metadata
        orbit_type = entries[0].orbit_class
        expected_order = get_integrator(integ).order

        dt_vals = [item.run.metadata.dt_s for item in entries]
        e_glob_vals = [item.e_glob for item in entries]
        max_pos_vals = [item.max_pos_err_over_a for item in entries]
        terms = tuple(item.run.metadata.termination_reason for item in entries)

        fit = fit_convergence_order(
            dt_vals,
            e_glob_vals,
            termination_reasons=terms,
            expected_order=expected_order,
        )
        max_pos_fit = fit_convergence_order(
            dt_vals,
            max_pos_vals,
            termination_reasons=terms,
            expected_order=expected_order,
        )
        calibration_note = _convergence_calibration_note(
            integ,
            orbit_type,
            expected_order,
            fit,
            max_pos_fit,
        )

        integ_points: list[ConvergencePoint] = []
        for entry, pt_filter in zip(entries, fit.points, strict=True):
            meta = entry.run.metadata
            e_glob = entry.e_glob
            log10_e_glob = (
                math.log10(e_glob) if (math.isfinite(e_glob) and e_glob > 0.0) else None
            )
            pt = ConvergencePoint(
                experiment=experiment,
                orbit_type=entry.orbit_class,
                run_id=meta.run_id,
                scenario=meta.scenario,
                k=meta.k,
                integrator=integ,
                expected_order=expected_order,
                N=meta.N,
                dt_s=meta.dt_s,
                dt_over_T_ref=meta.dt_s / meta.analytic.T_ref,
                t_end_s=meta.t_end_s,
                t_stop_s=meta.t_stop_s,
                termination_reason=meta.termination_reason,
                a_abs_m=entry.a_abs,
                e_glob=e_glob,
                log10_dt_s=math.log10(meta.dt_s),
                log10_e_glob=log10_e_glob,
                max_pos_err_over_a=entry.max_pos_err_over_a,
                max_abs_rel_eps_err=entry.max_abs_rel_eps_err,
                included_in_fit=pt_filter.included_in_fit,
                exclusion_reason=pt_filter.exclusion_reason,
                git_commit=meta.git_commit,
            )
            integ_points.append(pt)
            all_points.append(pt)

        summaries.append(
            ConvergenceIntegratorSummary(
                experiment=experiment,
                orbit_type=orbit_type,
                scenario=first_meta.scenario,
                k=first_meta.k,
                integrator=integ,
                expected_order=expected_order,
                fit_status=fit.status,
                n_points_total=fit.n_total,
                n_points_used=fit.n_used,
                n_points_excluded=fit.n_excluded,
                p_observed=fit.p,
                sigma_p=fit.sigma_p,
                fit_intercept=fit.intercept,
                sigma_intercept=fit.sigma_intercept,
                within_order_tol=fit.within_order_tol,
                p_max_pos=max_pos_fit.p,
                sigma_p_max_pos=max_pos_fit.sigma_p,
                calibration_note=calibration_note,
                points=tuple(integ_points),
            )
        )

    return all_points, summaries


def _write_f9_csv(
    out_csv: Path,
    sections: Sequence[tuple[list[ConvergencePoint], list[ConvergenceIntegratorSummary]]],
) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(F9_COLUMNS)
        for pts, summaries in sections:
            summary_by_int = {s.integrator: s for s in summaries}
            for pt in pts:
                s = summary_by_int[pt.integrator]
                writer.writerow(
                    (
                        pt.experiment,
                        pt.orbit_type,
                        pt.run_id,
                        pt.scenario,
                        _fmt_float(pt.k),
                        pt.integrator,
                        str(pt.expected_order),
                        str(pt.N),
                        _fmt_float(pt.dt_s),
                        _fmt_float(pt.dt_over_T_ref),
                        _fmt_float(pt.t_end_s),
                        _fmt_float(pt.t_stop_s),
                        pt.termination_reason,
                        _fmt_float(pt.a_abs_m),
                        _fmt_float(pt.e_glob),
                        _fmt_float(pt.log10_dt_s),
                        _fmt_float(pt.log10_e_glob),
                        _fmt_float(pt.max_pos_err_over_a),
                        _fmt_float(pt.max_abs_rel_eps_err),
                        _fmt_bool(pt.included_in_fit),
                        pt.exclusion_reason,
                        s.fit_status,
                        str(s.n_points_total),
                        str(s.n_points_used),
                        str(s.n_points_excluded),
                        _fmt_float(s.p_observed),
                        _fmt_float(s.sigma_p),
                        _fmt_float(s.fit_intercept),
                        _fmt_float(s.sigma_intercept),
                        "" if s.within_order_tol is None else _fmt_bool(s.within_order_tol),
                        _fmt_float(s.p_max_pos),
                        _fmt_float(s.sigma_p_max_pos),
                        s.calibration_note,
                        pt.git_commit,
                    )
                )
    return out_csv


def _analyze_convergence_target(
    target: Literal["e3c", "e3d"],
    *,
    data_dir: Path | str = Path("data"),
) -> ConvergenceAnalysisResult:
    root = Path(data_dir)
    computed: dict[
        str,
        tuple[list[ConvergencePoint], list[ConvergenceIntegratorSummary]],
    ] = {target: _compute_convergence_experiment(root, target)}
    other: Literal["e3c", "e3d"] = "e3d" if target == "e3c" else "e3c"
    if list_runs(data_dir=root, experiment=other):
        computed[other] = _compute_convergence_experiment(root, other)
    sections = [computed[exp] for exp in ("e3c", "e3d") if exp in computed]
    out_csv = _write_f9_csv(root / DERIVED_SUBDIR / F9_FILENAME, sections)
    target_pts, target_sums = computed[target]
    return ConvergenceAnalysisResult(
        experiment=target,
        derived_csv=out_csv,
        points=tuple(target_pts),
        integrators=tuple(target_sums),
    )


def analyze_e3c(*, data_dir: Path | str = Path("data")) -> ConvergenceAnalysisResult:
    """Analisis konvergensi langkah waktu pada orbit elips (E3c) dan tulis F9.csv."""
    return _analyze_convergence_target("e3c", data_dir=data_dir)


def analyze_e3d(*, data_dir: Path | str = Path("data")) -> ConvergenceAnalysisResult:
    """Analisis konvergensi langkah waktu pada lintasan hiperbola (E3d) dan tulis F9.csv."""
    return _analyze_convergence_target("e3d", data_dir=data_dir)


def _read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Berkas CSV turunan {path} tidak memiliki header.")
        return list(reader)


def _opt_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"Nilai float non-berhingga pada data turunan: {raw!r}.")
    return val


def _req_float(raw: str | None, field: str, source: Path) -> float:
    val = _opt_float(raw)
    if val is None:
        raise ValueError(f"Field wajib {field!r} kosong pada {source}.")
    return val


def _opt_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    return int(text)


def _req_int(raw: str | None, field: str, source: Path) -> int:
    val = _opt_int(raw)
    if val is None:
        raise ValueError(f"Field wajib {field!r} kosong pada {source}.")
    return val


def _opt_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    text = raw.strip().lower()
    if not text:
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(f"Nilai boolean tidak sah pada data turunan: {raw!r}.")


def _integrator_sort_key(name: str) -> int:
    if name in INTEGRATORS:
        return _INTEGRATOR_ORDER.get(cast(IntegratorName, name), 99)
    return 99


def _integrator_label(name: str) -> str:
    if name in INTEGRATORS:
        return INTEGRATORS[name].label
    return name


def _unique_commits(rows: Sequence[Mapping[str, str]]) -> list[str]:
    return sorted({row["git_commit"].strip() for row in rows if row.get("git_commit", "").strip()})


def _unique_ordered(rows: Sequence[Mapping[str, str]], key: str) -> list[str]:
    return list(
        dict.fromkeys(row[key].strip() for row in rows if row.get(key, "").strip())
    )


def _summarize_f9_rows(
    rows: list[dict[str, str]],
    f9_path: Path,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, dict[str, object]]]:
    convergence: dict[str, list[dict[str, object]]] = {"e3c": [], "e3d": []}
    sources: dict[str, dict[str, object]] = {}

    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    by_exp_rows: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        exp_id = row.get("experiment", "").strip()
        integ = row.get("integrator", "").strip()
        if not exp_id or not integ:
            raise ValueError(f"Baris pada {f9_path} kehilangan 'experiment' atau 'integrator'.")
        grouped.setdefault((exp_id, integ), []).append(row)
        by_exp_rows.setdefault(exp_id, []).append(row)

    for exp_id in ("e3c", "e3d"):
        exp_rows = by_exp_rows.get(exp_id)
        if not exp_rows:
            continue
        sources[exp_id] = {
            "derived_file": F9_FILENAME,
            "git_commits": _unique_commits(exp_rows),
            "n_records": len(exp_rows),
            "run_ids": _unique_ordered(exp_rows, "run_id"),
        }
        exp_entries: list[dict[str, object]] = []
        exp_integrators = sorted(
            {r["integrator"].strip() for r in exp_rows},
            key=_integrator_sort_key,
        )
        for integ in exp_integrators:
            grp = sorted(
                grouped[(exp_id, integ)],
                key=lambda r: _req_int(r.get("N"), "N", f9_path),
            )
            first_row = grp[0]
            finest = grp[-1]
            n_used_list: list[int] = []
            excluded_list: list[dict[str, object]] = []
            for pt in grp:
                n_pt = _req_int(pt.get("N"), "N", f9_path)
                inc = _opt_bool(pt.get("included_in_fit"))
                if inc is True:
                    n_used_list.append(n_pt)
                else:
                    excluded_list.append(
                        {
                            "N": n_pt,
                            "reason": pt.get("exclusion_reason", ""),
                            "e_glob": _opt_float(pt.get("e_glob")),
                            "termination_reason": pt.get("termination_reason", ""),
                        }
                    )

            exp_entries.append(
                {
                    "experiment": exp_id,
                    "orbit_type": first_row.get("orbit_type", ""),
                    "scenario": first_row.get("scenario", ""),
                    "k": _req_float(first_row.get("k"), "k", f9_path),
                    "integrator": integ,
                    "label": _integrator_label(integ),
                    "expected_order": _req_int(
                        first_row.get("expected_order"), "expected_order", f9_path
                    ),
                    "fit_status": first_row.get("fit_status", ""),
                    "p_observed": _opt_float(first_row.get("p_observed")),
                    "sigma_p": _opt_float(first_row.get("sigma_p")),
                    "fit_intercept": _opt_float(first_row.get("fit_intercept")),
                    "sigma_intercept": _opt_float(first_row.get("sigma_intercept")),
                    "within_order_tol": _opt_bool(first_row.get("within_order_tol")),
                    "n_points_total": _req_int(
                        first_row.get("n_points_total"), "n_points_total", f9_path
                    ),
                    "n_points_used": _req_int(
                        first_row.get("n_points_used"), "n_points_used", f9_path
                    ),
                    "n_points_excluded": _req_int(
                        first_row.get("n_points_excluded"), "n_points_excluded", f9_path
                    ),
                    "n_values_used": n_used_list,
                    "excluded_points": excluded_list,
                    "finest_N": _req_int(finest.get("N"), "N", f9_path),
                    "e_glob_finest": _opt_float(finest.get("e_glob")),
                    "max_abs_rel_eps_err_finest": _req_float(
                        finest.get("max_abs_rel_eps_err"), "max_abs_rel_eps_err", f9_path
                    ),
                    "p_max_pos": _opt_float(first_row.get("p_max_pos")),
                    "sigma_p_max_pos": _opt_float(first_row.get("sigma_p_max_pos")),
                    "calibration_note": first_row.get("calibration_note", ""),
                    "git_commits": _unique_commits(grp),
                    "run_ids": _unique_ordered(grp, "run_id"),
                }
            )
        convergence[exp_id] = exp_entries

    return convergence, sources


def _summarize_f3_rows(
    rows: list[dict[str, str]],
    f3_path: Path,
    f10_rows: list[dict[str, str]] | None,
) -> list[dict[str, object]]:
    pos_by_run: dict[str, tuple[float | None, float | None]] = {}
    if f10_rows:
        for row in f10_rows:
            rid = row.get("run_id", "").strip()
            if rid and rid not in pos_by_run:
                pos_by_run[rid] = (
                    _opt_float(row.get("max_pos_err_over_a")),
                    _opt_float(row.get("final_pos_err_over_a")),
                )

    by_run: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        rid = row.get("run_id", "").strip()
        if not rid:
            raise ValueError(f"Baris pada {f3_path} kehilangan 'run_id'.")
        by_run.setdefault(rid, []).append(row)

    out: list[dict[str, object]] = []
    for rid, grp in by_run.items():
        first_row = grp[0]
        integ = first_row.get("integrator", "").strip()
        t_orb = _opt_float(first_row.get("T_orbit_s"))
        t_stop_s = _req_float(first_row.get("t_stop_s"), "t_stop_s", f3_path)
        t_stop_orbits = None if (t_orb is None or t_orb <= 0.0) else t_stop_s / t_orb
        first_10 = _opt_float(first_row.get("first_10_orbits_max_abs_rel_eps_err"))
        last_10 = _opt_float(first_row.get("last_10_orbits_max_abs_rel_eps_err"))
        ratio = (
            None
            if (first_10 is None or last_10 is None or first_10 <= 0.0)
            else last_10 / first_10
        )
        max_pos_err, final_pos_err = pos_by_run.get(rid, (None, None))
        out.append(
            {
                "run_id": rid,
                "scenario": first_row.get("scenario", ""),
                "k": _req_float(first_row.get("k"), "k", f3_path),
                "integrator": integ,
                "label": _integrator_label(integ),
                "N": _req_int(first_row.get("N"), "N", f3_path),
                "termination_reason": first_row.get("termination_reason", ""),
                "t_stop_s": t_stop_s,
                "t_stop_orbits": t_stop_orbits,
                "escaped_at_s": _opt_float(first_row.get("escaped_at_s")),
                "escaped_at_orbits": _opt_float(first_row.get("escaped_at_orbits")),
                "annotation": first_row.get("annotation", ""),
                "max_abs_rel_eps_err": _req_float(
                    first_row.get("max_abs_rel_eps_err"), "max_abs_rel_eps_err", f3_path
                ),
                "max_abs_rel_h_err": _req_float(
                    first_row.get("max_abs_rel_h_err"), "max_abs_rel_h_err", f3_path
                ),
                "first_10_orbits_max_abs_rel_eps_err": first_10,
                "last_10_orbits_max_abs_rel_eps_err": last_10,
                "last_to_first_10_ratio": ratio,
                "abs_rel_eps_drift_slope_per_orbit": _opt_float(
                    first_row.get("abs_rel_eps_drift_slope_per_orbit")
                ),
                "max_pos_err_over_a": max_pos_err,
                "final_pos_err_over_a": final_pos_err,
                "git_commit": first_row.get("git_commit", "").strip(),
            }
        )

    out.sort(
        key=lambda item: (
            str(item["scenario"]),
            _integrator_sort_key(str(item["integrator"])),
            cast(int, item["N"]),
        )
    )
    return out


def _summarize_f6_rows(rows: list[dict[str, str]], f6_path: Path) -> list[dict[str, object]]:
    by_scen: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        scen = row.get("scenario", "").strip()
        if not scen:
            raise ValueError(f"Baris pada {f6_path} kehilangan 'scenario'.")
        by_scen.setdefault(scen, []).append(row)

    scenario_order = {"sun_earth": 0, "earth_leo": 1}
    sorted_scenarios = sorted(
        by_scen.keys(),
        key=lambda s: (scenario_order.get(s, 99), s),
    )

    out: list[dict[str, object]] = []
    for scen in sorted_scenarios:
        grp = by_scen[scen]
        first_row = grp[0]
        slope = _req_float(first_row.get("slope"), "slope", f6_path)
        sigma_slope = _req_float(first_row.get("sigma_slope"), "sigma_slope", f6_path)
        run_ids = list(
            dict.fromkeys(
                rid
                for row in grp
                for rid in (row.get("run_id_low", "").strip(), row.get("run_id_high", "").strip())
                if rid
            )
        )
        out.append(
            {
                "scenario": scen,
                "integrator": first_row.get("integrator", "").strip(),
                "n_points": len(grp),
                "N_low": _req_int(first_row.get("N_low"), "N_low", f6_path),
                "N_high": _req_int(first_row.get("N_high"), "N_high", f6_path),
                "slope": slope,
                "sigma_slope": sigma_slope,
                "slope_within_3sigma": abs(slope - 1.5) <= 3.0 * sigma_slope,
                "intercept": _req_float(first_row.get("intercept"), "intercept", f6_path),
                "sigma_intercept": _req_float(
                    first_row.get("sigma_intercept"), "sigma_intercept", f6_path
                ),
                "b_fixed_slope": _req_float(
                    first_row.get("b_fixed_slope"), "b_fixed_slope", f6_path
                ),
                "sigma_b_fixed_slope": _req_float(
                    first_row.get("sigma_b_fixed_slope"), "sigma_b_fixed_slope", f6_path
                ),
                "GM_ref": _req_float(first_row.get("GM_ref"), "GM_ref", f6_path),
                "GM_measured": _req_float(first_row.get("GM_measured"), "GM_measured", f6_path),
                "sigma_GM": _req_float(first_row.get("sigma_GM"), "sigma_GM", f6_path),
                "GM_rel_err": _req_float(first_row.get("GM_rel_err"), "GM_rel_err", f6_path),
                "unit_GM": "m^3 s^-2",
                "run_ids": run_ids,
                "git_commits": _unique_commits(grp),
            }
        )
    return out


def _summarize_f8_rows(rows: list[dict[str, str]], f8_path: Path) -> dict[str, list[dict[str, object]]]:
    search_rows = [row for row in rows if row.get("row_type", "").strip() == "search"]
    by_sub: dict[str, list[dict[str, object]]] = {}

    for row in search_rows:
        sub = row.get("sub_experiment", "").strip()
        if not sub:
            raise ValueError(f"Baris pencarian pada {f8_path} kehilangan 'sub_experiment'.")
        entry: dict[str, object] = {
            "sub_experiment": sub,
            "kind": row.get("kind", "").strip(),
            "scenario": row.get("scenario", "").strip(),
            "integrator": row.get("integrator", "").strip(),
            "N": _req_int(row.get("N"), "N", f8_path),
            "r_max_factor": _req_float(row.get("r_max_factor"), "r_max_factor", f8_path),
            "r_max_m": _req_float(row.get("r_max_m"), "r_max_m", f8_path),
            "k_true": _req_float(row.get("k_true"), "k_true", f8_path),
            "k_analytic": _req_float(row.get("k_analytic"), "k_analytic", f8_path),
            "k_num": _req_float(row.get("k_num"), "k_num", f8_path),
            "u_richardson": _opt_float(row.get("u_richardson")),
            "richardson_pair_N": _opt_int(row.get("richardson_pair_N")),
            "criteria_bias": _req_float(row.get("criteria_bias"), "criteria_bias", f8_path),
            "abs_criteria_bias": _req_float(
                row.get("abs_criteria_bias"), "abs_criteria_bias", f8_path
            ),
            "numerical_error": _req_float(row.get("numerical_error"), "numerical_error", f8_path),
            "abs_numerical_error": _req_float(
                row.get("abs_numerical_error"), "abs_numerical_error", f8_path
            ),
            "total_error": _req_float(row.get("total_error"), "total_error", f8_path),
            "abs_total_error": _req_float(
                row.get("abs_total_error"), "abs_total_error", f8_path
            ),
            "objective_value": _opt_float(row.get("objective_value")),
            "k_found_termination": row.get("k_found_termination", "").strip(),
            "run_id": row.get("run_id", "").strip(),
            "git_commit": row.get("git_commit", "").strip(),
        }
        by_sub.setdefault(sub, []).append(entry)

    for items in by_sub.values():
        items.sort(
            key=lambda item: (
                str(item["scenario"]),
                _integrator_sort_key(str(item["integrator"])),
                cast(float, item["r_max_factor"]),
                cast(int, item["N"]),
            )
        )

    ordered: dict[str, list[dict[str, object]]] = {}
    for key in ("e3b_1", "e3b_2", "e3b_3"):
        if key in by_sub:
            ordered[key] = by_sub[key]
    return ordered


def _summarize_validation_overview(
    derived_dir: Path,
    sources: dict[str, dict[str, object]],
    all_commits: set[str],
) -> dict[str, object]:
    overview: dict[str, object] = {}

    f1_path = derived_dir / F1_FILENAME
    if f1_path.is_file():
        f1_rows = _read_csv_dicts(f1_path)
        by_run_f1: dict[str, list[dict[str, str]]] = {}
        for r in f1_rows:
            by_run_f1.setdefault(r["run_id"], []).append(r)
        all_commits.update(_unique_commits(f1_rows))
        run_ids_f1 = list(by_run_f1.keys())
        sources["e1a"] = {
            "derived_file": F1_FILENAME,
            "git_commits": _unique_commits(f1_rows),
            "n_records": len(run_ids_f1),
            "run_ids": run_ids_f1,
        }
        n_match = 0
        closures: list[float] = []
        collisions: list[str] = []
        parabolic_runs: list[str] = []
        for rid, grp in by_run_f1.items():
            first_row = grp[0]
            if first_row.get("orbit_class_analytic") == first_row.get("orbit_class_numeric"):
                n_match += 1
            if first_row.get("termination_reason") == "collision":
                collisions.append(rid)
            if first_row.get("orbit_class_analytic") == "parabolic":
                parabolic_runs.append(rid)
            c_err = _opt_float(first_row.get("closure_err_over_r0"))
            if c_err is not None:
                closures.append(c_err)
        overview["e1a"] = {
            "n_runs": len(run_ids_f1),
            "n_classification_matches": n_match,
            "max_closure_err_over_r0": max(closures) if closures else None,
            "collision_runs": collisions,
            "parabolic_runs": parabolic_runs,
        }

    f2_path = derived_dir / F2_FILENAME
    if f2_path.is_file():
        f2_rows = _read_csv_dicts(f2_path)
        by_run_f2: dict[str, list[dict[str, str]]] = {}
        for r in f2_rows:
            by_run_f2.setdefault(r["run_id"], []).append(r)
        all_commits.update(_unique_commits(f2_rows))
        run_ids_f2 = list(by_run_f2.keys())
        sources["e1b"] = {
            "derived_file": F2_FILENAME,
            "git_commits": _unique_commits(f2_rows),
            "n_records": len(run_ids_f2),
            "run_ids": run_ids_f2,
        }
        e1b_entries: list[dict[str, object]] = []
        for rid, grp in by_run_f2.items():
            first_row = grp[0]
            rel_eps_vals = [_req_float(r.get("rel_eps_err"), "rel_eps_err", f2_path) for r in grp]
            pos_vals = [_req_float(r.get("pos_err_over_a"), "pos_err_over_a", f2_path) for r in grp]
            e1b_entries.append(
                {
                    "run_id": rid,
                    "integrator": first_row.get("integrator", "").strip(),
                    "final_rel_eps_err": rel_eps_vals[-1],
                    "max_abs_rel_eps_err": max(abs(v) for v in rel_eps_vals),
                    "max_pos_err_over_a": max(pos_vals),
                }
            )
        e1b_entries.sort(key=lambda item: _integrator_sort_key(str(item["integrator"])))
        overview["e1b"] = {"n_runs": len(e1b_entries), "integrators": e1b_entries}

    f4_path = derived_dir / F4_FILENAME
    if f4_path.is_file():
        f4_rows = _read_csv_dicts(f4_path)
        by_run_f4: dict[str, dict[str, str]] = {}
        for r in f4_rows:
            by_run_f4.setdefault(r["run_id"], r)
        all_commits.update(_unique_commits(f4_rows))
        run_ids_f4 = list(by_run_f4.keys())
        sources["e2b"] = {
            "derived_file": F4_FILENAME,
            "git_commits": _unique_commits(f4_rows),
            "n_records": len(run_ids_f4),
            "run_ids": run_ids_f4,
        }
        conic_vals = [
            _req_float(r.get("max_abs_conic_residual_over_p"), "max_abs_conic_residual_over_p", f4_path)
            for r in by_run_f4.values()
        ]
        conic_osc_vals = [
            _req_float(
                r.get("max_abs_conic_residual_osc_omega_over_p"),
                "max_abs_conic_residual_osc_omega_over_p",
                f4_path,
            )
            for r in by_run_f4.values()
        ]
        notes_f4 = sorted(
            {
                f"{rid}: {r['calibration_note']}"
                for rid, r in by_run_f4.items()
                if r.get("calibration_note", "").strip()
            }
        )
        overview["e2b"] = {
            "n_runs": len(run_ids_f4),
            "n_meets_target_conic": sum(
                1 for r in by_run_f4.values() if _opt_bool(r.get("meets_target_conic")) is True
            ),
            "n_meets_target_osculating": sum(
                1 for r in by_run_f4.values() if _opt_bool(r.get("meets_target_osculating")) is True
            ),
            "max_abs_conic_residual_over_p": max(conic_vals),
            "max_abs_conic_residual_osc_omega_over_p": max(conic_osc_vals),
            "calibration_notes": notes_f4,
        }

    f5_path = derived_dir / F5_FILENAME
    if f5_path.is_file():
        f5_rows = _read_csv_dicts(f5_path)
        all_commits.update(_unique_commits(f5_rows))
        step_by_run: dict[str, dict[str, str]] = {}
        sector_rows: list[dict[str, str]] = []
        for r in f5_rows:
            rt = r.get("row_type", "").strip()
            if rt == "step":
                step_by_run.setdefault(r["run_id"], r)
            elif rt == "sector":
                sector_rows.append(r)
        run_ids_f5 = list(step_by_run.keys())
        sources["e2c"] = {
            "derived_file": F5_FILENAME,
            "git_commits": _unique_commits(f5_rows),
            "n_records": len(run_ids_f5),
            "run_ids": run_ids_f5,
        }
        e2c_entries = [
            {
                "run_id": rid,
                "integrator": r.get("integrator", "").strip(),
                "max_abs_rel_dA_dt_err": _req_float(
                    r.get("max_abs_rel_dA_dt_err"), "max_abs_rel_dA_dt_err", f5_path
                ),
            }
            for rid, r in step_by_run.items()
        ]
        e2c_entries.sort(key=lambda item: _integrator_sort_key(str(item["integrator"])))
        sector_errs = [
            abs(_req_float(r.get("sector_area_rel_err"), "sector_area_rel_err", f5_path))
            for r in sector_rows
        ]
        overview["e2c"] = {
            "n_runs": len(e2c_entries),
            "n_sectors": len(sector_rows),
            "max_abs_sector_area_rel_err": max(sector_errs) if sector_errs else None,
            "integrators": e2c_entries,
        }

    f7_path = derived_dir / F7_FILENAME
    if f7_path.is_file():
        f7_rows = _read_csv_dicts(f7_path)
        sim_rows = [r for r in f7_rows if r.get("row_type", "").strip() == "simulation"]
        all_commits.update(_unique_commits(f7_rows))
        run_ids_f7 = [r["run_id"] for r in sim_rows if r.get("run_id")]
        sources["e3a"] = {
            "derived_file": F7_FILENAME,
            "git_commits": _unique_commits(f7_rows),
            "n_records": len(sim_rows),
            "run_ids": run_ids_f7,
        }
        sqrt2 = math.sqrt(2.0)
        sub_par = [
            _req_float(r.get("eps_sim_J_kg"), "eps_sim_J_kg", f7_path)
            for r in sim_rows
            if _req_float(r.get("k"), "k", f7_path) < sqrt2 - 1e-12
        ]
        sup_par = [
            _req_float(r.get("eps_sim_J_kg"), "eps_sim_J_kg", f7_path)
            for r in sim_rows
            if _req_float(r.get("k"), "k", f7_path) > sqrt2 + 1e-12
        ]
        eps_sign_ok = (
            bool(sub_par)
            and bool(sup_par)
            and all(v < 0.0 for v in sub_par)
            and all(v > 0.0 for v in sup_par)
        )
        max_res = max(
            _req_float(r.get("max_abs_rel_residual"), "max_abs_rel_residual", f7_path)
            for r in sim_rows
        )
        overview["e3a"] = {
            "n_runs": len(sim_rows),
            "n_meets_target": sum(
                1 for r in sim_rows if _opt_bool(r.get("meets_target")) is True
            ),
            "max_abs_rel_residual": max_res,
            "eps_changes_sign_at_sqrt2": eps_sign_ok,
        }

    return overview


def _md_sci(val: object, digits: int = 3) -> str:
    if val is None:
        return "—"
    num = float(cast(float | int, val))
    if num == 0.0:
        return "0"
    return f"{num:.{digits}e}"


def _md_pm(val: object, err: object, *, val_fmt: str = ".4f", err_fmt: str = ".4f") -> str:
    if val is None:
        return "—"
    v = float(cast(float | int, val))
    if err is None:
        return format(v, val_fmt)
    u = float(cast(float | int, err))
    return f"{format(v, val_fmt)} ± {format(u, err_fmt)}"


def _format_metadata_traceability(exp_id: str, run_ids: Sequence[str]) -> str:
    if exp_id == "e3b":
        if not run_ids:
            return "`runs/e3b__searches.json`"
        if len(run_ids) <= 2:
            joined = ", ".join(f"`{rid}`" for rid in run_ids)
            return f"`runs/e3b__searches.json` ({joined})"
        return f"`runs/e3b__searches.json` (`{run_ids[0]}` … `{run_ids[-1]}`, {len(run_ids)} run)"
    if not run_ids:
        return "—"
    if len(run_ids) <= 2:
        return ", ".join(f"`runs/{rid}/meta.json`" for rid in run_ids)
    return f"`runs/{run_ids[0]}/meta.json` … `runs/{run_ids[-1]}/meta.json` ({len(run_ids)} berkas)"


def _render_summary_markdown(
    *,
    orbitsim_version: str,
    generated_at: str,
    git_commit: str,
    git_dirty: bool,
    source_commits: list[str],
    sources: dict[str, dict[str, object]],
    convergence: dict[str, list[dict[str, object]]],
    conservation_e2a: list[dict[str, object]],
    kepler3_e2d: list[dict[str, object]],
    e3b: dict[str, list[dict[str, object]]],
    validation_overview: dict[str, object],
) -> str:
    lines: list[str] = [
        "# Tabel Ringkasan Terpadu Hasil Simulasi Orbit (`orbitsim`)",
        "",
        f"- **Versi**: `{orbitsim_version}`",
        f"- **Waktu pembuatan (UTC)**: `{generated_at}`",
        f"- **Commit repositori saat ini**: `{git_commit}` (`dirty={git_dirty}`)",
        f"- **Commit sumber data**: {', '.join(f'`{c}`' for c in source_commits) if source_commits else '—'}",
        "- **Catatan ketidakpastian konstanta (PRD §6.3)**: ketidakpastian relatif `GM` acuan (~10⁻¹⁰) diabaikan.",
        "",
    ]

    conv_rows = [*convergence.get("e3c", []), *convergence.get("e3d", [])]
    if conv_rows:
        lines.extend(
            [
                "## 1. Uji Konvergensi Langkah Waktu Δt (E3c & E3d)",
                "",
                "| Eksperimen | Lintasan | Integrator | Orde teoretis | Orde teramati `p ± σ_p` | Status | Titik dipakai | Titik dikecualikan (alasan) | `maks \\|δε\\|` (N terbesar) | Catatan |",
                "|---|---|---|---:|---|---|---:|---|---:|---|",
            ]
        )
        orbit_labels = {
            "circular": "Orbit lingkaran",
            "elliptic": "Orbit elips",
            "parabolic": "Lintasan parabola",
            "hyperbolic": "Lintasan hiperbola",
        }
        reason_labels = {
            "non_asymptotic": "non-asimtotik (> 10⁻¹)",
            "round_off_floor": "lantai round-off (< 10⁻¹¹)",
            "early_termination": "henti dini",
        }
        for item in conv_rows:
            exp_id = str(item["experiment"]).upper()
            orbit_name = orbit_labels.get(str(item["orbit_type"]), str(item["orbit_type"]))
            k_val = float(cast(float | int, item["k"]))
            orbit_lbl = f"{orbit_name} (`k = {k_val:g}`)"
            p_str = _md_pm(item["p_observed"], item["sigma_p"], val_fmt=".4f", err_fmt=".4f")
            excl_pts = cast(list[dict[str, object]], item["excluded_points"])
            excl_str = (
                "; ".join(
                    f"N={pt['N']} ({reason_labels.get(str(pt['reason']), str(pt['reason']))})"
                    for pt in excl_pts
                )
                if excl_pts
                else "—"
            )
            note = str(item["calibration_note"]) or "—"
            lines.append(
                f"| `{exp_id}` | {orbit_lbl} | {item['label']} (`{item['integrator']}`) | "
                f"{item['expected_order']} | {p_str} | `{item['fit_status']}` | "
                f"{item['n_points_used']}/{item['n_points_total']} | {excl_str} | "
                f"{_md_sci(item['max_abs_rel_eps_err_finest'])} | {note} |"
            )
        lines.append("")

    if conservation_e2a:
        lines.extend(
            [
                "## 2. Kekekalan Energi Mekanik Spesifik dan Momentum Sudut Spesifik Jangka Panjang (E2a)",
                "",
                "| Integrator | Skenario | `N` | `maks \\|δε\\|` | `maks \\|δh\\|` | Rasio 10 `T_orbit` akhir/awal | Kemiringan drift `\\|δε\\|` (`orbit⁻¹`) | Status berhenti |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for item in conservation_e2a:
            status = str(item["termination_reason"])
            if item["annotation"]:
                status = f"`{status}` ({item['annotation']})"
            else:
                status = f"`{status}`"
            ratio = (
                f"{float(cast(float, item['last_to_first_10_ratio'])):.3f}"
                if item["last_to_first_10_ratio"] is not None
                else "—"
            )
            lines.append(
                f"| {item['label']} (`{item['integrator']}`) | `{item['scenario']}` | {item['N']} | "
                f"{_md_sci(item['max_abs_rel_eps_err'])} | {_md_sci(item['max_abs_rel_h_err'])} | "
                f"{ratio} | {_md_sci(item['abs_rel_eps_drift_slope_per_orbit'])} | {status} |"
            )
        lines.append("")

    if kepler3_e2d:
        lines.extend(
            [
                "## 3. Hukum Kepler III & Pengukuran Parameter Gravitasi `GM` (E2d)",
                "",
                "| Skenario | Jumlah orbit | `N` (Richardson) | Kemiringan `s ± σ_s` | `1,5` dalam `±3σ_s`? | `GM` terukur `± σ_GM` (m³ s⁻²) | `GM` acuan (m³ s⁻²) | Galat relatif `GM` |",
                "|---|---:|---|---|---:|---|---|---:|",
            ]
        )
        for item in kepler3_e2d:
            s_str = _md_pm(item["slope"], item["sigma_slope"], val_fmt=".6f", err_fmt=".2e")
            gm_str = _md_pm(item["GM_measured"], item["sigma_GM"], val_fmt=".6e", err_fmt=".2e")
            within_str = "ya" if item["slope_within_3sigma"] else "tidak"
            lines.append(
                f"| `{item['scenario']}` | {item['n_points']} | `{item['N_low']} / {item['N_high']}` | "
                f"{s_str} | {within_str} | {gm_str} | {_md_sci(item['GM_ref'], digits=6)} | "
                f"{_md_sci(item['GM_rel_err'])} |"
            )
        lines.append("")

    if e3b:
        lines.append("## 4. Pencarian Kondisi Awal Numerik (E3b)")
        lines.append("")
        if "e3b_1" in e3b:
            lines.extend(
                [
                    "### E3b-1 — Pencarian Orbit Lingkaran (`k_lingkar ± u`)",
                    "",
                    "| `N` | `k_lingkar ± u` | `\\|k_lingkar − 1\\|` | Nilai objektif `(r_maks,run − r_min,run)/r₀` |",
                    "|---:|---|---:|---:|",
                ]
            )
            for item in e3b["e3b_1"]:
                k_pm = _md_pm(item["k_num"], item["u_richardson"], val_fmt=".8f", err_fmt=".2e")
                lines.append(
                    f"| {item['N']} | {k_pm} | {_md_sci(item['abs_numerical_error'])} | "
                    f"{_md_sci(item['objective_value'])} |"
                )
            lines.append("")

        if "e3b_2" in e3b:
            lines.extend(
                [
                    "### E3b-2 — Ambang Lepas Terukur `k* ± u` terhadap `N`",
                    "",
                    "| `N` | `r_maks / r₀` | `k*_num ± u` | `k*_ana(r_maks)` | Galat numerik `k*_num − k*_ana` | Bias kriteria `k*_ana − √2` |",
                    "|---:|---:|---|---:|---:|---:|",
                ]
            )
            for item in e3b["e3b_2"]:
                k_pm = _md_pm(item["k_num"], item["u_richardson"], val_fmt=".8f", err_fmt=".2e")
                lines.append(
                    f"| {item['N']} | {float(cast(float, item['r_max_factor'])):g} | {k_pm} | "
                    f"{float(cast(float, item['k_analytic'])):.8f} | {_md_sci(item['numerical_error'])} | "
                    f"{_md_sci(item['criteria_bias'])} |"
                )
            lines.append("")

        if "e3b_3" in e3b:
            lines.extend(
                [
                    "### E3b-3 — Pemisahan Bias Kriteria vs Galat Numerik terhadap `r_maks`",
                    "",
                    "| `r_maks / r₀` | `N` | `k*_num ± u` | `k*_ana(r_maks)` | Bias kriteria (`k*_ana − √2`) | Galat numerik (`k*_num − k*_ana`) | Galat total (`k*_num − √2`) |",
                    "|---:|---:|---|---:|---:|---:|---:|",
                ]
            )
            for item in e3b["e3b_3"]:
                k_pm = _md_pm(item["k_num"], item["u_richardson"], val_fmt=".8f", err_fmt=".2e")
                lines.append(
                    f"| {float(cast(float, item['r_max_factor'])):g} | {item['N']} | {k_pm} | "
                    f"{float(cast(float, item['k_analytic'])):.8f} | {_md_sci(item['criteria_bias'])} | "
                    f"{_md_sci(item['numerical_error'])} | {_md_sci(item['total_error'])} |"
                )
            lines.append("")

    if validation_overview:
        lines.extend(
            [
                "## 5. Ringkasan Validasi Tambahan (E1 & E2b–E3a)",
                "",
                "| Eksperimen | Berkas turunan | Metrik kunci |",
                "|---|---|---|",
            ]
        )
        if "e1a" in validation_overview:
            d1 = cast(dict[str, object], validation_overview["e1a"])
            lines.append(
                f"| `E1a` | `F1.csv` | {d1['n_classification_matches']}/{d1['n_runs']} cocok klasifikasi; "
                f"`maks \\|r(T_orbit) − r(0)\\|/r₀` = {_md_sci(d1['max_closure_err_over_r0'])} |"
            )
        if "e1b" in validation_overview:
            d1b = cast(dict[str, object], validation_overview["e1b"])
            ints_1b = cast(list[dict[str, object]], d1b["integrators"])
            desc_1b = "; ".join(
                f"`{row['integrator']}`: `maks \\|δε\\|`={_md_sci(row['max_abs_rel_eps_err'])}"
                for row in ints_1b
            )
            lines.append(f"| `E1b` | `F2.csv` | {desc_1b} |")
        if "e2b" in validation_overview:
            d2b = cast(dict[str, object], validation_overview["e2b"])
            lines.append(
                f"| `E2b` | `F4.csv` | {d2b['n_meets_target_osculating']}/{d2b['n_runs']} lolos elemen oskulasi `< 10⁻³`; "
                f"`maks \\|Δr/p\\|` (`ω` oskulasi) = {_md_sci(d2b['max_abs_conic_residual_osc_omega_over_p'])} |"
            )
        if "e2c" in validation_overview:
            d2c = cast(dict[str, object], validation_overview["e2c"])
            ints_2c = cast(list[dict[str, object]], d2c["integrators"])
            desc_2c = "; ".join(
                f"`{row['integrator']}`: `maks \\|δ(dA/dt)\\|`={_md_sci(row['max_abs_rel_dA_dt_err'])}"
                for row in ints_2c
            )
            lines.append(
                f"| `E2c` | `F5.csv` | {d2c['n_sectors']} juring (`maks \\|δA\\|` = {_md_sci(d2c['max_abs_sector_area_rel_err'])}); {desc_2c} |"
            )
        if "e3a" in validation_overview:
            d3a = cast(dict[str, object], validation_overview["e3a"])
            lines.append(
                f"| `E3a` | `F7.csv` | {d3a['n_meets_target']}/{d3a['n_runs']} lolos target `< 10⁻³`; "
                f"`maks \\|res_rel\\|` = {_md_sci(d3a['max_abs_rel_residual'])}; pergantian tanda `ε` di `√2`: "
                f"{'ya' if d3a['eps_changes_sign_at_sqrt2'] else 'tidak'} |"
            )
        lines.append("")

    if sources:
        lines.extend(
            [
                "## 6. Keterlacakan Berkas Sumber Data Turunan",
                "",
                "| Eksperimen | Berkas turunan | Jumlah run/entri | Referensi metadata (`run_id` / berkas) | Commit git sumber |",
                "|---|---|---:|---|---|",
            ]
        )
        order_exp = ("e1a", "e1b", "e2a", "e2b", "e2c", "e2d", "e3a", "e3b", "e3c", "e3d")
        for exp_id in order_exp:
            if exp_id not in sources:
                continue
            src = sources[exp_id]
            commits = cast(list[str], src["git_commits"])
            commit_str = ", ".join(f"`{c}`" for c in commits) if commits else "—"
            meta_ref = _format_metadata_traceability(
                exp_id,
                cast(Sequence[str], src.get("run_ids", ())),
            )
            lines.append(
                f"| `{exp_id.upper()}` | `{src['derived_file']}` | {src['n_records']} | "
                f"{meta_ref} | {commit_str} |"
            )
        lines.append("")

    return "\n".join(lines)


def generate_summary(*, data_dir: Path | str = Path("data")) -> SummaryAnalysisResult:
    """Agregasi seluruh data turunan E1-E3 menjadi summary.json dan summary.md."""
    root = Path(data_dir)
    derived_dir = root / DERIVED_SUBDIR
    if not derived_dir.is_dir():
        raise FileNotFoundError(
            f"Direktori data turunan tidak ditemukan di {derived_dir}. "
            "Jalankan 'orbitsim analyze' terlebih dahulu."
        )

    sources: dict[str, dict[str, object]] = {}
    all_commits: set[str] = set()

    f9_path = derived_dir / F9_FILENAME
    convergence: dict[str, list[dict[str, object]]] = {"e3c": [], "e3d": []}
    if f9_path.is_file():
        f9_rows = _read_csv_dicts(f9_path)
        all_commits.update(_unique_commits(f9_rows))
        convergence, f9_sources = _summarize_f9_rows(f9_rows, f9_path)
        sources.update(f9_sources)

    f3_path = derived_dir / F3_FILENAME
    f10_path = derived_dir / F10_FILENAME
    conservation_e2a: list[dict[str, object]] = []
    if f3_path.is_file():
        f3_rows = _read_csv_dicts(f3_path)
        f10_rows = _read_csv_dicts(f10_path) if f10_path.is_file() else None
        all_commits.update(_unique_commits(f3_rows))
        if f10_rows:
            all_commits.update(_unique_commits(f10_rows))
        conservation_e2a = _summarize_f3_rows(f3_rows, f3_path, f10_rows)
        sources["e2a"] = {
            "derived_file": f"{F3_FILENAME}, {F10_FILENAME}" if f10_rows else F3_FILENAME,
            "git_commits": _unique_commits([*f3_rows, *(f10_rows or [])]),
            "n_records": len(conservation_e2a),
            "run_ids": [str(item["run_id"]) for item in conservation_e2a],
        }

    f6_path = derived_dir / F6_FILENAME
    kepler3_e2d: list[dict[str, object]] = []
    if f6_path.is_file():
        f6_rows = _read_csv_dicts(f6_path)
        all_commits.update(_unique_commits(f6_rows))
        kepler3_e2d = _summarize_f6_rows(f6_rows, f6_path)
        sources["e2d"] = {
            "derived_file": F6_FILENAME,
            "git_commits": _unique_commits(f6_rows),
            "n_records": len(f6_rows),
            "run_ids": [rid for item in kepler3_e2d for rid in cast(list[str], item["run_ids"])],
        }

    f8_path = derived_dir / F8_FILENAME
    e3b_summary: dict[str, list[dict[str, object]]] = {}
    if f8_path.is_file():
        f8_rows = _read_csv_dicts(f8_path)
        all_commits.update(_unique_commits(f8_rows))
        e3b_summary = _summarize_f8_rows(f8_rows, f8_path)
        search_only = [r for r in f8_rows if r.get("row_type", "").strip() == "search"]
        sources["e3b"] = {
            "derived_file": F8_FILENAME,
            "git_commits": _unique_commits(f8_rows),
            "n_records": len(search_only),
            "run_ids": _unique_ordered(search_only, "run_id"),
        }

    validation_overview = _summarize_validation_overview(derived_dir, sources, all_commits)

    if not sources:
        raise FileNotFoundError(
            f"Tidak ditemukan berkas data turunan (F1.csv..F10.csv) di {derived_dir}."
        )

    git_commit, git_dirty = get_git_provenance()
    generated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    source_commits = sorted(all_commits)
    exp_order = ("e1a", "e1b", "e2a", "e2b", "e2c", "e2d", "e3a", "e3b", "e3c", "e3d")
    available_experiments = [exp for exp in exp_order if exp in sources]

    provenance: dict[str, object] = {
        "orbitsim_version": __version__,
        "generated_at": generated_at,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "source_commits": source_commits,
        "available_experiments": available_experiments,
        "sources": sources,
    }

    payload: dict[str, object] = {
        "provenance": provenance,
        "constants_uncertainty_note": "Ketidakpastian relatif GM acuan (~1e-10) disebutkan dan diabaikan sesuai PRD 6.3.",
        "convergence": convergence,
        "conservation_e2a": conservation_e2a,
        "kepler3_e2d": kepler3_e2d,
        "initial_condition_search_e3b": e3b_summary,
        "validation_overview": validation_overview,
    }

    summary_json_path = derived_dir / SUMMARY_JSON_FILENAME
    summary_md_path = derived_dir / SUMMARY_MD_FILENAME

    summary_json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary_md_path.write_text(
        _render_summary_markdown(
            orbitsim_version=__version__,
            generated_at=generated_at,
            git_commit=git_commit,
            git_dirty=git_dirty,
            source_commits=source_commits,
            sources=sources,
            convergence=convergence,
            conservation_e2a=conservation_e2a,
            kepler3_e2d=kepler3_e2d,
            e3b=e3b_summary,
            validation_overview=validation_overview,
        ),
        encoding="utf-8",
    )

    return SummaryAnalysisResult(
        experiment="summary",
        summary_json=summary_json_path,
        summary_md=summary_md_path,
        payload=payload,
    )


def _run_e1a(data_dir: Path) -> AnalysisResult:
    return analyze_e1a(data_dir=data_dir)


def _run_e1b(data_dir: Path) -> AnalysisResult:
    return analyze_e1b(data_dir=data_dir)


def _run_e2a(data_dir: Path) -> AnalysisResult:
    return analyze_e2a(data_dir=data_dir)


def _run_e2b(data_dir: Path) -> AnalysisResult:
    return analyze_e2b(data_dir=data_dir)


def _run_e2c(data_dir: Path) -> AnalysisResult:
    return analyze_e2c(data_dir=data_dir)


def _run_e2d(data_dir: Path) -> AnalysisResult:
    return analyze_e2d(data_dir=data_dir)


def _run_e3a(data_dir: Path) -> AnalysisResult:
    return analyze_e3a(data_dir=data_dir)


def _run_e3b(data_dir: Path) -> AnalysisResult:
    return analyze_e3b(data_dir=data_dir)


def _run_e3c(data_dir: Path) -> AnalysisResult:
    return analyze_e3c(data_dir=data_dir)


def _run_e3d(data_dir: Path) -> AnalysisResult:
    return analyze_e3d(data_dir=data_dir)


def _has_e2b_inputs(root: Path) -> bool:
    for exp_id in _E2B_SOURCE_EXPERIMENTS:
        for run_dir in list_runs(data_dir=root, experiment=exp_id):
            meta_path = run_dir / METADATA_FILENAME
            if not meta_path.is_file():
                continue
            raw_meta: object = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(raw_meta, dict):
                continue
            analytic = raw_meta.get("analytic")
            orbit_class = analytic.get("orbit_class") if isinstance(analytic, dict) else None
            if _is_bound_noncollision_orbit(orbit_class, raw_meta.get("termination_reason")):
                return True
    return False


_ANALYZERS: Mapping[str, Callable[[Path], AnalysisResult]] = MappingProxyType(
    {
        "e1a": _run_e1a,
        "e1b": _run_e1b,
        "e2a": _run_e2a,
        "e2b": _run_e2b,
        "e2c": _run_e2c,
        "e2d": _run_e2d,
        "e3a": _run_e3a,
        "e3b": _run_e3b,
        "e3c": _run_e3c,
        "e3d": _run_e3d,
    }
)

SUPPORTED_EXPERIMENTS: tuple[str, ...] = tuple(_ANALYZERS.keys())


def analyze_experiment(
    target: str,
    *,
    data_dir: Path | str = Path("data"),
) -> list[AnalysisResult]:
    """Jalankan analisis untuk satu eksperimen, 'summary', atau 'all'."""
    key = target.strip().lower()
    root = Path(data_dir)

    if key in _ANALYZERS:
        return [_ANALYZERS[key](root)]

    if key == "summary":
        return [generate_summary(data_dir=root)]

    if key == "all":
        results: list[AnalysisResult] = []
        convergence_sections: list[
            tuple[list[ConvergencePoint], list[ConvergenceIntegratorSummary]]
        ] = []
        f9_csv = root / DERIVED_SUBDIR / F9_FILENAME

        for exp_id, analyzer in _ANALYZERS.items():
            if exp_id == "e2b":
                if _has_e2b_inputs(root):
                    results.append(analyzer(root))
            elif exp_id == "e3b":
                if search_results_path("e3b", data_dir=root).is_file():
                    results.append(analyzer(root))
            elif exp_id in {"e3c", "e3d"}:
                if list_runs(data_dir=root, experiment=exp_id):
                    pts, sums = _compute_convergence_experiment(root, exp_id)
                    convergence_sections.append((pts, sums))
                    results.append(
                        ConvergenceAnalysisResult(
                            experiment=exp_id,
                            derived_csv=f9_csv,
                            points=tuple(pts),
                            integrators=tuple(sums),
                        )
                    )
            else:
                if list_runs(data_dir=root, experiment=exp_id):
                    results.append(analyzer(root))

        if convergence_sections:
            _write_f9_csv(f9_csv, convergence_sections)

        if not results:
            raise FileNotFoundError(
                f"Tidak ada data mentah eksperimen yang siap dianalisis di {root / 'runs'}."
            )
        results.append(generate_summary(data_dir=root))
        return results

    available = ", ".join((*SUPPORTED_EXPERIMENTS, "summary", "all"))
    raise ValueError(
        f"Target eksperimen tidak dikenal: {target!r}. Pilihan tersedia: {available}."
    )


__all__ = [
    "CIRCULAR_TOL",
    "CONVERGENCE_MIN_POINTS",
    "CONVERGENCE_ORDER_TOL",
    "CONVERGENCE_ROUND_OFF_FLOOR",
    "CONVERGENCE_UPPER_ERR_LIMIT",
    "E2B_CONIC_TARGET",
    "E2B_OSCULATING_TARGET",
    "E3A_RESIDUAL_TARGET",
    "F1_COLUMNS",
    "F1_FILENAME",
    "F2_COLUMNS",
    "F2_FILENAME",
    "F3_COLUMNS",
    "F3_FILENAME",
    "F4_COLUMNS",
    "F4_FILENAME",
    "F5_COLUMNS",
    "F5_FILENAME",
    "F6_COLUMNS",
    "F6_FILENAME",
    "F7_COLUMNS",
    "F7_FILENAME",
    "F8_COLUMNS",
    "F8_FILENAME",
    "F9_COLUMNS",
    "F9_FILENAME",
    "F10_COLUMNS",
    "F10_FILENAME",
    "KEPLER2_SECTOR_COUNT",
    "PARABOLIC_ENERGY_TOL",
    "SUMMARY_JSON_FILENAME",
    "SUMMARY_MD_FILENAME",
    "SUPPORTED_EXPERIMENTS",
    "AnalysisResult",
    "ConvergenceAnalysisResult",
    "ConvergenceExclusionReason",
    "ConvergenceFitResult",
    "ConvergenceIntegratorSummary",
    "ConvergencePoint",
    "ConvergencePointFilter",
    "ConvergenceStatus",
    "E1aAnalysisResult",
    "E1aRunSummary",
    "E1bAnalysisResult",
    "E1bRunSummary",
    "E2aAnalysisResult",
    "E2aRunSummary",
    "E2bAnalysisResult",
    "E2bRunSummary",
    "E2cAnalysisResult",
    "E2cRunSummary",
    "E2cSectorSummary",
    "E2dAnalysisResult",
    "E2dOrbitPoint",
    "E2dScenarioSummary",
    "E3aAnalysisResult",
    "E3aRunSummary",
    "E3bAnalysisResult",
    "E3bSearchSummary",
    "SummaryAnalysisResult",
    "analyze_e1a",
    "analyze_e1b",
    "analyze_e2a",
    "analyze_e2b",
    "analyze_e2c",
    "analyze_e2d",
    "analyze_e3a",
    "analyze_e3b",
    "analyze_e3c",
    "analyze_e3d",
    "analyze_experiment",
    "classify_trajectory_numeric",
    "closure_error_at_orbit",
    "compute_equal_time_sectors",
    "compute_sector_velocities",
    "find_positive_x_upward_crossings",
    "fit_convergence_order",
    "fixed_slope_intercept_with_stderr",
    "generate_summary",
    "linear_regression_with_stderr",
    "measure_orbital_period",
    "relative_angular_momentum_error",
    "relative_energy_error",
]
