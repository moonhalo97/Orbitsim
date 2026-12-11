"""Pengujian Seam 2 untuk tahap analisis dari data mentah saja (F1–F6 dan F10)."""

from __future__ import annotations

import ast
import csv
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import orbitsim.analysis as analysis_mod
from orbitsim.analysis import (
    CONVERGENCE_MIN_POINTS,
    CONVERGENCE_ROUND_OFF_FLOOR,
    CONVERGENCE_UPPER_ERR_LIMIT,
    F1_COLUMNS,
    F2_COLUMNS,
    F3_COLUMNS,
    F4_COLUMNS,
    F5_COLUMNS,
    F6_COLUMNS,
    F7_COLUMNS,
    F8_COLUMNS,
    F9_COLUMNS,
    F10_COLUMNS,
    SUMMARY_JSON_FILENAME,
    SUMMARY_MD_FILENAME,
    SUPPORTED_EXPERIMENTS,
    ConvergenceAnalysisResult,
    ConvergenceFitResult,
    E1aAnalysisResult,
    E1bAnalysisResult,
    E2aAnalysisResult,
    E2bAnalysisResult,
    E2cAnalysisResult,
    E2dAnalysisResult,
    E3aAnalysisResult,
    E3bAnalysisResult,
    SummaryAnalysisResult,
    analyze_e1a,
    analyze_e1b,
    analyze_e2a,
    analyze_e2b,
    analyze_e2c,
    analyze_e2d,
    analyze_e3a,
    analyze_e3b,
    analyze_e3c,
    analyze_e3d,
    analyze_experiment,
    find_positive_x_upward_crossings,
    fit_convergence_order,
    fixed_slope_intercept_with_stderr,
    generate_summary,
    linear_regression_with_stderr,
    measure_orbital_period,
    relative_energy_error,
)
from orbitsim.constants import SUN_EARTH
from orbitsim.experiment import run_experiment
from orbitsim.initial_conditions import escape_k_threshold, make_initial_condition
from orbitsim.integrators import IntegratorName
from orbitsim.io import TRAJECTORY_FILENAME, TerminationReason, search_results_path

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1] / "experiments"


def test_analysis_module_does_not_import_simulate_or_experiment() -> None:
    """Pastikan isolasi ADR 0003: modul analisis tidak bergantung pada mesin simulasi."""
    source_path = Path(analysis_mod.__file__).resolve()
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)

    assert not any(
        mod in {"orbitsim.simulate", "orbitsim.experiment", "simulate", "experiment"}
        for mod in imported
    )


def test_relative_energy_error_uses_gm_over_r0_scale_for_parabola() -> None:
    eps = np.array([0.0, 1e-6 * SUN_EARTH.GM / SUN_EARTH.r0], dtype=np.float64)
    rel = relative_energy_error(
        eps,
        0.0,
        GM=SUN_EARTH.GM,
        r0=SUN_EARTH.r0,
        orbit_class="parabolic",
    )
    assert rel[0] == 0.0
    assert rel[1] == pytest.approx(1e-6, rel=1e-15)


def test_analyze_reads_only_from_raw_runs_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        analyze_e1a(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e1b(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e2a(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e2b(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e2c(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e2d(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e3a(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e3b(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e3c(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_e3d(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        generate_summary(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        analyze_experiment("all", data_dir=tmp_path)


def test_e1a_pipeline_produces_f1_derived_csv_and_satisfies_criteria(tmp_path: Path) -> None:
    cfg_path = tmp_path / "e1a_mini.yaml"
    cfg_path.write_text(
        """\
id: e1a
description: E1a resolusi CI untuk verifikasi Seam 2
integrator: verlet
N: 1000
r_max_factor: 50
runs:
  - scenario: sun_earth
    k: [0.7, 1.0, 1.2]
    t_end: {orbits: 1.5}
  - scenario: sun_earth
    k: [sqrt2, 1.6]
    t_end: {ref_periods: 15}
    r_max_factor: 20
  - scenario: earth_leo
    k: [1.0, 0.95]
    t_end: {orbits: 1.5}
  - scenario: earth_leo
    k: 1.5
    t_end: {ref_periods: 15}
    r_max_factor: 20
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_path, data_dir=data_dir)
    res = analyze_e1a(data_dir=data_dir)

    assert isinstance(res, E1aAnalysisResult)
    assert res.experiment == "e1a"
    assert res.derived_csv == data_dir / "derived" / "F1.csv"
    assert res.derived_csv.is_file()
    assert len(res.runs) == 8

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F1_COLUMNS
    assert len(rows) > 8

    csv_run_ids = {row[0] for row in rows[1:]}
    assert csv_run_ids == {r.run_id for r in res.runs}

    for summary in res.runs:
        assert summary.classification_matches, (
            f"Klasifikasi tidak cocok pada {summary.run_id}: "
            f"analitik={summary.orbit_class_analytic}, numerik={summary.orbit_class_numeric}"
        )

    parabola = [r for r in res.runs if r.orbit_class_analytic == "parabolic"]
    assert len(parabola) == 1
    assert parabola[0].parabolic_sensitive is True
    assert parabola[0].termination_reason == "escaped"

    bound_uncollided = [
        r
        for r in res.runs
        if r.orbit_class_analytic in {"circular", "elliptic"}
        and r.termination_reason != "collision"
    ]
    assert len(bound_uncollided) == 4
    for bound in bound_uncollided:
        assert bound.closure_err_over_r0 is not None
        assert bound.closure_err_over_r0 < 1e-3

    leo_collision = [
        r for r in res.runs if r.scenario == "earth_leo" and math.isclose(r.k, 0.95)
    ]
    assert len(leo_collision) == 1
    assert leo_collision[0].termination_reason == "collision"
    assert leo_collision[0].closure_err_over_r0 is None

    hyperbolic = [r for r in res.runs if r.orbit_class_analytic == "hyperbolic"]
    assert len(hyperbolic) == 2
    assert all(r.termination_reason == "escaped" for r in hyperbolic)


def test_e1b_pipeline_produces_f2_derived_csv_and_satisfies_criteria(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    run_experiment(EXPERIMENTS_DIR / "e1b.yaml", data_dir=data_dir)
    res = analyze_e1b(data_dir=data_dir)

    assert isinstance(res, E1bAnalysisResult)
    assert res.experiment == "e1b"
    assert res.derived_csv == data_dir / "derived" / "F2.csv"
    assert res.derived_csv.is_file()
    assert len(res.runs) == 4

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F2_COLUMNS
    assert len(rows) > 100

    by_int = res.by_integrator()
    assert set(by_int.keys()) == {"euler", "euler_cromer", "verlet", "rk4"}

    euler = by_int["euler"]
    euler_cromer = by_int["euler_cromer"]
    verlet = by_int["verlet"]
    rk4 = by_int["rk4"]

    # Euler eksplisit kehilangan kekekalan energi positif > 10x maks |δε| Verlet dan menyimpang keluar
    assert euler.final_rel_eps_err > 0.0
    assert euler.final_rel_eps_err > 10.0 * verlet.max_abs_rel_eps_err
    assert euler.is_radially_closed is False
    assert euler.max_r_over_r0 > 5.0

    # Verlet dan Euler-Cromer tetap tertutup (berpresesi pada jangkauan radial tetap) dan mengekalkan h
    for sym in (verlet, euler_cromer):
        assert sym.is_bound_throughout is True
        assert sym.is_radially_closed is True
        assert sym.max_abs_rel_h_err < 1e-12
        assert sym.max_abs_rel_eps_err < 0.1 * euler.final_rel_eps_err
        assert sym.max_pos_err_over_a > 1e-2

    # RK4 tetap tertutup dan paling mendekati tolok ukur analitik
    assert rk4.is_bound_throughout is True
    assert rk4.is_radially_closed is True
    assert rk4.max_pos_err_over_a < 1e-3
    assert rk4.max_pos_err_over_a < verlet.max_pos_err_over_a
    assert rk4.max_pos_err_over_a < euler_cromer.max_pos_err_over_a
    assert rk4.max_abs_rel_eps_err < verlet.max_abs_rel_eps_err


def test_analyze_reflects_modified_raw_csv_and_supports_all_target(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    run_experiment(EXPERIMENTS_DIR / "e1b.yaml", data_dir=data_dir)
    results = analyze_experiment("all", data_dir=data_dir)
    assert len(results) == 2
    assert isinstance(results[0], E1bAnalysisResult)
    assert isinstance(results[1], SummaryAnalysisResult)
    assert (data_dir / "derived" / SUMMARY_JSON_FILENAME).is_file()
    assert (data_dir / "derived" / SUMMARY_MD_FILENAME).is_file()

    # Ubah satu nilai x di data mentah verlet untuk memastikan analisis benar-benar membaca disk
    verlet_run_id = results[0].by_integrator()["verlet"].run_id
    csv_path = data_dir / "runs" / verlet_run_id / TRAJECTORY_FILENAME
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    last_parts = lines[-1].split(",")
    last_parts[1] = f"{float(last_parts[1]) * 1.05:.17g}"
    lines[-1] = ",".join(last_parts)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    re_analyzed = analyze_e1b(data_dir=data_dir)
    assert re_analyzed.by_integrator()["verlet"].max_abs_rel_eps_err > 1e-3

    with pytest.raises(ValueError, match="tidak dikenal"):
        analyze_experiment("e99", data_dir=data_dir)


def test_e2a_pipeline_produces_f3_f10_and_satisfies_criteria(tmp_path: Path) -> None:
    cfg_path = tmp_path / "e2a_mini.yaml"
    cfg_path.write_text(
        """\
id: e2a
description: E2a resolusi CI untuk verifikasi Seam 2
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 60
t_end: {orbits: 40}
r_max_factor: 50
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_path, data_dir=data_dir)
    res = analyze_e2a(data_dir=data_dir)

    assert isinstance(res, E2aAnalysisResult)
    assert res.experiment == "e2a"
    assert res.derived_csv == data_dir / "derived" / "F3.csv"
    assert res.position_error_csv == data_dir / "derived" / "F10.csv"
    assert res.derived_files == (res.derived_csv, res.position_error_csv)
    assert res.derived_csv.is_file()
    assert res.position_error_csv.is_file()
    assert len(res.runs) == 4

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        f3_rows = list(csv.reader(fh))
    assert tuple(f3_rows[0]) == F3_COLUMNS
    assert len(f3_rows) > 100

    with res.position_error_csv.open("r", encoding="utf-8", newline="") as fh:
        f10_rows = list(csv.reader(fh))
    assert tuple(f10_rows[0]) == F10_COLUMNS
    assert len(f10_rows) == len(f3_rows)

    by_int = res.by_integrator()
    assert set(by_int.keys()) == {"euler", "euler_cromer", "verlet", "rk4"}

    for sym_name in ("verlet", "euler_cromer"):
        assert by_int[sym_name].max_abs_rel_h_err < 1e-12

    verlet = by_int["verlet"]
    assert verlet.first_10_orbits_max_abs_rel_eps_err is not None
    assert verlet.last_10_orbits_max_abs_rel_eps_err is not None
    assert verlet.last_10_orbits_max_abs_rel_eps_err <= 2.0 * verlet.first_10_orbits_max_abs_rel_eps_err

    rk4 = by_int["rk4"]
    assert rk4.abs_rel_eps_drift_slope_per_orbit is not None
    assert rk4.abs_rel_eps_drift_slope_per_s is not None
    assert rk4.abs_rel_eps_drift_slope_per_orbit > 0.0
    assert rk4.abs_rel_eps_drift_slope_per_s > 0.0

    euler = by_int["euler"]
    assert euler.termination_reason == "escaped"
    assert euler.escaped_at_s == pytest.approx(euler.t_stop_s)
    assert euler.escaped_at_orbits is not None
    assert "lepas pada t =" in euler.annotation

    euler_f3_annotations = {row[10] for row in f3_rows[1:] if row[3] == "euler"}
    euler_f10_annotations = {row[11] for row in f10_rows[1:] if row[3] == "euler"}
    assert any("lepas pada t =" in ann for ann in euler_f3_annotations)
    assert any("lepas pada t =" in ann for ann in euler_f10_annotations)

    assert rk4.max_pos_err_over_a < verlet.max_pos_err_over_a < euler.max_pos_err_over_a


def test_e2b_pipeline_from_e2b_runs_and_calibration_diagnostics(tmp_path: Path) -> None:
    cfg_path = tmp_path / "e2b_mini.yaml"
    cfg_path.write_text(
        """\
id: e2b
description: E2b resolusi CI untuk verifikasi Seam 2 dan diagnostik kalibrasi
integrator: verlet
N: 2000
r_max_factor: 50
runs:
  - scenario: sun_earth
    k: [0.5, 0.7, 1.0, 1.2]
    t_end: {orbits: 1}
  - scenario: earth_leo
    k: 1.0
    t_end: {orbits: 1}
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_path, data_dir=data_dir)
    res = analyze_e2b(data_dir=data_dir)

    assert isinstance(res, E2bAnalysisResult)
    assert res.experiment == "e2b"
    assert res.derived_csv == data_dir / "derived" / "F4.csv"
    assert res.derived_files == (res.derived_csv,)
    assert res.derived_csv.is_file()
    assert len(res.runs) == 5

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F4_COLUMNS
    assert len(rows) > 500

    by_key = {(r.scenario, round(r.k, 3)): r for r in res.runs}

    for key in (("sun_earth", 0.7), ("sun_earth", 1.0), ("sun_earth", 1.2), ("earth_leo", 1.0)):
        summary = by_key[key]
        assert summary.max_abs_conic_residual_over_p < 1e-3
        assert summary.meets_target_conic is True
        assert summary.meets_target_osculating is True
        assert summary.rel_mean_a_osc_err < 1e-3

    for circ_key in (("sun_earth", 1.0), ("earth_leo", 1.0)):
        circ = by_key[circ_key]
        assert circ.rel_mean_e_osc_err is None
        assert circ.abs_mean_e_osc_err < 1e-3
        assert circ.apsidal_precession_rad is None

    k05 = by_key[("sun_earth", 0.5)]
    assert k05.meets_target_osculating is True
    assert k05.rel_mean_e_osc_err is not None and k05.rel_mean_e_osc_err < 1e-3
    assert k05.rel_mean_a_osc_err < 1e-3
    assert k05.max_abs_conic_residual_over_p > 1e-3
    assert k05.meets_target_conic is False
    assert k05.max_abs_conic_residual_osc_omega_over_p < 1e-3
    assert k05.apsidal_precession_rad is not None
    assert math.isfinite(k05.apsidal_precession_rad)
    assert k05.apsidal_precession_rad < 0.0
    assert k05.calibration_note.strip() != ""


def test_e2b_fallback_reads_bound_noncollision_runs_from_e1a_and_e3a(tmp_path: Path) -> None:
    cfg_e1a = tmp_path / "e1a_src.yaml"
    cfg_e1a.write_text(
        """\
id: e1a
description: Sumber E1a untuk fallback E2b
integrator: verlet
N: 200
r_max_factor: 20
runs:
  - scenario: sun_earth
    k: [0.7, 1.0]
    t_end: {orbits: 1}
  - scenario: sun_earth
    k: sqrt2
    t_end: {ref_periods: 5}
  - scenario: earth_leo
    k: 0.95
    t_end: {orbits: 1}
""",
        encoding="utf-8",
    )
    cfg_e3a = tmp_path / "e3a_src.yaml"
    cfg_e3a.write_text(
        """\
id: e3a
description: Sumber E3a untuk fallback E2b
integrator: verlet
N: 200
r_max_factor: 20
runs:
  - scenario: sun_earth
    k: [0.7, 0.9]
    t_end: {orbits: 1}
  - scenario: sun_earth
    k: 1.5
    t_end: {ref_periods: 5}
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_e1a, data_dir=data_dir)
    run_experiment(cfg_e3a, data_dir=data_dir)

    res = analyze_e2b(data_dir=data_dir)
    assert len(res.runs) == 3

    by_k = {round(r.k, 3): r for r in res.runs}
    assert set(by_k.keys()) == {0.7, 0.9, 1.0}
    assert by_k[0.7].source_experiment == "e1a"
    assert by_k[0.9].source_experiment == "e3a"
    assert by_k[1.0].source_experiment == "e1a"

    # Jika sebagian run e2b ada, e2b diprioritaskan dan run e1a/e3a yang belum ada tetap digabung
    cfg_e2b_partial = tmp_path / "e2b_partial.yaml"
    cfg_e2b_partial.write_text(
        """\
id: e2b
description: Sebagian E2b untuk uji penggabungan
scenario: sun_earth
k: 1.0
integrator: verlet
N: 200
t_end: {orbits: 1}
r_max_factor: 20
""",
        encoding="utf-8",
    )
    run_experiment(cfg_e2b_partial, data_dir=data_dir)
    merged = analyze_e2b(data_dir=data_dir)
    merged_by_k = {round(r.k, 3): r for r in merged.runs}
    assert set(merged_by_k.keys()) == {0.7, 0.9, 1.0}
    assert merged_by_k[1.0].source_experiment == "e2b"
    assert merged_by_k[0.7].source_experiment == "e1a"
    assert merged_by_k[0.9].source_experiment == "e3a"


def test_e2c_rejects_non_unit_output_stride(tmp_path: Path) -> None:
    cfg_bad = tmp_path / "e2c_bad_stride.yaml"
    cfg_bad.write_text(
        """\
id: e2c
description: E2c stride tidak sah
scenario: sun_earth
k: 1.2
integrator: verlet
N: 100
t_end: {orbits: 1}
r_max_factor: 50
output_stride: 2
""",
        encoding="utf-8",
    )
    bad_dir = tmp_path / "bad_stride"
    run_experiment(cfg_bad, data_dir=bad_dir)
    with pytest.raises(ValueError, match="stride"):
        analyze_e2c(data_dir=bad_dir)

    cfg_good = tmp_path / "e2c_tamper.yaml"
    cfg_good.write_text(
        """\
id: e2c
description: E2c untuk uji baris hilang
scenario: sun_earth
k: 1.2
integrator: verlet
N: 50
t_end: {orbits: 1}
r_max_factor: 50
output_stride: 1
""",
        encoding="utf-8",
    )
    tamper_dir = tmp_path / "tamper"
    metas = run_experiment(cfg_good, data_dir=tamper_dir)
    csv_path = tamper_dir / "runs" / metas[0].run_id / TRAJECTORY_FILENAME
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    lines.pop(2)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        analyze_e2c(data_dir=tamper_dir)


def test_e2c_pipeline_produces_f5_and_12_sectors(tmp_path: Path) -> None:
    cfg_path = tmp_path / "e2c_mini.yaml"
    cfg_path.write_text(
        """\
id: e2c
description: E2c resolusi CI untuk verifikasi Seam 2
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 200
t_end: {orbits: 1}
r_max_factor: 50
output_stride: 1
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_path, data_dir=data_dir)
    res = analyze_e2c(data_dir=data_dir)

    assert isinstance(res, E2cAnalysisResult)
    assert res.experiment == "e2c"
    assert res.derived_csv == data_dir / "derived" / "F5.csv"
    assert res.derived_files == (res.derived_csv,)
    assert res.derived_csv.is_file()
    assert len(res.runs) == 4
    assert len(res.sectors) == 12

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F5_COLUMNS

    step_rows = [r for r in rows[1:] if r[0] == "step"]
    sector_rows = [r for r in rows[1:] if r[0] == "sector"]
    assert len(step_rows) > 400
    assert {r[4] for r in step_rows} == {"euler", "euler_cromer", "verlet", "rk4"}
    assert len(sector_rows) == 12

    by_int = res.by_integrator()
    assert set(by_int.keys()) == {"euler", "euler_cromer", "verlet", "rk4"}
    for sym in ("verlet", "euler_cromer"):
        assert by_int[sym].max_abs_rel_dA_dt_err < 1e-12

    assert 1e-12 < by_int["rk4"].max_abs_rel_dA_dt_err < by_int["euler"].max_abs_rel_dA_dt_err
    assert by_int["euler"].max_abs_rel_dA_dt_err > 1e-3

    assert [s.sector_id for s in res.sectors] == list(range(1, 13))
    for sector in res.sectors:
        assert abs(sector.sector_area_rel_err) < 1e-12

    ic = make_initial_condition(SUN_EARTH, k=1.2)
    assert ic.T_orbit is not None
    expected_total_area = 0.5 * ic.h0 * ic.T_orbit
    total_area = sum(s.sector_area_m2 for s in res.sectors)
    assert abs(total_area - expected_total_area) / expected_total_area < 1e-12


def test_find_positive_x_upward_crossings_and_measure_orbital_period() -> None:
    period_true = 13.7
    t = np.linspace(0.0, 50.0, 1001, dtype=np.float64)

    for phi in (0.0, 0.4):
        angles = 2.0 * math.pi * t / period_true + phi
        x = np.cos(angles)
        y = np.sin(angles)
        crossings = find_positive_x_upward_crossings(t, x, y)
        period, n_cross = measure_orbital_period(t, x, y)
        assert n_cross == crossings.size
        assert n_cross >= 3
        assert abs(period - period_true) < 1e-3

    # Tepat menyentuh nol saat melintas ke atas (tanpa duplikasi) dan sentuhan tangensial diabaikan
    t_exact = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x_exact = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    y_exact = np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0], dtype=np.float64)
    c_exact = find_positive_x_upward_crossings(t_exact, x_exact, y_exact)
    assert np.allclose(c_exact, [1.0, 4.0], atol=1e-14)
    p_exact, n_exact = measure_orbital_period(t_exact, x_exact, y_exact)
    assert n_exact == 2
    assert p_exact == pytest.approx(3.0, abs=1e-14)

    t_tang = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    x_tang = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    y_tang = np.array([-1.0, 0.0, -1.0, 0.5], dtype=np.float64)
    c_tang = find_positive_x_upward_crossings(t_tang, x_tang, y_tang)
    assert c_tang.size == 1
    assert c_tang[0] == pytest.approx(2.0 + 1.0 / 1.5, rel=1e-14)
    with pytest.raises(ValueError):
        measure_orbital_period(t_tang, x_tang, y_tang)


def test_linear_regression_and_fixed_slope_stderr_helpers() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    y = np.array([2.5, 4.1, 5.4, 7.0, 8.6], dtype=np.float64)
    slope, sigma_s, intercept, sigma_b = linear_regression_with_stderr(x, y)
    assert slope == pytest.approx(1.51, abs=1e-12)
    assert sigma_s > 0.0
    assert intercept == pytest.approx(0.99, abs=1e-12)
    assert sigma_b > 0.0

    b_fix, sigma_b_fix = fixed_slope_intercept_with_stderr(x, y, slope=1.5)
    assert b_fix == pytest.approx(1.02, abs=1e-12)
    assert sigma_b_fix > 0.0

    with pytest.raises(ValueError):
        linear_regression_with_stderr(x[:2], y[:2])
    with pytest.raises(ValueError):
        fixed_slope_intercept_with_stderr(x[:1], y[:1], slope=1.5)


def test_fit_convergence_order_excludes_non_asymptotic_round_off_and_early_termination() -> None:
    assert CONVERGENCE_UPPER_ERR_LIMIT == pytest.approx(1e-1)
    assert CONVERGENCE_ROUND_OFF_FLOOR == pytest.approx(1e-11)
    assert CONVERGENCE_MIN_POINTS == 3

    dts = np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625], dtype=np.float64)
    # Kurva acuan orde-4 di rentang tengah (titik 2, 3, 4, 5), ditambah titik divergen, round-off, dan henti dini
    e_glob = np.array(
        [
            0.35,  # > 1e-1 -> non_asymptotic
            1.2e-2,  # escaped -> early_termination (prioritas lebih tinggi meski <= 1e-1)
            1.0e-3,  # valid (dt=0.25)
            6.25e-5,  # valid (dt=0.125)
            3.90625e-6,  # valid (dt=0.0625)
            2.44140625e-7,  # valid (dt=0.03125)
            5.0e-12,  # < 1e-11 -> round_off_floor
        ],
        dtype=np.float64,
    )
    terms: tuple[TerminationReason, ...] = (
        "t_end",
        "escaped",
        "t_end",
        "t_end",
        "t_end",
        "t_end",
        "t_end",
    )

    fit = fit_convergence_order(dts, e_glob, termination_reasons=terms, expected_order=4)
    assert isinstance(fit, ConvergenceFitResult)
    assert fit.status == "ok"
    assert fit.expected_order == 4
    assert fit.n_total == 7
    assert fit.n_used == 4
    assert fit.n_excluded == 3
    assert fit.p == pytest.approx(4.0, abs=1e-12)
    assert fit.sigma_p is not None and fit.sigma_p < 1e-12
    assert fit.intercept is not None
    assert fit.sigma_intercept is not None
    assert fit.within_order_tol is True

    assert len(fit.points) == 7
    assert [pt.included_in_fit for pt in fit.points] == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
    ]
    assert [pt.exclusion_reason for pt in fit.points] == [
        "non_asymptotic",
        "early_termination",
        "",
        "",
        "",
        "",
        "round_off_floor",
    ]

    # Batas inklusif tepat pada 1e-1 dan 1e-11 serta tepat 3 titik tersisa
    boundary_dts = np.array([1.0, 0.1, 0.01, 0.001], dtype=np.float64)
    boundary_err = np.array([1e-1, 1e-6, 1e-11, 0.0], dtype=np.float64)
    # Pangkat 5: 1e-1, 1e-6, 1e-11 pada dt=1, 0.1, 0.01; dt=0.001 punya e=0 -> round_off_floor
    boundary_fit = fit_convergence_order(boundary_dts, boundary_err, expected_order=5)
    assert boundary_fit.status == "ok"
    assert boundary_fit.n_used == 3
    assert boundary_fit.n_excluded == 1
    assert boundary_fit.p == pytest.approx(5.0, abs=1e-12)
    assert boundary_fit.points[0].included_in_fit is True
    assert boundary_fit.points[2].included_in_fit is True
    assert boundary_fit.points[3].included_in_fit is False
    assert boundary_fit.points[3].exclusion_reason == "round_off_floor"


def test_fit_convergence_order_reports_insufficient_when_fewer_than_three_points_remain() -> None:
    dts = np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float64)

    # Kasus 2 titik tersisa
    fit_two = fit_convergence_order(
        dts,
        np.array([0.5, 0.2, 5e-2, 1e-2], dtype=np.float64),
        expected_order=1,
    )
    assert fit_two.status == "tidak cukup"
    assert fit_two.n_total == 4
    assert fit_two.n_used == 2
    assert fit_two.n_excluded == 2
    assert fit_two.p is None
    assert fit_two.sigma_p is None
    assert fit_two.intercept is None
    assert fit_two.sigma_intercept is None
    assert fit_two.within_order_tol is None
    assert [pt.exclusion_reason for pt in fit_two.points] == [
        "non_asymptotic",
        "non_asymptotic",
        "",
        "",
    ]

    # Kasus 0 titik tersisa (collision + non_asymptotic + round_off_floor)
    fit_zero = fit_convergence_order(
        dts,
        np.array([0.8, 1e-3, 1e-12, float("inf")], dtype=np.float64),
        termination_reasons=("t_end", "collision", "t_end", "t_end"),
        expected_order=2,
    )
    assert fit_zero.status == "tidak cukup"
    assert fit_zero.n_used == 0
    assert fit_zero.n_excluded == 4
    assert fit_zero.p is None
    assert [pt.exclusion_reason for pt in fit_zero.points] == [
        "non_asymptotic",
        "early_termination",
        "round_off_floor",
        "non_asymptotic",
    ]


def test_e2d_pipeline_produces_f6_and_satisfies_kepler3_criteria(tmp_path: Path) -> None:
    cfg_path = tmp_path / "e2d_mini.yaml"
    cfg_path.write_text(
        """\
id: e2d
description: E2d resolusi CI untuk verifikasi Seam 2
integrator: verlet
N: [500, 1000]
t_end: {orbits: 3}
r_max_factor: 50
runs:
  - scenario: sun_earth
    k: [0.7, 0.9, 1.0, 1.1, 1.2, 1.3]
  - scenario: earth_leo
    k: [1.0, 1.1, 1.2, 1.3]
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_path, data_dir=data_dir)
    res = analyze_e2d(data_dir=data_dir)

    assert isinstance(res, E2dAnalysisResult)
    assert res.experiment == "e2d"
    assert res.derived_csv == data_dir / "derived" / "F6.csv"
    assert res.derived_files == (res.derived_csv,)
    assert res.derived_csv.is_file()
    assert len(res.points) == 10

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F6_COLUMNS
    assert len(rows) == 11

    for pt in res.points:
        assert pt.u_T_s > 0.0
        assert pt.n_crossings_high >= 3

    by_scen = res.by_scenario()
    assert set(by_scen.keys()) == {"sun_earth", "earth_leo"}
    for scen_name, summary in by_scen.items():
        assert abs(summary.slope - 1.5) < 1e-3, f"{scen_name}: slope={summary.slope}"
        assert summary.slope_within_3sigma is True, (
            f"{scen_name}: |s-1.5|={abs(summary.slope-1.5)} vs 3*sigma={3*summary.sigma_slope}"
        )
        assert summary.sigma_GM > 0.0
        assert abs(summary.GM_rel_err) < 1e-4, f"{scen_name}: GM_rel_err={summary.GM_rel_err}"

    # Hilangnya pasangan Richardson N harus ditolak secara eksplisit
    cfg_single_n = tmp_path / "e2d_single.yaml"
    cfg_single_n.write_text(
        """\
id: e2d
description: E2d tanpa pasangan Richardson
scenario: sun_earth
k: [0.9, 1.0, 1.1]
integrator: verlet
N: 500
t_end: {orbits: 2}
r_max_factor: 50
""",
        encoding="utf-8",
    )
    single_dir = tmp_path / "single_n"
    run_experiment(cfg_single_n, data_dir=single_dir)
    with pytest.raises(ValueError, match="Richardson"):
        analyze_e2d(data_dir=single_dir)

    # Campuran beberapa integrator dalam satu skenario tidak boleh digabung menjadi satu regresi
    cfg_mixed = tmp_path / "e2d_mixed.yaml"
    cfg_mixed.write_text(
        """\
id: e2d
description: E2d campuran dua integrator
scenario: sun_earth
k: [0.9, 1.0, 1.1]
integrators: [verlet, rk4]
N: [20, 40]
t_end: {orbits: 2}
r_max_factor: 50
""",
        encoding="utf-8",
    )
    mixed_dir = tmp_path / "mixed_int"
    run_experiment(cfg_mixed, data_dir=mixed_dir)
    with pytest.raises(ValueError, match="integrator"):
        analyze_e2d(data_dir=mixed_dir)


def test_e3a_pipeline_produces_f7_and_satisfies_criteria(tmp_path: Path) -> None:
    cfg_path = tmp_path / "e3a_mini.yaml"
    cfg_path.write_text(
        """\
id: e3a
description: E3a resolusi CI untuk verifikasi Seam 2
integrator: verlet
N: 400
r_max_factor: 20
runs:
  - scenario: sun_earth
    k: [0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3]
    t_end: {orbits: 2}
  - scenario: sun_earth
    k: [sqrt2, 1.5, 1.8]
    t_end: {ref_periods: 15}
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_path, data_dir=data_dir)
    res = analyze_e3a(data_dir=data_dir)

    assert isinstance(res, E3aAnalysisResult)
    assert res.experiment == "e3a"
    assert res.derived_csv == data_dir / "derived" / "F7.csv"
    assert res.derived_files == (res.derived_csv,)
    assert res.derived_csv.is_file()
    assert len(res.runs) == 10
    assert res.eps_changes_sign_at_sqrt2 is True

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F7_COLUMNS

    sim_rows = [r for r in rows[1:] if r[0] == "simulation"]
    curve_rows = [r for r in rows[1:] if r[0] == "analytic_curve"]
    assert len(sim_rows) == 10
    assert len(curve_rows) > 50

    expected_ks = [0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3, math.sqrt(2.0), 1.5, 1.8]
    assert [r.k for r in res.runs] == pytest.approx(expected_ks, rel=1e-12)

    for summary in res.runs:
        if summary.k < math.sqrt(2.0) - 1e-12:
            assert summary.eps_sim_J_kg < 0.0
            assert summary.ra_analytic_m is not None
            assert summary.ra_sim_m is not None
            assert summary.T_analytic_s is not None
            assert summary.T_sim_s is not None
        elif summary.k > math.sqrt(2.0) + 1e-12:
            assert summary.eps_sim_J_kg > 0.0
            assert summary.ra_analytic_m is None
            assert summary.ra_sim_m is None
            assert summary.T_analytic_s is None
            assert summary.T_sim_s is None
        else:
            assert summary.orbit_class == "parabolic"
            assert summary.inv_a_analytic_m_inv == 0.0
            assert summary.eps_analytic_J_kg == 0.0
            assert abs(summary.eps_rel_err) < 1e-3
            assert abs(summary.inv_a_rel_err) < 1e-3
            assert summary.ra_analytic_m is None
            assert summary.T_analytic_s is None

    by_k = {round(r.k, 4): r for r in res.runs}
    circ = by_k[1.0]
    assert circ.e_analytic == 0.0
    assert circ.e_rel_err is None
    assert abs(circ.e_residual) < 1e-3
    assert circ.meets_target is True

    for moderate_k in (0.9, 1.0, 1.1, 1.2, 1.3):
        assert by_k[moderate_k].meets_target is True

    # Pastikan analyze_e3a benar-benar membaca data mentah di disk
    target_run = by_k[1.2].run_id
    csv_path = data_dir / "runs" / target_run / TRAJECTORY_FILENAME
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    last_parts = lines[-1].split(",")
    last_parts[4] = f"{float(last_parts[4]) * 1.1:.17g}"
    lines[-1] = ",".join(last_parts)
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    re_analyzed = analyze_e3a(data_dir=data_dir)
    re_by_k = {round(r.k, 4): r for r in re_analyzed.runs}
    assert re_by_k[1.2].eps_sim_J_kg != by_k[1.2].eps_sim_J_kg


def test_e3b_pipeline_produces_f8_and_separates_bias_from_numerical_error(tmp_path: Path) -> None:
    cfg_path = tmp_path / "e3b_mini.yaml"
    cfg_path.write_text(
        """\
id: e3b
description: E3b resolusi CI untuk verifikasi Seam 2
scenario: sun_earth
integrator: verlet
searches:
  - id: e3b_1
    kind: circular
    N: [100, 200, 400]
    k_bracket: [0.9, 1.1]
    tol: 1.0e-7
    t_end: {ref_periods: 2}
    r_max_factor: 50
  - id: e3b_2
    kind: escape_threshold
    N: [80, 160, 320]
    r_max_factor: 15
    k_bracket: [1.3, 1.5]
    tol: 1.0e-5
    t_end_factor: 1.2
  - id: e3b_3
    kind: escape_threshold
    N: 120
    richardson_N: 60
    r_max_factor: [5, 10, 20]
    k_bracket: [1.2, 1.5]
    tol: 1.0e-5
    t_end_factor: 1.2
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_path, data_dir=data_dir)
    res = analyze_e3b(data_dir=data_dir)

    assert isinstance(res, E3bAnalysisResult)
    assert res.experiment == "e3b"
    assert res.derived_csv == data_dir / "derived" / "F8.csv"
    assert res.derived_files == (res.derived_csv,)
    assert res.derived_csv.is_file()
    assert len(res.summaries) == 9

    with res.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F8_COLUMNS
    search_rows = [r for r in rows[1:] if r[0] == "search"]
    curve_rows = [r for r in rows[1:] if r[0] == "analytic_curve"]
    assert len(search_rows) == 9
    assert len(curve_rows) >= 50

    by_sub = res.by_sub_experiment()
    assert set(by_sub.keys()) == {"e3b_1", "e3b_2", "e3b_3"}

    e3b_1 = by_sub["e3b_1"]
    assert [s.N for s in e3b_1] == [100, 200, 400]
    assert e3b_1[0].abs_numerical_error > e3b_1[1].abs_numerical_error > e3b_1[2].abs_numerical_error
    assert e3b_1[-1].abs_numerical_error < 1e-4
    assert all(s.u_richardson is not None and s.u_richardson > 0.0 for s in e3b_1)

    e3b_2 = by_sub["e3b_2"]
    assert [s.N for s in e3b_2] == [80, 160, 320]
    expected_k15 = escape_k_threshold(15.0)
    for s in e3b_2:
        assert s.k_analytic == pytest.approx(expected_k15, rel=1e-15)
        assert s.k_true == pytest.approx(math.sqrt(2.0), rel=1e-15)
        assert s.criteria_bias < 0.0
        assert s.criteria_bias + s.numerical_error == pytest.approx(s.total_error, abs=1e-14)
        assert s.u_richardson is not None and s.u_richardson > 0.0
    assert e3b_2[0].abs_numerical_error > e3b_2[1].abs_numerical_error > e3b_2[2].abs_numerical_error
    assert e3b_2[-1].abs_numerical_error < 1e-4

    e3b_3 = by_sub["e3b_3"]
    assert [s.r_max_factor for s in e3b_3] == [5.0, 10.0, 20.0]
    assert e3b_3[0].k_num < e3b_3[1].k_num < e3b_3[2].k_num < math.sqrt(2.0)
    assert e3b_3[0].abs_criteria_bias > e3b_3[1].abs_criteria_bias > e3b_3[2].abs_criteria_bias
    for s in e3b_3:
        assert s.abs_numerical_error < s.abs_criteria_bias
        assert s.richardson_pair_N == 60
        assert s.u_richardson is not None and s.u_richardson > 0.0

    # Pastikan analyze_e3b membaca berkas JSON pencarian di disk saja
    results_file = search_results_path("e3b", data_dir=data_dir)
    raw_text = results_file.read_text(encoding="utf-8")
    tampered_text = raw_text.replace(
        f'"k_found": {e3b_1[0].k_num}', f'"k_found": {e3b_1[0].k_num + 0.01}'
    )
    assert tampered_text != raw_text
    results_file.write_text(tampered_text, encoding="utf-8")
    re_res = analyze_e3b(data_dir=data_dir)
    assert re_res.by_sub_experiment()["e3b_1"][0].k_num == pytest.approx(
        e3b_1[0].k_num + 0.01, rel=1e-12
    )


def test_e3c_and_e3d_pipeline_produces_f9_with_exclusions_and_orders(tmp_path: Path) -> None:
    cfg_e3d = tmp_path / "e3d_mini.yaml"
    cfg_e3d.write_text(
        """\
id: e3d
description: E3d resolusi CI untuk verifikasi Seam 2
scenario: sun_earth
k: 1.6
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 100, 200, 400, 800, 1600, 3200]
t_end: {ref_periods: 2}
r_max_factor: 50
""",
        encoding="utf-8",
    )
    cfg_e3c = tmp_path / "e3c_mini.yaml"
    cfg_e3c.write_text(
        """\
id: e3c
description: E3c resolusi CI untuk verifikasi Seam 2
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 50, 100, 200, 400, 800]
t_end: {orbits: 1}
r_max_factor: 50
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    run_experiment(cfg_e3d, data_dir=data_dir)
    res_d_only = analyze_e3d(data_dir=data_dir)
    assert isinstance(res_d_only, ConvergenceAnalysisResult)
    assert res_d_only.experiment == "e3d"
    assert res_d_only.derived_csv == data_dir / "derived" / "F9.csv"
    assert res_d_only.derived_files == (res_d_only.derived_csv,)
    assert res_d_only.derived_csv.is_file()
    assert len(res_d_only.points) == 4 * 7

    d_by_int = res_d_only.by_integrator()
    assert set(d_by_int.keys()) == {"euler", "euler_cromer", "verlet", "rk4"}
    expected_orders: tuple[tuple[IntegratorName, int], ...] = (
        ("euler", 1),
        ("euler_cromer", 1),
        ("verlet", 2),
        ("rk4", 4),
    )
    for integ, expected in expected_orders:
        summary = d_by_int[integ]
        assert summary.expected_order == expected
        assert summary.fit_status == "ok"
        assert summary.p_observed is not None
        assert summary.sigma_p is not None and summary.sigma_p > 0.0
        assert summary.within_order_tol is True
        assert abs(summary.p_observed - expected) <= 0.15

    # Pengecualian otomatis pada E3d: N<=200 untuk Euler/EC, N=25 untuk Verlet, N=3200 (round_off_floor) untuk RK4
    for sym_first in ("euler", "euler_cromer"):
        pts_map = {pt.N: pt for pt in d_by_int[sym_first].points}
        assert all(
            not pts_map[n].included_in_fit and pts_map[n].exclusion_reason == "non_asymptotic"
            for n in (25, 100, 200)
        )
        assert all(pts_map[n].included_in_fit for n in (400, 800, 1600, 3200))

    verlet_d_pts = {pt.N: pt for pt in d_by_int["verlet"].points}
    assert verlet_d_pts[25].included_in_fit is False
    assert verlet_d_pts[25].exclusion_reason == "non_asymptotic"
    assert all(verlet_d_pts[n].included_in_fit for n in (100, 200, 400, 800, 1600, 3200))

    rk4_d_pts = {pt.N: pt for pt in d_by_int["rk4"].points}
    assert rk4_d_pts[3200].included_in_fit is False
    assert rk4_d_pts[3200].exclusion_reason == "round_off_floor"
    assert all(rk4_d_pts[n].included_in_fit for n in (25, 100, 200, 400, 800, 1600))

    # Jalankan E3c lalu verifikasi F9.csv mempertahankan e3c DAN e3d (tidak saling menimpa)
    run_experiment(cfg_e3c, data_dir=data_dir)
    res_c = analyze_e3c(data_dir=data_dir)
    assert res_c.experiment == "e3c"
    assert len(res_c.points) == 4 * 6

    c_by_int = res_c.by_integrator()
    assert c_by_int["euler"].fit_status == "tidak cukup"
    assert c_by_int["euler"].n_points_used == 0
    assert c_by_int["euler"].p_observed is None
    assert "tidak cukup" in c_by_int["euler"].calibration_note or "< 3" in c_by_int["euler"].calibration_note

    assert c_by_int["verlet"].fit_status == "ok"
    assert c_by_int["verlet"].within_order_tol is True
    assert c_by_int["verlet"].p_observed == pytest.approx(2.0, abs=0.15)
    verlet_c_pts = {pt.N: pt for pt in c_by_int["verlet"].points}
    assert verlet_c_pts[25].exclusion_reason == "non_asymptotic"

    assert c_by_int["euler_cromer"].fit_status == "ok"
    assert c_by_int["euler_cromer"].p_observed == pytest.approx(2.0, abs=0.15)
    assert c_by_int["euler_cromer"].p_max_pos == pytest.approx(1.0, abs=0.15)
    assert "superkonvergensi" in c_by_int["euler_cromer"].calibration_note.lower()

    assert c_by_int["rk4"].fit_status == "ok"
    assert c_by_int["rk4"].p_observed is not None and c_by_int["rk4"].p_observed > 3.8

    with res_c.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == F9_COLUMNS
    assert len(rows) == 1 + (4 * 6) + (4 * 7)
    exp_col = [row[0] for row in rows[1:]]
    assert exp_col[: 4 * 6] == ["e3c"] * (4 * 6)
    assert exp_col[4 * 6 :] == ["e3d"] * (4 * 7)

    # Memanggil analyze_e3d ulang juga tetap menyimpan e3c + e3d di F9.csv
    res_d_after = analyze_e3d(data_dir=data_dir)
    with res_d_after.derived_csv.open("r", encoding="utf-8", newline="") as fh:
        rows_after = list(csv.reader(fh))
    assert len(rows_after) == 1 + (4 * 6) + (4 * 7)

    # Mutasi satu nilai posisi di trajectory.csv mentah mengubah e_glob pada re-analisis (ADR 0003)
    target_pt = verlet_d_pts[400]
    raw_csv = data_dir / "runs" / target_pt.run_id / TRAJECTORY_FILENAME
    lines = raw_csv.read_text(encoding="utf-8").splitlines()
    last_parts = lines[-1].split(",")
    last_parts[1] = f"{float(last_parts[1]) * 1.001:.17g}"
    lines[-1] = ",".join(last_parts)
    raw_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    re_d = analyze_e3d(data_dir=data_dir)
    re_pt = next(p for p in re_d.by_integrator()["verlet"].points if p.N == 400)
    assert re_pt.e_glob != target_pt.e_glob


def test_supported_experiments_and_analyze_all_includes_e2_and_e2b_fallback(tmp_path: Path) -> None:
    assert SUPPORTED_EXPERIMENTS == (
        "e1a",
        "e1b",
        "e2a",
        "e2b",
        "e2c",
        "e2d",
        "e3a",
        "e3b",
        "e3c",
        "e3d",
    )

    configs = {
        "e1a": """\
id: e1a
description: Mini E1a untuk analyze all
scenario: sun_earth
k: 1.0
integrator: verlet
N: 20
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e2a": """\
id: e2a
description: Mini E2a untuk analyze all
scenario: sun_earth
k: 1.2
integrator: verlet
N: 20
t_end: {orbits: 2}
r_max_factor: 50
""",
        "e2c": """\
id: e2c
description: Mini E2c untuk analyze all
scenario: sun_earth
k: 1.2
integrator: verlet
N: 20
t_end: {orbits: 1}
r_max_factor: 50
output_stride: 1
""",
        "e2d": """\
id: e2d
description: Mini E2d untuk analyze all
scenario: sun_earth
k: [0.9, 1.0, 1.1]
integrator: verlet
N: [20, 40]
t_end: {orbits: 2}
r_max_factor: 50
""",
        "e3a": """\
id: e3a
description: Mini E3a untuk analyze all
integrator: verlet
N: 20
r_max_factor: 15
runs:
  - scenario: sun_earth
    k: [0.9, 1.0]
    t_end: {orbits: 2}
  - scenario: sun_earth
    k: 1.5
    t_end: {ref_periods: 10}
""",
        "e3b": """\
id: e3b
description: Mini E3b untuk analyze all
scenario: sun_earth
integrator: verlet
searches:
  - id: e3b_1
    kind: circular
    N: [40, 80]
    k_bracket: [0.9, 1.1]
    tol: 1.0e-4
    t_end: {ref_periods: 2}
    r_max_factor: 50
  - id: e3b_2
    kind: escape_threshold
    N: 40
    r_max_factor: 10
    k_bracket: [1.2, 1.5]
    tol: 1.0e-4
    t_end_factor: 1.2
""",
        "e3c": """\
id: e3c
description: Mini E3c untuk analyze all
scenario: sun_earth
k: 1.2
integrators: [euler, verlet]
N: [25, 50, 100, 200]
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e3d": """\
id: e3d
description: Mini E3d untuk analyze all
scenario: sun_earth
k: 1.6
integrators: [euler, verlet]
N: [50, 100, 200, 400]
t_end: {ref_periods: 2}
r_max_factor: 50
""",
    }
    data_dir = tmp_path / "data"
    for name, content in configs.items():
        cfg = tmp_path / f"{name}.yaml"
        cfg.write_text(content, encoding="utf-8")
        run_experiment(cfg, data_dir=data_dir)

    results = analyze_experiment("all", data_dir=data_dir)
    assert [r.experiment for r in results] == [
        "e1a",
        "e2a",
        "e2b",
        "e2c",
        "e2d",
        "e3a",
        "e3b",
        "e3c",
        "e3d",
        "summary",
    ]

    derived_names = {p.name for res in results for p in res.derived_files}
    assert derived_names == {
        "F1.csv",
        "F3.csv",
        "F4.csv",
        "F5.csv",
        "F6.csv",
        "F7.csv",
        "F8.csv",
        "F9.csv",
        "F10.csv",
        "summary.json",
        "summary.md",
    }
    for fname in derived_names:
        assert (data_dir / "derived" / fname).is_file()


def test_generate_summary_writes_json_and_markdown_from_derived_only(tmp_path: Path) -> None:
    configs = {
        "e1a": """\
id: e1a
description: Mini E1a untuk summary
integrator: verlet
N: 100
r_max_factor: 20
runs:
  - scenario: sun_earth
    k: [0.7, 1.0, 1.2]
    t_end: {orbits: 1}
  - scenario: sun_earth
    k: 1.6
    t_end: {ref_periods: 10}
""",
        "e1b": """\
id: e1b
description: Mini E1b untuk summary
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 40
t_end: {orbits: 2}
r_max_factor: 50
""",
        "e2a": """\
id: e2a
description: Mini E2a untuk summary
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 40
t_end: {orbits: 25}
r_max_factor: 50
""",
        "e2b": """\
id: e2b
description: Mini E2b untuk summary
scenario: sun_earth
k: [0.5, 1.0, 1.2]
integrator: verlet
N: 200
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e2c": """\
id: e2c
description: Mini E2c untuk summary
scenario: sun_earth
k: 1.2
integrators: [verlet, rk4]
N: 100
t_end: {orbits: 1}
r_max_factor: 50
output_stride: 1
""",
        "e2d": """\
id: e2d
description: Mini E2d untuk summary
integrator: verlet
N: [100, 200]
t_end: {orbits: 2}
r_max_factor: 50
runs:
  - scenario: sun_earth
    k: [0.8, 1.0, 1.2]
  - scenario: earth_leo
    k: [1.0, 1.1, 1.2]
""",
        "e3a": """\
id: e3a
description: Mini E3a untuk summary
integrator: verlet
N: 100
r_max_factor: 15
runs:
  - scenario: sun_earth
    k: [0.7, 1.0]
    t_end: {orbits: 2}
  - scenario: sun_earth
    k: [sqrt2, 1.6]
    t_end: {ref_periods: 20}
""",
        "e3b": """\
id: e3b
description: Mini E3b untuk summary
scenario: sun_earth
integrator: verlet
searches:
  - id: e3b_1
    kind: circular
    N: [40, 80]
    k_bracket: [0.9, 1.1]
    tol: 1.0e-4
    t_end: {ref_periods: 2}
    r_max_factor: 50
  - id: e3b_2
    kind: escape_threshold
    N: [40, 80]
    r_max_factor: 15
    k_bracket: [1.2, 1.5]
    tol: 1.0e-4
    t_end_factor: 1.2
  - id: e3b_3
    kind: escape_threshold
    N: 60
    richardson_N: 30
    r_max_factor: [10, 20]
    k_bracket: [1.2, 1.5]
    tol: 1.0e-4
    t_end_factor: 1.2
""",
        "e3c": """\
id: e3c
description: Mini E3c untuk summary
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 50, 100, 200, 400]
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e3d": """\
id: e3d
description: Mini E3d untuk summary
scenario: sun_earth
k: 1.6
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 100, 200, 400, 800, 1600]
t_end: {ref_periods: 2}
r_max_factor: 50
""",
    }
    data_dir = tmp_path / "data"
    for name, content in configs.items():
        cfg = tmp_path / f"{name}.yaml"
        cfg.write_text(content, encoding="utf-8")
        run_experiment(cfg, data_dir=data_dir)

    analyze_experiment("all", data_dir=data_dir)

    # Hapus data mentah sepenuhnya dan buktikan generate_summary hanya membaca data turunan (ADR 0003)
    shutil.rmtree(data_dir / "runs")
    summary_res = generate_summary(data_dir=data_dir)
    assert isinstance(summary_res, SummaryAnalysisResult)
    assert summary_res.experiment == "summary"
    assert summary_res.summary_json == data_dir / "derived" / SUMMARY_JSON_FILENAME
    assert summary_res.summary_md == data_dir / "derived" / SUMMARY_MD_FILENAME
    assert summary_res.derived_files == (summary_res.summary_json, summary_res.summary_md)
    assert summary_res.summary_json.is_file()
    assert summary_res.summary_md.is_file()

    payload = json.loads(summary_res.summary_json.read_text(encoding="utf-8"))
    assert "provenance" in payload
    assert payload["provenance"]["source_commits"]
    assert set(payload["provenance"]["available_experiments"]) >= {
        "e1a",
        "e1b",
        "e2a",
        "e2b",
        "e2c",
        "e2d",
        "e3a",
        "e3b",
        "e3c",
        "e3d",
    }

    conv = payload["convergence"]
    assert len(conv["e3c"]) == 4
    assert len(conv["e3d"]) == 4
    e3c_by_int = {item["integrator"]: item for item in conv["e3c"]}
    e3d_by_int = {item["integrator"]: item for item in conv["e3d"]}
    assert e3c_by_int["euler"]["fit_status"] == "tidak cukup"
    assert e3c_by_int["verlet"]["p_observed"] == pytest.approx(2.0, abs=0.15)
    assert e3d_by_int["verlet"]["p_observed"] == pytest.approx(2.0, abs=0.15)

    e2a_by_int = {item["integrator"]: item for item in payload["conservation_e2a"]}
    assert set(e2a_by_int.keys()) == {"euler", "euler_cromer", "verlet", "rk4"}
    assert e2a_by_int["verlet"]["max_abs_rel_h_err"] < 1e-12

    kepler3 = {item["scenario"]: item for item in payload["kepler3_e2d"]}
    assert set(kepler3.keys()) == {"sun_earth", "earth_leo"}
    for scen_row in kepler3.values():
        assert scen_row["unit_GM"] == "m^3 s^-2"
        assert scen_row["sigma_slope"] >= 0.0
        assert scen_row["sigma_GM"] >= 0.0

    e3b_search = payload["initial_condition_search_e3b"]
    assert set(e3b_search.keys()) == {"e3b_1", "e3b_2", "e3b_3"}
    assert len(e3b_search["e3b_1"]) == 2
    assert all(
        row["objective_value"] is not None and row["objective_value"] < 1e-3
        for row in e3b_search["e3b_1"]
    )
    assert len(e3b_search["e3b_2"]) == 2
    assert len(e3b_search["e3b_3"]) == 2
    assert all("criteria_bias" in row and "numerical_error" in row for row in e3b_search["e3b_3"])

    overview = payload["validation_overview"]
    assert {"e1a", "e1b", "e2b", "e2c", "e3a"} <= set(overview.keys())

    md_text = summary_res.summary_md.read_text(encoding="utf-8")
    assert "|" in md_text
    assert "±" in md_text
    assert "m³ s⁻²" in md_text
    assert "T_orbit" in md_text
    assert "r₀" in md_text
    assert "orde teramati" in md_text.lower()
    assert "bias kriteria" in md_text.lower()
    assert "galat numerik" in md_text.lower()
    assert "tidak cukup" in md_text
    assert "F9.csv" in md_text
    assert "non-asimtotik" in md_text
    assert "non_asymptotic" not in md_text
    assert "round_off_floor" not in md_text
    assert "(r_maks,run − r_min,run)/r₀" in md_text
    assert "meta.json" in md_text
    assert "e3b__searches.json" in md_text
    e3c_run_ids = payload["provenance"]["sources"]["e3c"]["run_ids"]
    assert any(rid in md_text for rid in e3c_run_ids)
    for commit in payload["provenance"]["source_commits"]:
        assert commit in md_text

    table_blocks: list[list[str]] = []
    current_block: list[str] = []
    for raw_line in md_text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            current_block.append(stripped)
        elif current_block:
            table_blocks.append(current_block)
            current_block = []
    if current_block:
        table_blocks.append(current_block)

    assert len(table_blocks) >= 6
    for block in table_blocks:
        col_counts = [len(re.split(r"(?<!\\)\|", row)) for row in block]
        assert len(set(col_counts)) == 1
