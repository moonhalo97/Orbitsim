"""Pengujian Seam 2 untuk tahap analisis dari data mentah saja (F1–F6 dan F10)."""

from __future__ import annotations

import ast
import csv
import math
from pathlib import Path

import numpy as np
import pytest

import orbitsim.analysis as analysis_mod
from orbitsim.analysis import (
    F1_COLUMNS,
    F2_COLUMNS,
    F3_COLUMNS,
    F4_COLUMNS,
    F5_COLUMNS,
    F6_COLUMNS,
    F7_COLUMNS,
    F8_COLUMNS,
    F10_COLUMNS,
    SUPPORTED_EXPERIMENTS,
    E1aAnalysisResult,
    E1bAnalysisResult,
    E2aAnalysisResult,
    E2bAnalysisResult,
    E2cAnalysisResult,
    E2dAnalysisResult,
    E3aAnalysisResult,
    E3bAnalysisResult,
    analyze_e1a,
    analyze_e1b,
    analyze_e2a,
    analyze_e2b,
    analyze_e2c,
    analyze_e2d,
    analyze_e3a,
    analyze_e3b,
    analyze_experiment,
    find_positive_x_upward_crossings,
    fixed_slope_intercept_with_stderr,
    linear_regression_with_stderr,
    measure_orbital_period,
    relative_energy_error,
)
from orbitsim.constants import SUN_EARTH
from orbitsim.experiment import run_experiment
from orbitsim.initial_conditions import escape_k_threshold, make_initial_condition
from orbitsim.io import TRAJECTORY_FILENAME, search_results_path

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
    assert len(results) == 1
    assert isinstance(results[0], E1bAnalysisResult)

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


def test_supported_experiments_and_analyze_all_includes_e2_and_e2b_fallback(tmp_path: Path) -> None:
    assert SUPPORTED_EXPERIMENTS == ("e1a", "e1b", "e2a", "e2b", "e2c", "e2d", "e3a", "e3b")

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
        "F10.csv",
    }
    for fname in derived_names:
        assert (data_dir / "derived" / fname).is_file()




