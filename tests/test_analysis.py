"""Pengujian Seam 2 untuk tahap analisis dari data mentah saja (F1 dan F2)."""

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
    E1aAnalysisResult,
    E1bAnalysisResult,
    analyze_e1a,
    analyze_e1b,
    analyze_experiment,
    relative_energy_error,
)
from orbitsim.constants import SUN_EARTH
from orbitsim.experiment import run_experiment
from orbitsim.io import TRAJECTORY_FILENAME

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
