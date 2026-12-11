"""Pengujian Seam 2 untuk kontrak data mentah (CSV %.17g, meta.json, dan arsip zip)."""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from orbitsim import __version__
from orbitsim.constants import EARTH_LEO, SUN_EARTH
from orbitsim.initial_conditions import make_initial_condition
from orbitsim.io import (
    METADATA_FILENAME,
    SEARCH_RESULTS_SUFFIX,
    TRAJECTORY_COLUMNS,
    TRAJECTORY_FILENAME,
    AnalyticMetadata,
    RawRun,
    RunMetadata,
    SearchRecord,
    SearchResults,
    build_search_results,
    format_k_token,
    get_git_provenance,
    list_runs,
    list_search_results,
    make_run_id,
    package_raw_dataset,
    read_run,
    read_search_results,
    search_results_path,
    write_run,
    write_search_results,
)
from orbitsim.simulate import simulate

_EXPECTED_META_KEYS = {
    "run_id",
    "experiment",
    "scenario",
    "GM",
    "r0",
    "R_central",
    "k",
    "v0",
    "integrator",
    "N",
    "dt_s",
    "t_end_s",
    "r_max",
    "n_steps",
    "output_stride",
    "termination_reason",
    "t_stop_s",
    "analytic",
    "git_commit",
    "git_dirty",
    "created_at",
    "orbitsim_version",
}

_EXPECTED_ANALYTIC_KEYS = {
    "eps0",
    "h0",
    "e",
    "a",
    "p",
    "T_orbit",
    "T_ref",
    "orbit_class",
}


def test_make_run_id_is_deterministic_and_normalized() -> None:
    id_int = make_run_id("e1a", "sun_earth", 1, "verlet", 2000)
    id_float = make_run_id("e1a", "sun_earth", 1.0, "verlet", 2000)
    assert id_int == id_float == "e1a__sun_earth__k1.0__verlet__N2000"

    assert make_run_id("e1b", "sun_earth", 1.2, "rk4", 100) == "e1b__sun_earth__k1.2__rk4__N100"
    assert format_k_token(math.sqrt(2.0)) == "1.41421356237"
    assert (
        make_run_id("e1a", "sun_earth", math.sqrt(2.0), "verlet", 2000)
        == "e1a__sun_earth__k1.41421356237__verlet__N2000"
    )


@pytest.mark.parametrize(
    ("experiment", "scenario", "k", "integrator", "N"),
    [
        ("", "sun_earth", 1.0, "verlet", 100),
        ("../evil", "sun_earth", 1.0, "verlet", 100),
        ("e1a", "sun/earth", 1.0, "verlet", 100),
        ("e1a", "sun_earth", 0.0, "verlet", 100),
        ("e1a", "sun_earth", -1.2, "verlet", 100),
        ("e1a", "sun_earth", math.nan, "verlet", 100),
        ("e1a", "sun_earth", 1.0, "ver let", 100),
        ("e1a", "sun_earth", 1.0, "verlet", 0),
        ("e1a", "sun_earth", 1.0, "verlet", True),
    ],
)
def test_make_run_id_rejects_invalid_inputs(
    experiment: str,
    scenario: str,
    k: float,
    integrator: str,
    N: int,
) -> None:
    with pytest.raises(ValueError):
        make_run_id(experiment, scenario, k, integrator, N)


@pytest.mark.parametrize(
    ("scenario", "k", "orbits", "ref_periods", "N", "integrator", "stride"),
    [
        (SUN_EARTH, 1.2, 2.0, None, 200, "verlet", None),
        (SUN_EARTH, math.sqrt(2.0), None, 2.0, 50, "verlet", 3),
        (SUN_EARTH, 1.6, None, 2.0, 50, "rk4", None),
        (EARTH_LEO, 0.95, 2.0, None, 200, "euler_cromer", 1),
    ],
)
def test_raw_run_round_trip_is_bit_identical_and_strict_schema(
    tmp_path: Path,
    scenario: object,
    k: float,
    orbits: float | None,
    ref_periods: float | None,
    N: int,
    integrator: str,
    stride: int | None,
) -> None:
    from orbitsim.constants import Scenario

    assert isinstance(scenario, Scenario)
    ic = make_initial_condition(scenario, k=k)
    result = simulate(
        ic,
        N=N,
        integrator=integrator,
        orbits=orbits,
        ref_periods=ref_periods,
        output_stride=stride,
    )

    meta = write_run("test_exp", result, data_dir=tmp_path)
    assert isinstance(meta, RunMetadata)
    assert isinstance(meta.analytic, AnalyticMetadata)

    run_dir = tmp_path / "runs" / meta.run_id
    csv_path = run_dir / TRAJECTORY_FILENAME
    meta_path = run_dir / METADATA_FILENAME
    assert csv_path.is_file()
    assert meta_path.is_file()

    # Periksa kontrak CSV: hanya 5 kolom, format %.17g, dan baris terakhir selalu ada
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))
    assert tuple(reader[0]) == TRAJECTORY_COLUMNS
    assert len(reader) - 1 == len(result.t)
    for row in reader[1:]:
        assert len(row) == 5
        for cell in row:
            val = float(cell)
            assert cell == f"{val:.17g}"
    assert float(reader[-1][0]) == result.t_stop_s

    # Periksa kontrak JSON: standar RFC 8259 (tanpa Infinity/NaN) dan semua field wajib ada
    raw_json_text = meta_path.read_text(encoding="utf-8")
    meta_dict = json.loads(raw_json_text)
    assert set(meta_dict.keys()) == _EXPECTED_META_KEYS
    assert set(meta_dict["analytic"].keys()) == _EXPECTED_ANALYTIC_KEYS
    assert meta_dict["orbitsim_version"] == __version__
    assert isinstance(meta_dict["git_dirty"], bool)
    assert len(meta_dict["git_commit"]) > 0
    datetime.fromisoformat(meta_dict["created_at"])

    if ic.orbit_class == "parabolic":
        assert meta_dict["analytic"]["a"] is None
        assert meta_dict["analytic"]["T_orbit"] is None

    # Round-trip bit-identik
    loaded = read_run(run_dir)
    assert isinstance(loaded, RawRun)
    assert loaded.metadata == meta
    assert loaded.t.tobytes() == result.t.tobytes()
    assert loaded.x.tobytes() == result.x.tobytes()
    assert loaded.y.tobytes() == result.y.tobytes()
    assert loaded.vx.tobytes() == result.vx.tobytes()
    assert loaded.vy.tobytes() == result.vy.tobytes()
    assert np.array_equal(loaded.t, result.t)
    assert loaded.t[-1] == result.t_stop_s


def test_read_run_rejects_analytic_or_extra_columns_in_csv(tmp_path: Path) -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.0)
    result = simulate(ic, N=20, ref_periods=1.0)
    meta = write_run("e1a", result, data_dir=tmp_path)

    csv_path = tmp_path / "runs" / meta.run_id / TRAJECTORY_FILENAME
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    tampered = [f"{lines[0]},eps"] + [f"{line},0.0" for line in lines[1:]]
    csv_path.write_text("\n".join(tampered) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="kolom"):
        read_run(tmp_path / "runs" / meta.run_id)


def test_git_provenance_reports_commit_in_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit, dirty = get_git_provenance()
    assert re.fullmatch(r"[0-9a-f]{40}", commit) is not None
    assert isinstance(dirty, bool)

    # Meskipun dipanggil dari direktori luar repo, commit paket orbitsim tetap tercatat
    monkeypatch.chdir(tmp_path)
    commit_from_tmp, _ = get_git_provenance()
    assert commit_from_tmp == commit

    assert get_git_provenance(tmp_path) == ("unknown", False)


def test_list_runs_and_package_raw_dataset(tmp_path: Path) -> None:
    assert list_runs(data_dir=tmp_path) == []

    zip_path = tmp_path / "out" / "dataset.zip"
    with pytest.raises(FileNotFoundError):
        package_raw_dataset(data_dir=tmp_path, output_path=zip_path)

    ic1 = make_initial_condition(SUN_EARTH, k=1.0)
    ic2 = make_initial_condition(SUN_EARTH, k=1.2)
    m1 = write_run("e1a", simulate(ic1, N=20, orbits=1.0), data_dir=tmp_path)
    m2 = write_run("e1b", simulate(ic2, N=20, orbits=1.0), data_dir=tmp_path)

    all_runs = list_runs(data_dir=tmp_path)
    assert [p.name for p in all_runs] == sorted([m1.run_id, m2.run_id])
    assert [p.name for p in list_runs(data_dir=tmp_path, experiment="e1a")] == [m1.run_id]

    packaged = package_raw_dataset(data_dir=tmp_path, output_path=zip_path)
    assert packaged == zip_path
    assert zip_path.is_file()
    assert zip_path.stat().st_size > 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(zf.namelist())
        expected = sorted(
            [
                f"data/runs/{m1.run_id}/{TRAJECTORY_FILENAME}",
                f"data/runs/{m1.run_id}/{METADATA_FILENAME}",
                f"data/runs/{m2.run_id}/{TRAJECTORY_FILENAME}",
                f"data/runs/{m2.run_id}/{METADATA_FILENAME}",
            ]
        )
        assert names == expected
        for meta_obj in (m1, m2):
            src_csv = (tmp_path / "runs" / meta_obj.run_id / TRAJECTORY_FILENAME).read_bytes()
            assert zf.read(f"data/runs/{meta_obj.run_id}/{TRAJECTORY_FILENAME}") == src_csv


def test_search_results_round_trip_and_package_inclusion(tmp_path: Path) -> None:
    assert SEARCH_RESULTS_SUFFIX == "__searches.json"
    expected_path = tmp_path / "runs" / "e3b__searches.json"
    assert search_results_path("e3b", data_dir=tmp_path) == expected_path
    assert list_search_results(data_dir=tmp_path) == []

    rec_circ = SearchRecord(
        sub_experiment="e3b_1",
        kind="circular",
        scenario="sun_earth",
        GM=SUN_EARTH.GM,
        r0=SUN_EARTH.r0,
        R_central=SUN_EARTH.R_central,
        integrator="verlet",
        N=250,
        dt_s=SUN_EARTH.T_ref / 250.0,
        r_max_factor=50.0,
        r_max=50.0 * SUN_EARTH.r0,
        t_end_s=2.0 * SUN_EARTH.T_ref,
        t_end_factor=None,
        ref_periods=2.0,
        k_bracket_low=0.9,
        k_bracket_high=1.1,
        tol=1e-8,
        k_found=0.99992104,
        k_low_final=0.999921036,
        k_high_final=0.999921044,
        bracket_width=8e-9,
        objective_value=1.2e-7,
        k_found_termination="t_end",
        n_iterations=34,
        n_evaluations=36,
        is_richardson_companion=False,
        run_id="e3b_1__sun_earth__k0.99992104__verlet__N250",
    )
    rec_esc = SearchRecord(
        sub_experiment="e3b_3",
        kind="escape_threshold",
        scenario="sun_earth",
        GM=SUN_EARTH.GM,
        r0=SUN_EARTH.r0,
        R_central=SUN_EARTH.R_central,
        integrator="verlet",
        N=500,
        dt_s=SUN_EARTH.T_ref / 500.0,
        r_max_factor=10.0,
        r_max=10.0 * SUN_EARTH.r0,
        t_end_s=1.2 * 0.5 * 5.5 ** 1.5 * SUN_EARTH.T_ref,
        t_end_factor=1.2,
        ref_periods=None,
        k_bracket_low=1.3,
        k_bracket_high=1.5,
        tol=1e-7,
        k_found=1.3484001,
        k_low_final=1.34840005,
        k_high_final=1.34840015,
        bracket_width=1e-7,
        objective_value=None,
        k_found_termination="escaped",
        n_iterations=21,
        n_evaluations=23,
        is_richardson_companion=True,
        run_id="e3b_3_rmax10__sun_earth__k1.3484001__verlet__N500",
    )

    search_results = build_search_results("e3b", "Uji pencarian E3b", (rec_circ, rec_esc))
    assert isinstance(search_results, SearchResults)
    assert search_results.orbitsim_version == __version__
    assert isinstance(search_results.git_dirty, bool)
    datetime.fromisoformat(search_results.created_at)

    written_path = write_search_results(search_results, data_dir=tmp_path)
    assert written_path == expected_path
    assert written_path.is_file()

    # File pencarian tidak boleh dikira sebagai direktori run mentah oleh list_runs
    assert list_runs(data_dir=tmp_path) == []
    assert list_search_results(data_dir=tmp_path) == [expected_path]
    assert list_search_results(data_dir=tmp_path, experiment="e3b") == [expected_path]
    assert list_search_results(data_dir=tmp_path, experiment="e3a") == []

    loaded = read_search_results(written_path)
    assert loaded == search_results

    # Pastikan hanya data mentah pencarian (tidak memuat kunci analitik/bias)
    raw_json = json.loads(written_path.read_text(encoding="utf-8"))
    for rec_dict in raw_json["records"]:
        assert "k_analytic" not in rec_dict
        assert "criteria_bias" not in rec_dict
        assert "numerical_error" not in rec_dict

    # Kemas ke zip hanya dengan berkas pencarian mentah (dan bersama run mentah)
    zip_only_search = tmp_path / "search_only.zip"
    package_raw_dataset(data_dir=tmp_path, output_path=zip_only_search)
    with zipfile.ZipFile(zip_only_search, "r") as zf:
        assert zf.namelist() == [f"data/runs/{written_path.name}"]

    ic = make_initial_condition(SUN_EARTH, k=1.0)
    m_run = write_run("e3a", simulate(ic, N=20, orbits=1.0), data_dir=tmp_path)
    zip_combined = tmp_path / "combined.zip"
    package_raw_dataset(data_dir=tmp_path, output_path=zip_combined)
    with zipfile.ZipFile(zip_combined, "r") as zf:
        assert sorted(zf.namelist()) == sorted(
            [
                f"data/runs/{m_run.run_id}/{TRAJECTORY_FILENAME}",
                f"data/runs/{m_run.run_id}/{METADATA_FILENAME}",
                f"data/runs/{written_path.name}",
            ]
        )


def test_read_search_results_rejects_invalid_payloads(tmp_path: Path) -> None:
    rec = SearchRecord(
        sub_experiment="e3b_1",
        kind="circular",
        scenario="sun_earth",
        GM=SUN_EARTH.GM,
        r0=SUN_EARTH.r0,
        R_central=SUN_EARTH.R_central,
        integrator="verlet",
        N=100,
        dt_s=SUN_EARTH.T_ref / 100.0,
        r_max_factor=50.0,
        r_max=50.0 * SUN_EARTH.r0,
        t_end_s=2.0 * SUN_EARTH.T_ref,
        t_end_factor=None,
        ref_periods=2.0,
        k_bracket_low=0.9,
        k_bracket_high=1.1,
        tol=1e-6,
        k_found=1.0,
        k_low_final=0.9999995,
        k_high_final=1.0000005,
        bracket_width=1e-6,
        objective_value=0.0,
        k_found_termination="t_end",
        n_iterations=20,
        n_evaluations=22,
        is_richardson_companion=False,
        run_id="e3b_1__sun_earth__k1.0__verlet__N100",
    )
    search_results = build_search_results("e3b", "Uji validasi", (rec,))
    path = write_search_results(search_results, data_dir=tmp_path)
    base_data = json.loads(path.read_text(encoding="utf-8"))

    # 1. Records kosong
    bad_empty = dict(base_data, records=[])
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_empty), encoding="utf-8")
    with pytest.raises(ValueError):
        read_search_results(bad_path)

    # 2. Mutasi berbagai field record tidak sah
    mutations: list[dict[str, object]] = [
        {"kind": "parabolic_unknown"},
        {"integrator": "leapfrog"},
        {"k_found_termination": "done"},
        {"N": 0},
        {"k_bracket_low": 1.1, "k_bracket_high": 0.9},
        {"k_found": -1.0},
        {"r_max_factor": 1.0},
    ]
    for patch in mutations:
        mutated_rec = dict(base_data["records"][0], **patch)
        payload = dict(base_data, records=[mutated_rec])
        bad_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises((ValueError, TypeError)):
            read_search_results(bad_path)

    # 3. Field wajib hilang
    missing_rec = dict(base_data["records"][0])
    missing_rec.pop("run_id")
    bad_path.write_text(json.dumps(dict(base_data, records=[missing_rec])), encoding="utf-8")
    with pytest.raises(ValueError):
        read_search_results(bad_path)


