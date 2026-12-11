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
    TRAJECTORY_COLUMNS,
    TRAJECTORY_FILENAME,
    AnalyticMetadata,
    RawRun,
    RunMetadata,
    format_k_token,
    get_git_provenance,
    list_runs,
    make_run_id,
    package_raw_dataset,
    read_run,
    write_run,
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
