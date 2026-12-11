"""Pengujian Seam 2 untuk parsing konfigurasi YAML dan orkestrasi eksperimen."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from orbitsim.constants import SUN_EARTH
from orbitsim.experiment import (
    ExperimentConfig,
    RunSpec,
    TimeHorizon,
    load_experiment_config,
    run_experiment,
)
from orbitsim.io import METADATA_FILENAME, TRAJECTORY_FILENAME, read_run

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1] / "experiments"


def test_load_e1a_yaml_expands_all_eight_runs() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e1a.yaml")
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.id == "e1a"
    assert cfg.description.strip()
    assert len(cfg.run_specs) == 8

    sun_runs = [r for r in cfg.run_specs if r.scenario == "sun_earth"]
    leo_runs = [r for r in cfg.run_specs if r.scenario == "earth_leo"]
    assert len(sun_runs) == 5
    assert len(leo_runs) == 3

    for spec in cfg.run_specs:
        assert isinstance(spec, RunSpec)
        assert spec.integrator == "verlet"
        assert spec.N == 2000
        assert spec.r_max_factor == 50.0

    sun_ks = [r.k for r in sun_runs]
    assert sun_ks[0] == pytest.approx(0.7)
    assert sun_ks[1] == pytest.approx(1.0)
    assert sun_ks[2] == pytest.approx(1.2)
    assert sun_ks[3] == pytest.approx(math.sqrt(2.0), rel=1e-15, abs=0.0)
    assert sun_ks[4] == pytest.approx(1.6)
    assert sun_runs[0].t_end == TimeHorizon(unit="orbits", value=3.0)
    assert sun_runs[3].t_end.unit == "ref_periods"
    assert sun_runs[4].t_end.unit == "ref_periods"

    leo_ks = [r.k for r in leo_runs]
    assert sorted(k for k in leo_ks if k is not None) == pytest.approx([0.95, 1.0, 1.5])
    leo_by_k = {r.k: r for r in leo_runs}
    assert leo_by_k[1.0].t_end == TimeHorizon(unit="orbits", value=3.0)
    assert leo_by_k[0.95].t_end == TimeHorizon(unit="orbits", value=3.0)
    assert leo_by_k[1.5].t_end.unit == "ref_periods"


def test_load_e1b_yaml_expands_four_integrators() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e1b.yaml")
    assert cfg.id == "e1b"
    assert len(cfg.run_specs) == 4
    assert [r.integrator for r in cfg.run_specs] == ["euler", "euler_cromer", "verlet", "rk4"]
    for spec in cfg.run_specs:
        assert spec.scenario == "sun_earth"
        assert spec.k == pytest.approx(1.2)
        assert spec.N == 100
        assert spec.t_end == TimeHorizon(unit="orbits", value=10.0)
        assert spec.r_max_factor == 50.0


def test_load_e2a_yaml_expands_four_integrators_long_term() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e2a.yaml")
    assert cfg.id == "e2a"
    assert cfg.description.strip()
    assert len(cfg.run_specs) == 4
    assert [r.integrator for r in cfg.run_specs] == ["euler", "euler_cromer", "verlet", "rk4"]
    for spec in cfg.run_specs:
        assert spec.scenario == "sun_earth"
        assert spec.k == pytest.approx(1.2)
        assert spec.N == 200
        assert spec.t_end == TimeHorizon(unit="orbits", value=100.0)
        assert spec.r_max_factor == 50.0


def test_load_e2b_yaml_expands_eight_bound_orbits() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e2b.yaml")
    assert cfg.id == "e2b"
    assert cfg.description.strip()
    assert len(cfg.run_specs) == 8

    sun_runs = [r for r in cfg.run_specs if r.scenario == "sun_earth"]
    leo_runs = [r for r in cfg.run_specs if r.scenario == "earth_leo"]
    assert len(sun_runs) == 7
    assert len(leo_runs) == 1
    assert [r.k for r in sun_runs] == pytest.approx([0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3])
    assert leo_runs[0].k == pytest.approx(1.0)

    for spec in cfg.run_specs:
        assert spec.integrator == "verlet"
        assert spec.N == 2000
        assert spec.t_end == TimeHorizon(unit="orbits", value=3.0)
        assert spec.r_max_factor == 50.0


def test_load_e2c_yaml_requires_unit_output_stride() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e2c.yaml")
    assert cfg.id == "e2c"
    assert cfg.description.strip()
    assert len(cfg.run_specs) == 4
    assert [r.integrator for r in cfg.run_specs] == ["euler", "euler_cromer", "verlet", "rk4"]
    for spec in cfg.run_specs:
        assert spec.scenario == "sun_earth"
        assert spec.k == pytest.approx(1.2)
        assert spec.N == 2000
        assert spec.t_end == TimeHorizon(unit="orbits", value=1.0)
        assert spec.r_max_factor == 50.0
        assert spec.output_stride == 1


def test_load_e2d_yaml_expands_two_scenarios_and_two_resolutions() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e2d.yaml")
    assert cfg.id == "e2d"
    assert cfg.description.strip()
    assert len(cfg.run_specs) == 22

    sun_runs = [r for r in cfg.run_specs if r.scenario == "sun_earth"]
    leo_runs = [r for r in cfg.run_specs if r.scenario == "earth_leo"]
    assert len(sun_runs) == 14
    assert len(leo_runs) == 8
    assert sorted({r.k for r in sun_runs if r.k is not None}) == pytest.approx(
        [0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3]
    )
    assert sorted({r.k for r in leo_runs if r.k is not None}) == pytest.approx([1.0, 1.1, 1.2, 1.3])
    assert {r.N for r in cfg.run_specs} == {2000, 4000}

    for spec in cfg.run_specs:
        assert spec.integrator == "verlet"
        assert spec.t_end == TimeHorizon(unit="orbits", value=5.0)
        assert spec.r_max_factor == 50.0


def test_load_config_expands_lists_v0_and_all_time_units(tmp_path: Path) -> None:
    cfg_path = tmp_path / "custom.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "id: custom_exp",
                "description: Uji ekspansi parameter daftar",
                "runs:",
                "  - scenario: sun_earth",
                f"    v0: [{SUN_EARTH.v_circular!r}, {1.2 * SUN_EARTH.v_circular!r}]",
                "    integrators: [verlet, rk4]",
                "    N: [20, 40]",
                "    t_end: {seconds: 86400}",
                "    r_max_factor: 10",
                "    output_stride: 2",
                "  - scenario: earth_leo",
                "    k: sqrt(2)",
                "    N: 30",
                "    t_end: {ref_periods: 1.5}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_experiment_config(cfg_path)
    assert cfg.id == "custom_exp"
    assert len(cfg.run_specs) == 2 * 2 * 2 + 1
    assert cfg.run_specs[0].v0 == pytest.approx(SUN_EARTH.v_circular)
    assert cfg.run_specs[0].k is None
    assert cfg.run_specs[0].output_stride == 2
    assert cfg.run_specs[0].t_end == TimeHorizon(unit="seconds", value=86400.0)
    assert cfg.run_specs[-1].integrator == "verlet"
    assert cfg.run_specs[-1].k == pytest.approx(math.sqrt(2.0), rel=1e-15)
    assert cfg.run_specs[-1].t_end == TimeHorizon(unit="ref_periods", value=1.5)


@pytest.mark.parametrize(
    "yaml_text",
    [
        # Kunci tak dikenal
        "id: bad\ndescription: x\nscenario: sun_earth\nk: 1.0\nN: 20\nt_end: {orbits: 1}\nunknown_key: 1\n",
        # k dan v0 bersamaan
        "id: bad\ndescription: x\nscenario: sun_earth\nk: 1.0\nv0: 30000\nN: 20\nt_end: {orbits: 1}\n",
        # Tanpa k maupun v0
        "id: bad\ndescription: x\nscenario: sun_earth\nN: 20\nt_end: {orbits: 1}\n",
        # orbits dipakai pada lintasan lepas
        "id: bad\ndescription: x\nscenario: sun_earth\nk: 1.6\nN: 20\nt_end: {orbits: 1}\n",
        # t_end multi-kunci
        "id: bad\ndescription: x\nscenario: sun_earth\nk: 1.0\nN: 20\nt_end: {orbits: 1, ref_periods: 1}\n",
        # t_end negatif
        "id: bad\ndescription: x\nscenario: sun_earth\nk: 1.0\nN: 20\nt_end: {seconds: -10}\n",
        # N berupa bool
        "id: bad\ndescription: x\nscenario: sun_earth\nk: 1.0\nN: true\nt_end: {orbits: 1}\n",
        # Duplikat run_id dalam satu konfigurasi
        "id: bad\ndescription: x\nscenario: sun_earth\nk: [1, 1.0]\nN: 20\nt_end: {orbits: 1}\n",
        # Integrator tidak dikenal
        "id: bad\ndescription: x\nscenario: sun_earth\nk: 1.0\nintegrator: leapfrog\nN: 20\nt_end: {orbits: 1}\n",
    ],
)
def test_load_experiment_config_rejects_invalid_yaml(tmp_path: Path, yaml_text: str) -> None:
    cfg_path = tmp_path / "invalid.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_experiment_config(cfg_path)


def test_run_experiment_executes_and_persists_raw_runs(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mini.yaml"
    cfg_path.write_text(
        """\
id: mini_e1
description: Mini run untuk verifikasi Seam 2
scenario: sun_earth
k: [1.0, 1.2]
integrators: [verlet, rk4]
N: 40
t_end: {orbits: 1}
r_max_factor: 50
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    metas = run_experiment(cfg_path, data_dir=data_dir)
    assert len(metas) == 4

    for meta in metas:
        run_dir = data_dir / "runs" / meta.run_id
        assert (run_dir / TRAJECTORY_FILENAME).is_file()
        assert (run_dir / METADATA_FILENAME).is_file()
        raw = read_run(run_dir)
        assert raw.metadata == meta
        assert raw.t[-1] == meta.t_stop_s
