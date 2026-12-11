"""Pengujian Seam 2 untuk parsing konfigurasi YAML dan orkestrasi eksperimen."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from orbitsim.constants import SUN_EARTH
from orbitsim.experiment import (
    BisectionResult,
    CircularSearchResult,
    EscapeSearchResult,
    ExperimentConfig,
    GoldenSectionResult,
    RunSpec,
    SearchSpec,
    TimeHorizon,
    bisection_threshold,
    escape_search_t_end_s,
    golden_section_minimize,
    load_experiment_config,
    run_experiment,
    search_circular_k,
    search_escape_threshold_k,
)
from orbitsim.initial_conditions import escape_k_threshold, make_initial_condition
from orbitsim.io import (
    METADATA_FILENAME,
    TRAJECTORY_FILENAME,
    list_search_results,
    read_run,
    read_search_results,
)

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


def test_golden_section_minimize_finds_unimodal_minima_and_validates_inputs() -> None:
    res_quad = golden_section_minimize(lambda x: (x - 1.23456) ** 2, 0.9, 1.5, tol=1e-9)
    assert isinstance(res_quad, GoldenSectionResult)
    assert res_quad.x_min == pytest.approx(1.23456, abs=1e-8)
    assert res_quad.f_min == pytest.approx(0.0, abs=1e-16)
    assert res_quad.x_low <= res_quad.x_min <= res_quad.x_high
    assert res_quad.bracket_width <= 1e-9
    assert res_quad.n_iterations > 0
    assert res_quad.n_evaluations == res_quad.n_iterations + 2

    res_abs = golden_section_minimize(lambda x: abs(x - 0.9999), 0.9, 1.1, tol=1e-8)
    assert res_abs.x_min == pytest.approx(0.9999, abs=1e-8)
    assert res_abs.bracket_width <= 1e-8

    for bad_args in (
        (1.0, 1.0, 1e-6, 100),
        (1.2, 1.0, 1e-6, 100),
        (0.9, 1.1, 0.0, 100),
        (0.9, 1.1, -1e-5, 100),
        (0.9, 1.1, math.nan, 100),
        (0.9, 1.1, 1e-6, 0),
    ):
        lo, hi, tol, max_it = bad_args
        with pytest.raises(ValueError):
            golden_section_minimize(lambda x: x * x, lo, hi, tol=tol, max_iter=max_it)


def test_bisection_threshold_finds_root_and_validates_brackets() -> None:
    target = 1.40028
    res = bisection_threshold(lambda x: x >= target, 1.3, 1.5, tol=1e-7)
    assert isinstance(res, BisectionResult)
    assert res.x_mid == pytest.approx(target, abs=1e-7)
    assert res.x_low < target <= res.x_high
    assert res.bracket_width <= 1e-7
    assert res.n_iterations > 0
    assert res.n_evaluations == res.n_iterations + 2

    # Selang yang tidak mengurung transisi False -> True harus ditolak
    with pytest.raises(ValueError):
        bisection_threshold(lambda _x: False, 1.3, 1.5, tol=1e-6)
    with pytest.raises(ValueError):
        bisection_threshold(lambda _x: True, 1.3, 1.5, tol=1e-6)
    with pytest.raises(ValueError):
        bisection_threshold(lambda x: x < target, 1.3, 1.5, tol=1e-6)
    with pytest.raises(ValueError):
        bisection_threshold(lambda x: x >= target, 1.5, 1.3, tol=1e-6)
    with pytest.raises(ValueError):
        bisection_threshold(lambda x: x >= target, 1.3, 1.5, tol=0.0)


def test_search_circular_k_converges_monotonically_with_N() -> None:
    ns = (100, 200, 400)
    errors: list[float] = []
    for n_val in ns:
        res = search_circular_k(
            SUN_EARTH,
            N=n_val,
            integrator="verlet",
            k_bracket=(0.9, 1.1),
            tol=1e-7,
            ref_periods=2.0,
        )
        assert isinstance(res, CircularSearchResult)
        assert res.bracket_width <= 1e-7
        assert res.objective_value < 1e-6
        assert res.simulation_result.N == n_val
        assert res.simulation_result.termination_reason == "t_end"
        # Untuk Verlet orde-2, k_lingkar(N) ~ sqrt(1 - (pi/N)^2) sehingga |k - 1| = O(N^-2)
        expected_verlet_k = math.sqrt(1.0 - (math.pi / n_val) ** 2)
        assert abs(res.k_found - expected_verlet_k) < 1e-5
        errors.append(abs(res.k_found - 1.0))

    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-4


def test_search_escape_threshold_k_uses_apocenter_and_converges_with_N() -> None:
    from orbitsim.simulate import simulate

    r_max_factor = 15.0
    k_ana = escape_k_threshold(r_max_factor)
    ic_ana = make_initial_condition(SUN_EARTH, k=k_ana)
    assert ic_ana.T_orbit is not None

    t_end_s = escape_search_t_end_s(SUN_EARTH, r_max_factor, t_end_factor=1.2)
    assert t_end_s == pytest.approx(1.2 * 0.5 * ic_ana.T_orbit, rel=1e-12)

    # Pastikan batas bawah terikat berhenti dini pada apocenter_reached sebelum t_end_s
    low_probe = simulate(
        make_initial_condition(SUN_EARTH, k=1.3),
        N=80,
        integrator="verlet",
        t_end_s=t_end_s,
        r_max_factor=r_max_factor,
        stop_at_apocenter=True,
    )
    assert low_probe.termination_reason == "apocenter_reached"
    assert low_probe.t_stop_s < 0.5 * t_end_s

    errors: list[float] = []
    for n_val in (80, 160, 320):
        res = search_escape_threshold_k(
            SUN_EARTH,
            N=n_val,
            r_max_factor=r_max_factor,
            integrator="verlet",
            k_bracket=(1.3, 1.5),
            tol=1e-5,
            t_end_factor=1.2,
        )
        assert isinstance(res, EscapeSearchResult)
        assert res.t_end_s == pytest.approx(t_end_s, rel=1e-15)
        assert res.bracket_width <= 1e-5
        assert res.simulation_result.N == n_val
        assert res.simulation_result.termination_reason in {"escaped", "apocenter_reached"}
        errors.append(abs(res.k_found - k_ana))

    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-4


def test_load_e3a_yaml_expands_ten_k_variations() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e3a.yaml")
    assert cfg.id == "e3a"
    assert cfg.description.strip()
    assert cfg.search_specs == ()
    assert len(cfg.run_specs) == 10

    expected_ks = [0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3, math.sqrt(2.0), 1.5, 1.8]
    for spec, exp_k in zip(cfg.run_specs, expected_ks, strict=True):
        assert spec.scenario == "sun_earth"
        assert spec.integrator == "verlet"
        assert spec.N == 2000
        assert spec.r_max_factor == 50.0
        assert spec.k == pytest.approx(exp_k, rel=1e-15, abs=0.0)

    for bound_spec in cfg.run_specs[:7]:
        assert bound_spec.t_end == TimeHorizon(unit="orbits", value=3.0)
    for unbound_spec in cfg.run_specs[7:]:
        assert unbound_spec.t_end == TimeHorizon(unit="ref_periods", value=40.0)


def test_load_e3b_yaml_expands_eighteen_search_specs() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e3b.yaml")
    assert cfg.id == "e3b"
    assert cfg.description.strip()
    assert cfg.run_specs == ()
    assert len(cfg.search_specs) == 18

    e3b_1 = [s for s in cfg.search_specs if s.sub_experiment == "e3b_1"]
    e3b_2 = [s for s in cfg.search_specs if s.sub_experiment == "e3b_2"]
    e3b_3 = [s for s in cfg.search_specs if s.sub_experiment == "e3b_3"]

    assert len(e3b_1) == 4
    assert all(isinstance(s, SearchSpec) and s.kind == "circular" for s in e3b_1)
    assert [s.N for s in e3b_1] == [250, 500, 1000, 2000]
    assert all(s.tol == pytest.approx(1e-8) for s in e3b_1)
    assert all(s.t_end == TimeHorizon(unit="ref_periods", value=2.0) for s in e3b_1)
    assert all(not s.is_richardson_companion for s in e3b_1)

    assert len(e3b_2) == 4
    assert all(s.kind == "escape_threshold" for s in e3b_2)
    assert [s.N for s in e3b_2] == [250, 500, 1000, 2000]
    assert all(s.r_max_factor == 50.0 for s in e3b_2)
    assert all(s.tol == pytest.approx(1e-7) for s in e3b_2)
    assert all(s.t_end_factor == pytest.approx(1.2) for s in e3b_2)
    assert all(not s.is_richardson_companion for s in e3b_2)

    assert len(e3b_3) == 10
    e3b_3_primary = [s for s in e3b_3 if not s.is_richardson_companion]
    e3b_3_companion = [s for s in e3b_3 if s.is_richardson_companion]
    assert len(e3b_3_primary) == 5
    assert len(e3b_3_companion) == 5
    assert [s.r_max_factor for s in e3b_3_primary] == [10.0, 20.0, 50.0, 100.0, 200.0]
    assert [s.r_max_factor for s in e3b_3_companion] == [10.0, 20.0, 50.0, 100.0, 200.0]
    assert all(s.N == 1000 for s in e3b_3_primary)
    assert all(s.N == 500 for s in e3b_3_companion)


def test_load_e3c_yaml_expands_36_elliptic_convergence_runs() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e3c.yaml")
    assert cfg.id == "e3c"
    assert cfg.description.strip()
    assert cfg.search_specs == ()
    assert len(cfg.run_specs) == 36

    expected_integrators = ["euler", "euler_cromer", "verlet", "rk4"]
    expected_ns = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]

    for integ in expected_integrators:
        integ_runs = [r for r in cfg.run_specs if r.integrator == integ]
        assert [r.N for r in integ_runs] == expected_ns

    for spec in cfg.run_specs:
        assert spec.scenario == "sun_earth"
        assert spec.k == pytest.approx(1.2)
        assert spec.t_end == TimeHorizon(unit="orbits", value=1.0)
        assert spec.r_max_factor == 50.0


def test_load_e3d_yaml_expands_36_hyperbolic_convergence_runs() -> None:
    cfg = load_experiment_config(EXPERIMENTS_DIR / "e3d.yaml")
    assert cfg.id == "e3d"
    assert cfg.description.strip()
    assert cfg.search_specs == ()
    assert len(cfg.run_specs) == 36

    expected_integrators = ["euler", "euler_cromer", "verlet", "rk4"]
    expected_ns = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]

    for integ in expected_integrators:
        integ_runs = [r for r in cfg.run_specs if r.integrator == integ]
        assert [r.N for r in integ_runs] == expected_ns

    for spec in cfg.run_specs:
        assert spec.scenario == "sun_earth"
        assert spec.k == pytest.approx(1.6)
        assert spec.t_end == TimeHorizon(unit="ref_periods", value=2.0)
        assert spec.r_max_factor == 50.0


@pytest.mark.parametrize(
    "yaml_text",
    [
        # Mencampur runs dan searches bersamaan
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nN: 20\nt_end: {ref_periods: 1}\n"
            "k: 1.0\nruns:\n  - k: 1.0\nsearches:\n  - id: s1\n    kind: circular\n"
            "    k_bracket: [0.9, 1.1]\n    tol: 1e-5\n"
        ),
        # kind tidak dikenal
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nsearches:\n  - id: s1\n"
            "    kind: unknown\n    N: 20\n    k_bracket: [0.9, 1.1]\n    tol: 1e-5\n"
            "    t_end: {ref_periods: 2}\n"
        ),
        # k_bracket terbalik
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nsearches:\n  - id: s1\n"
            "    kind: circular\n    N: 20\n    k_bracket: [1.1, 0.9]\n    tol: 1e-5\n"
            "    t_end: {ref_periods: 2}\n"
        ),
        # tol >= lebar bracket
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nsearches:\n  - id: s1\n"
            "    kind: circular\n    N: 20\n    k_bracket: [0.9, 1.1]\n    tol: 0.25\n"
            "    t_end: {ref_periods: 2}\n"
        ),
        # circular memakai t_end orbits
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nsearches:\n  - id: s1\n"
            "    kind: circular\n    N: 20\n    k_bracket: [0.9, 1.1]\n    tol: 1e-5\n"
            "    t_end: {orbits: 1}\n"
        ),
        # escape_threshold memakai t_end alih-alih t_end_factor
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nsearches:\n  - id: s1\n"
            "    kind: escape_threshold\n    N: 20\n    r_max_factor: 10\n"
            "    k_bracket: [1.3, 1.5]\n    tol: 1e-5\n    t_end: {ref_periods: 2}\n"
        ),
        # richardson_N bukan kelipatan/setengah N
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nsearches:\n  - id: s1\n"
            "    kind: escape_threshold\n    N: 100\n    richardson_N: 30\n"
            "    r_max_factor: 10\n    k_bracket: [1.3, 1.5]\n    tol: 1e-5\n"
        ),
        # Duplikat search spec
        (
            "id: bad\ndescription: x\nscenario: sun_earth\nsearches:\n  - id: s1\n"
            "    kind: circular\n    N: [20, 20]\n    k_bracket: [0.9, 1.1]\n    tol: 1e-5\n"
            "    t_end: {ref_periods: 2}\n"
        ),
    ],
)
def test_load_experiment_config_rejects_invalid_search_yaml(
    tmp_path: Path, yaml_text: str
) -> None:
    cfg_path = tmp_path / "bad_search.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_experiment_config(cfg_path)


def test_run_experiment_executes_search_yaml_and_persists_raw_artifacts(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mini_e3b.yaml"
    cfg_path.write_text(
        """\
id: e3b
description: Mini E3b untuk verifikasi Seam 2
scenario: sun_earth
integrator: verlet
searches:
  - id: e3b_1
    kind: circular
    N: [40, 80]
    k_bracket: [0.9, 1.1]
    tol: 1.0e-5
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
    N: 80
    richardson_N: 40
    r_max_factor: [10, 15]
    k_bracket: [1.2, 1.5]
    tol: 1.0e-4
    t_end_factor: 1.2
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    metas = run_experiment(cfg_path, data_dir=data_dir)
    assert len(metas) == 8

    result_files = list_search_results(data_dir=data_dir)
    assert result_files == [data_dir / "runs" / "e3b__searches.json"]
    search_results = read_search_results(result_files[0])
    assert search_results.experiment == "e3b"
    assert len(search_results.records) == 8

    meta_by_id = {m.run_id: m for m in metas}
    for rec in search_results.records:
        assert rec.run_id in meta_by_id
        raw = read_run(data_dir / "runs" / rec.run_id)
        assert raw.metadata == meta_by_id[rec.run_id]

