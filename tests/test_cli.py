"""Smoke test ringan entrypoint CLI orbitsim (run, analyze, plot, package)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from orbitsim.__main__ import build_parser, main
from orbitsim.io import DERIVED_SUBDIR, RUNS_SUBDIR


def test_build_parser_parses_subcommands_and_options() -> None:
    parser = build_parser()

    args_run = parser.parse_args(["run", "experiments/e1a.yaml"])
    assert args_run.command == "run"
    assert args_run.config == Path("experiments/e1a.yaml")
    assert args_run.data_dir == Path("data")

    args_run_custom = parser.parse_args(
        ["run", "experiments/e1b.yaml", "--data-dir", "/tmp/custom_data"]
    )
    assert args_run_custom.data_dir == Path("/tmp/custom_data")

    args_analyze = parser.parse_args(["analyze", "all", "--data-dir", "/tmp/d"])
    assert args_analyze.command == "analyze"
    assert args_analyze.experiment == "all"
    assert args_analyze.data_dir == Path("/tmp/d")

    args_pkg = parser.parse_args(["package"])
    assert args_pkg.command == "package"
    assert args_pkg.data_dir == Path("data")
    assert args_pkg.output == Path("dataset.zip")

    args_pkg_short = parser.parse_args(["package", "--data-dir", "/tmp/d", "-o", "/tmp/out.zip"])
    assert args_pkg_short.data_dir == Path("/tmp/d")
    assert args_pkg_short.output == Path("/tmp/out.zip")

    args_plot = parser.parse_args(["plot", "F1"])
    assert args_plot.command == "plot"
    assert args_plot.figure == "F1"
    assert args_plot.poster is False
    assert args_plot.derived_dir == Path("data") / "derived"
    assert args_plot.figures_dir == Path("figures")

    args_plot_poster = parser.parse_args(
        [
            "plot",
            "all",
            "--poster",
            "--derived-dir",
            "/tmp/der",
            "--figures-dir",
            "/tmp/figs",
        ]
    )
    assert args_plot_poster.command == "plot"
    assert args_plot_poster.figure == "all"
    assert args_plot_poster.poster is True
    assert args_plot_poster.derived_dir == Path("/tmp/der")
    assert args_plot_poster.figures_dir == Path("/tmp/figs")


def test_cli_smoke_workflow_run_analyze_package(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_e1a = tmp_path / "e1a_smoke.yaml"
    cfg_e1a.write_text(
        """\
id: e1a
description: Smoke test E1a
integrator: verlet
N: 20
r_max_factor: 20
runs:
  - scenario: sun_earth
    k: 1.0
    t_end: {orbits: 1}
  - scenario: earth_leo
    k: 0.95
    t_end: {orbits: 1}
""",
        encoding="utf-8",
    )

    cfg_e1b = tmp_path / "e1b_smoke.yaml"
    cfg_e1b.write_text(
        """\
id: e1b
description: Smoke test E1b
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 20
t_end: {orbits: 1}
r_max_factor: 50
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    zip_path = tmp_path / "release" / "dataset.zip"

    assert main(["run", str(cfg_e1a), "--data-dir", str(data_dir)]) == 0
    assert main(["run", str(cfg_e1b), "--data-dir", str(data_dir)]) == 0
    assert len(list((data_dir / RUNS_SUBDIR).iterdir())) == 6

    assert main(["analyze", "e1a", "--data-dir", str(data_dir)]) == 0
    assert (data_dir / DERIVED_SUBDIR / "F1.csv").is_file()

    assert main(["analyze", "e1b", "--data-dir", str(data_dir)]) == 0
    assert (data_dir / DERIVED_SUBDIR / "F2.csv").is_file()

    assert main(["analyze", "all", "--data-dir", str(data_dir)]) == 0

    assert main(["package", "--data-dir", str(data_dir), "--output", str(zip_path)]) == 0
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert len(zf.namelist()) == 12

    captured = capsys.readouterr()
    assert "run" in captured.out.lower() or "selesai" in captured.out.lower()


def test_cli_smoke_analyze_e2a_to_e2d_and_prints_all_derived_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configs = {
        "e2a": """\
id: e2a
description: Smoke CLI E2a
scenario: sun_earth
k: 1.2
integrator: verlet
N: 20
t_end: {orbits: 2}
r_max_factor: 50
""",
        "e2b": """\
id: e2b
description: Smoke CLI E2b
scenario: sun_earth
k: 1.0
integrator: verlet
N: 20
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e2c": """\
id: e2c
description: Smoke CLI E2c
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
description: Smoke CLI E2d
scenario: sun_earth
k: [0.9, 1.0, 1.1]
integrator: verlet
N: [20, 40]
t_end: {orbits: 2}
r_max_factor: 50
""",
    }
    data_dir = tmp_path / "data"
    for exp_id, text in configs.items():
        cfg = tmp_path / f"{exp_id}_cli.yaml"
        cfg.write_text(text, encoding="utf-8")
        assert main(["run", str(cfg), "--data-dir", str(data_dir)]) == 0

    capsys.readouterr()
    assert main(["analyze", "e2a", "--data-dir", str(data_dir)]) == 0
    out_e2a = capsys.readouterr().out
    assert "F3.csv" in out_e2a
    assert "F10.csv" in out_e2a

    for exp_id, expected_file in (("e2b", "F4.csv"), ("e2c", "F5.csv"), ("e2d", "F6.csv")):
        assert main(["analyze", exp_id, "--data-dir", str(data_dir)]) == 0
        out = capsys.readouterr().out
        assert expected_file in out
        assert (data_dir / DERIVED_SUBDIR / expected_file).is_file()

    assert (data_dir / DERIVED_SUBDIR / "F3.csv").is_file()
    assert (data_dir / DERIVED_SUBDIR / "F10.csv").is_file()


def test_cli_smoke_analyze_e3a_and_e3b_and_packages_searches_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_e3a = tmp_path / "e3a_cli.yaml"
    cfg_e3a.write_text(
        """\
id: e3a
description: Smoke CLI E3a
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
        encoding="utf-8",
    )
    cfg_e3b = tmp_path / "e3b_cli.yaml"
    cfg_e3b.write_text(
        """\
id: e3b
description: Smoke CLI E3b
scenario: sun_earth
integrator: verlet
searches:
  - id: e3b_1
    kind: circular
    N: [30, 60]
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
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    zip_path = tmp_path / "e3_dataset.zip"

    assert main(["run", str(cfg_e3a), "--data-dir", str(data_dir)]) == 0
    assert main(["run", str(cfg_e3b), "--data-dir", str(data_dir)]) == 0
    capsys.readouterr()

    assert main(["analyze", "e3a", "--data-dir", str(data_dir)]) == 0
    assert "F7.csv" in capsys.readouterr().out
    assert (data_dir / DERIVED_SUBDIR / "F7.csv").is_file()

    assert main(["analyze", "e3b", "--data-dir", str(data_dir)]) == 0
    assert "F8.csv" in capsys.readouterr().out
    assert (data_dir / DERIVED_SUBDIR / "F8.csv").is_file()

    assert main(["package", "--data-dir", str(data_dir), "-o", str(zip_path)]) == 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert f"data/{RUNS_SUBDIR}/e3b__searches.json" in zf.namelist()


def test_cli_smoke_analyze_e3c_e3d_and_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    args_sum = parser.parse_args(["analyze", "summary", "--data-dir", "/tmp/d"])
    assert args_sum.command == "analyze"
    assert args_sum.experiment == "summary"

    cfg_e3c = tmp_path / "e3c_cli.yaml"
    cfg_e3c.write_text(
        """\
id: e3c
description: Smoke CLI E3c
scenario: sun_earth
k: 1.2
integrator: verlet
N: [50, 100, 200]
t_end: {orbits: 1}
r_max_factor: 50
""",
        encoding="utf-8",
    )
    cfg_e3d = tmp_path / "e3d_cli.yaml"
    cfg_e3d.write_text(
        """\
id: e3d
description: Smoke CLI E3d
scenario: sun_earth
k: 1.6
integrator: verlet
N: [50, 100, 200]
t_end: {ref_periods: 2}
r_max_factor: 50
""",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    assert main(["run", str(cfg_e3c), "--data-dir", str(data_dir)]) == 0
    assert main(["run", str(cfg_e3d), "--data-dir", str(data_dir)]) == 0
    capsys.readouterr()

    assert main(["analyze", "e3c", "--data-dir", str(data_dir)]) == 0
    assert "F9.csv" in capsys.readouterr().out
    assert (data_dir / DERIVED_SUBDIR / "F9.csv").is_file()

    assert main(["analyze", "e3d", "--data-dir", str(data_dir)]) == 0
    assert "F9.csv" in capsys.readouterr().out
    assert (data_dir / DERIVED_SUBDIR / "F9.csv").is_file()

    assert main(["analyze", "summary", "--data-dir", str(data_dir)]) == 0
    out_sum = capsys.readouterr().out
    assert "summary.json" in out_sum
    assert "summary.md" in out_sum
    assert (data_dir / DERIVED_SUBDIR / "summary.json").is_file()
    assert (data_dir / DERIVED_SUBDIR / "summary.md").is_file()


def test_cli_smoke_plot_f1_to_f10_and_all_without_runs_dir(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfgs = {
        "e1a": """\
id: e1a
description: CLI plot smoke E1a
integrator: verlet
N: 40
r_max_factor: 15
runs:
  - scenario: sun_earth
    k: [0.7, 1.0, 1.2]
    t_end: {orbits: 1}
  - scenario: earth_leo
    k: [1.0, 0.95]
    t_end: {orbits: 1}
""",
        "e1b": """\
id: e1b
description: CLI plot smoke E1b
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 20
t_end: {orbits: 2}
r_max_factor: 50
""",
        "e2a": """\
id: e2a
description: CLI plot smoke E2a
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 20
t_end: {orbits: 5}
r_max_factor: 50
""",
        "e2b": """\
id: e2b
description: CLI plot smoke E2b
scenario: sun_earth
k: [0.7, 1.0]
integrator: verlet
N: 40
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e2c": """\
id: e2c
description: CLI plot smoke E2c
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 40
t_end: {orbits: 1}
r_max_factor: 50
output_stride: 1
""",
        "e2d": """\
id: e2d
description: CLI plot smoke E2d
integrator: verlet
N: [20, 40]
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
description: CLI plot smoke E3a
integrator: verlet
N: 40
r_max_factor: 15
runs:
  - scenario: sun_earth
    k: [0.7, 1.0, 1.2]
    t_end: {orbits: 2}
  - scenario: sun_earth
    k: [sqrt2, 1.5]
    t_end: {ref_periods: 10}
""",
        "e3b": """\
id: e3b
description: CLI plot smoke E3b
scenario: sun_earth
integrator: verlet
searches:
  - id: e3b_1
    kind: circular
    N: [30, 60]
    k_bracket: [0.9, 1.1]
    tol: 1.0e-4
    t_end: {ref_periods: 2}
    r_max_factor: 50
  - id: e3b_2
    kind: escape_threshold
    N: [30, 60]
    r_max_factor: 15
    k_bracket: [1.2, 1.5]
    tol: 1.0e-4
    t_end_factor: 1.2
  - id: e3b_3
    kind: escape_threshold
    N: 40
    richardson_N: 20
    r_max_factor: [10, 20]
    k_bracket: [1.2, 1.5]
    tol: 1.0e-4
    t_end_factor: 1.2
""",
        "e3c": """\
id: e3c
description: CLI plot smoke E3c
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 50, 100, 200]
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e3d": """\
id: e3d
description: CLI plot smoke E3d
scenario: sun_earth
k: 1.6
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 50, 100, 200, 400]
t_end: {ref_periods: 2}
r_max_factor: 50
""",
    }
    data_dir = tmp_path / "data"
    for exp_id, text in cfgs.items():
        cfg = tmp_path / f"{exp_id}_plot_cli.yaml"
        cfg.write_text(text, encoding="utf-8")
        assert main(["run", str(cfg), "--data-dir", str(data_dir)]) == 0
    for exp_id in ("e1a", "e1b", "e2a", "e2b", "e2c", "e2d", "e3a", "e3b", "e3c", "e3d"):
        assert main(["analyze", exp_id, "--data-dir", str(data_dir)]) == 0

    # Isolasi ADR 0003: hapus seluruh data mentah sebelum menjalankan CLI plot
    shutil.rmtree(data_dir / RUNS_SUBDIR)
    assert not (data_dir / RUNS_SUBDIR).exists()

    derived_dir = data_dir / DERIVED_SUBDIR
    figures_dir = tmp_path / "figures"
    capsys.readouterr()

    all_fig_ids = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10")
    assert main(
        [
            "plot",
            "F6",
            "--derived-dir",
            str(derived_dir),
            "--figures-dir",
            str(tmp_path / "single_fig"),
        ]
    ) == 0
    out_single = capsys.readouterr().out
    assert "F6.pdf" in out_single
    assert "F6.png" in out_single
    assert (tmp_path / "single_fig" / "F6.pdf").is_file()
    assert (tmp_path / "single_fig" / "F6.png").is_file()

    assert main(
        [
            "plot",
            "all",
            "--derived-dir",
            str(derived_dir),
            "--figures-dir",
            str(figures_dir),
        ]
    ) == 0
    out_report = capsys.readouterr().out
    for fig_id in all_fig_ids:
        assert f"{fig_id}.pdf" in out_report
        assert f"{fig_id}.png" in out_report
        assert (figures_dir / f"{fig_id}.pdf").is_file()
        assert (figures_dir / f"{fig_id}.png").is_file()

    assert main(
        [
            "plot",
            "all",
            "--poster",
            "--derived-dir",
            str(derived_dir),
            "--figures-dir",
            str(figures_dir),
        ]
    ) == 0
    out_poster = capsys.readouterr().out
    assert "poster" in out_poster.lower()
    for fig_id in all_fig_ids:
        assert (figures_dir / f"{fig_id}_poster.pdf").is_file()
        assert (figures_dir / f"{fig_id}_poster.png").is_file()


def test_cli_returns_nonzero_on_error_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_cfg = tmp_path / "does_not_exist.yaml"
    assert main(["run", str(missing_cfg), "--data-dir", str(tmp_path)]) == 1
    assert main(["analyze", "unknown_exp", "--data-dir", str(tmp_path)]) == 1
    assert main(["package", "--data-dir", str(tmp_path), "--output", str(tmp_path / "x.zip")]) == 1
    assert main(["plot", "F99", "--derived-dir", str(tmp_path), "--figures-dir", str(tmp_path)]) == 1
    assert main(["plot", "F6", "--derived-dir", str(tmp_path), "--figures-dir", str(tmp_path)]) == 1
    assert main(["plot", "F10", "--derived-dir", str(tmp_path), "--figures-dir", str(tmp_path)]) == 1
    assert main(["plot", "all", "--derived-dir", str(tmp_path), "--figures-dir", str(tmp_path)]) == 1

    captured = capsys.readouterr()
    assert len(captured.err.strip()) > 0


def test_cli_subprocess_module_and_console_script_help(tmp_path: Path) -> None:
    proc_mod = subprocess.run(
        [sys.executable, "-m", "orbitsim", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_mod.returncode == 0
    assert "run" in proc_mod.stdout
    assert "analyze" in proc_mod.stdout
    assert "plot" in proc_mod.stdout
    assert "package" in proc_mod.stdout

    orbitsim_bin = shutil.which("orbitsim")
    assert orbitsim_bin is not None
    proc_bin = subprocess.run(
        [orbitsim_bin, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bin.returncode == 0
    assert "orbitsim" in proc_bin.stdout

    cfg = tmp_path / "mini.yaml"
    cfg.write_text(
        """\
id: e3c
description: Subprocess wiring smoke test
scenario: sun_earth
k: 1.2
integrator: verlet
N: [25, 50, 100]
t_end: {orbits: 1}
""",
        encoding="utf-8",
    )
    data_dir = tmp_path / "sub_data"
    proc_run = subprocess.run(
        [sys.executable, "-m", "orbitsim", "run", str(cfg), "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_run.returncode == 0
    assert (data_dir / RUNS_SUBDIR / "e3c__sun_earth__k1.2__verlet__N100").is_dir()

    proc_analyze = subprocess.run(
        [sys.executable, "-m", "orbitsim", "analyze", "e3c", "--data-dir", str(data_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_analyze.returncode == 0
    shutil.rmtree(data_dir / RUNS_SUBDIR)

    figs_dir = tmp_path / "sub_figs"
    proc_plot = subprocess.run(
        [
            sys.executable,
            "-m",
            "orbitsim",
            "plot",
            "F9",
            "--poster",
            "--derived-dir",
            str(data_dir / DERIVED_SUBDIR),
            "--figures-dir",
            str(figs_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_plot.returncode == 0
    assert (figs_dir / "F9_poster.pdf").is_file()
    assert (figs_dir / "F9_poster.png").is_file()


def test_cli_parser_animate_and_all() -> None:
    parser = build_parser()
    args_anim = parser.parse_args(["animate", "gallery"])
    assert args_anim.command == "animate"
    assert args_anim.clip == "gallery"
    assert args_anim.fmt == "auto"
    assert args_anim.frames == 300
    assert args_anim.animations_dir == Path("animations")

    args_anim_custom = parser.parse_args(
        ["animate", "all", "--frames", "5", "--format", "gif", "--animations-dir", "/tmp/a"]
    )
    assert args_anim_custom.frames == 5
    assert args_anim_custom.fmt == "gif"
    assert args_anim_custom.animations_dir == Path("/tmp/a")

    args_all = parser.parse_args(["all", "--experiments-dir", "/tmp/x", "-o", "/tmp/o.zip"])
    assert args_all.command == "all"
    assert args_all.experiments_dir == Path("/tmp/x")
    assert args_all.output == Path("/tmp/o.zip")


def test_cli_smoke_animate_and_all_with_minimal_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    (exp_dir / "e1a.yaml").write_text(
        """\
id: e1a
description: Smoke E1a
integrator: verlet
N: 20
r_max_factor: 50
runs:
  - scenario: sun_earth
    k: [0.7, 1.0, 1.2]
    t_end: {orbits: 1}
  - scenario: sun_earth
    k: [sqrt2, 1.6]
    t_end: {ref_periods: 1}
""",
        encoding="utf-8",
    )
    (exp_dir / "e1b.yaml").write_text(
        """\
id: e1b
description: Smoke E1b
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 100
t_end: {orbits: 2}
r_max_factor: 50
""",
        encoding="utf-8",
    )
    data_dir = tmp_path / "data"
    anim_dir = tmp_path / "anim"
    zip_path = tmp_path / "out" / "dataset.zip"

    assert (
        main(
            [
                "all",
                "--experiments-dir",
                str(exp_dir),
                "--data-dir",
                str(data_dir),
                "--figures-dir",
                str(tmp_path / "figs"),
                "--animations-dir",
                str(anim_dir),
                "--frames",
                "3",
                "--format",
                "gif",
                "-o",
                str(zip_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Reproduksi penuh selesai" in out
    assert (anim_dir / "gallery.gif").stat().st_size > 0
    assert (anim_dir / "euler_vs_verlet.gif").stat().st_size > 0
    assert zip_path.is_file()
    assert (data_dir / DERIVED_SUBDIR / "summary.json").is_file()

    other = tmp_path / "anim2"
    assert (
        main(
            [
                "animate",
                "gallery",
                "--data-dir",
                str(data_dir),
                "--animations-dir",
                str(other),
                "--frames",
                "2",
                "--format",
                "gif",
            ]
        )
        == 0
    )
    assert (other / "gallery.gif").stat().st_size > 0


def test_cli_animate_missing_data_returns_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        ["animate", "gallery", "--data-dir", str(tmp_path / "none"), "--format", "gif"]
    )
    assert code == 1
    assert "Galat" in capsys.readouterr().err
