"""Pengujian Seam 3 untuk gaya visual terpusat, isolasi ADR 0003, dan grafik F1–F10."""

from __future__ import annotations

import ast
import csv
import math
import shutil
import warnings
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.patches import Circle, Polygon
from PIL import Image

import orbitsim.plotting as plotting_mod
from orbitsim.analysis import (
    F3_COLUMNS,
    F6_COLUMNS,
    F7_COLUMNS,
    F8_COLUMNS,
    F9_COLUMNS,
    F10_COLUMNS,
    analyze_experiment,
)
from orbitsim.constants import R_EARTH
from orbitsim.experiment import run_experiment
from orbitsim.integrators import INTEGRATORS
from orbitsim.plotting import (
    EXPORT_DPI,
    INTEGRATOR_COLORS,
    INTEGRATOR_ORDER,
    INTEGRATOR_STYLES,
    PLANNED_FIGURES,
    REFERENCE_COLOR,
    SCENARIO_COLORS,
    SCENARIO_MARKERS,
    SUPPORTED_FIGURES,
    PlotResult,
    get_matplotlib_rc,
    plot_f1,
    plot_f2,
    plot_f3,
    plot_f4,
    plot_f5,
    plot_f6,
    plot_f7,
    plot_f8,
    plot_f9,
    plot_f10,
    plot_figure,
    plot_figures,
)


def _assert_valid_outputs(result: PlotResult) -> None:
    assert result.dpi == EXPORT_DPI
    assert result.pdf_path.is_file()
    assert result.png_path.is_file()
    assert result.pdf_path.stat().st_size > 1000
    assert result.png_path.stat().st_size > 1000

    pdf_bytes = result.pdf_path.read_bytes()
    png_header = result.png_path.read_bytes()[:8]
    assert pdf_bytes.startswith(b"%PDF-")
    assert b"/Type /Page" in pdf_bytes
    assert png_header == b"\x89PNG\r\n\x1a\n"

    with Image.open(result.png_path) as img:
        dpi_info = img.info.get("dpi")
        assert dpi_info is not None
        assert float(dpi_info[0]) == pytest.approx(EXPORT_DPI, abs=1.0)
        assert float(dpi_info[1]) == pytest.approx(EXPORT_DPI, abs=1.0)


@pytest.fixture(scope="module")
def derived_only_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Bangun data turunan F1–F10 mini lalu hapus seluruh data/runs/ demi uji isolasi ADR 0003."""
    root = tmp_path_factory.mktemp("seam3_pipeline")
    staging_data = root / "staging_data"
    cfg_dir = root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    configs: dict[str, str] = {
        "e1a.yaml": """\
id: e1a
description: Fixture Seam 3 E1a
integrator: verlet
N: 300
r_max_factor: 15
runs:
  - scenario: sun_earth
    k: [0.7, 1.0, 1.2]
    t_end: {orbits: 1.5}
  - scenario: sun_earth
    k: [sqrt2, 1.6]
    t_end: {ref_periods: 15}
  - scenario: earth_leo
    k: [1.0, 0.95]
    t_end: {orbits: 1.5}
  - scenario: earth_leo
    k: 1.5
    t_end: {ref_periods: 15}
""",
        "e1b.yaml": """\
id: e1b
description: Fixture Seam 3 E1b
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 80
t_end: {orbits: 4}
r_max_factor: 50
""",
        "e2a.yaml": """\
id: e2a
description: Fixture Seam 3 E2a
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 60
t_end: {orbits: 40}
r_max_factor: 50
""",
        "e2b.yaml": """\
id: e2b
description: Fixture Seam 3 E2b
integrator: verlet
N: 300
r_max_factor: 50
runs:
  - scenario: sun_earth
    k: [0.5, 0.7, 1.0, 1.2]
    t_end: {orbits: 1}
  - scenario: earth_leo
    k: 1.0
    t_end: {orbits: 1}
""",
        "e2c.yaml": """\
id: e2c
description: Fixture Seam 3 E2c
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 120
t_end: {orbits: 1}
r_max_factor: 50
output_stride: 1
""",
        "e2d.yaml": """\
id: e2d
description: Fixture Seam 3 E2d
integrator: verlet
N: [40, 80]
t_end: {orbits: 3}
r_max_factor: 50
runs:
  - scenario: sun_earth
    k: [0.8, 1.0, 1.2]
  - scenario: earth_leo
    k: [1.0, 1.1, 1.2]
""",
        "e3a.yaml": """\
id: e3a
description: Fixture Seam 3 E3a
integrator: verlet
N: 120
r_max_factor: 20
runs:
  - scenario: sun_earth
    k: [0.5, 0.7, 0.9, 1.0, 1.1, 1.2, 1.3]
    t_end: {orbits: 2}
  - scenario: sun_earth
    k: [sqrt2, 1.5, 1.8]
    t_end: {ref_periods: 15}
""",
        "e3b.yaml": """\
id: e3b
description: Fixture Seam 3 E3b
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
    r_max_factor: [10, 20, 50]
    k_bracket: [1.2, 1.5]
    tol: 1.0e-4
    t_end_factor: 1.2
""",
        "e3c.yaml": """\
id: e3c
description: Fixture Seam 3 E3c
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 50, 100, 200, 400]
t_end: {orbits: 1}
r_max_factor: 50
""",
        "e3d.yaml": """\
id: e3d
description: Fixture Seam 3 E3d
scenario: sun_earth
k: 1.6
integrators: [euler, euler_cromer, verlet, rk4]
N: [25, 50, 100, 200, 400, 800, 1600, 3200]
t_end: {ref_periods: 2}
r_max_factor: 50
""",
    }

    for filename, text in configs.items():
        cfg_path = cfg_dir / filename
        cfg_path.write_text(text, encoding="utf-8")

    first_group = ("e1a", "e1b", "e2a", "e2b", "e2c")
    second_group = ("e2d", "e3a", "e3b", "e3c", "e3d")
    for exp_id in first_group:
        run_experiment(cfg_dir / f"{exp_id}.yaml", data_dir=staging_data)
    for exp_id in first_group:
        analyze_experiment(exp_id, data_dir=staging_data)

    for exp_id in second_group:
        run_experiment(cfg_dir / f"{exp_id}.yaml", data_dir=staging_data)
    for exp_id in second_group:
        analyze_experiment(exp_id, data_dir=staging_data)

    derived_only = root / "isolated_derived"
    derived_only.mkdir(parents=True, exist_ok=True)
    for fig_id in PLANNED_FIGURES:
        shutil.copy2(staging_data / "derived" / f"{fig_id}.csv", derived_only / f"{fig_id}.csv")

    shutil.rmtree(staging_data)
    assert not (root / "runs").exists()
    assert not staging_data.exists()
    return derived_only


def test_plotting_module_isolates_adr_0003_imports() -> None:
    """Pastikan isolasi ADR 0003: modul plotting tidak menyentuh simulasi, I/O mentah, atau pyplot."""
    source_path = Path(plotting_mod.__file__).resolve()
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)

    forbidden = {
        "orbitsim.simulate",
        "orbitsim.experiment",
        "orbitsim.io",
        "orbitsim.analysis",
        "orbitsim.kepler",
        "orbitsim.physics",
        "simulate",
        "experiment",
        "io",
        "analysis",
        "kepler",
        "physics",
        "matplotlib.pyplot",
        "pyplot",
    }
    assert not any(mod in forbidden for mod in imported)


def test_centralized_visual_style_and_poster_scaling() -> None:
    assert EXPORT_DPI == 300
    assert SUPPORTED_FIGURES == ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10")
    assert PLANNED_FIGURES == ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10")
    assert INTEGRATOR_ORDER == ("euler", "euler_cromer", "verlet", "rk4")

    assert set(INTEGRATOR_COLORS.keys()) == set(INTEGRATOR_ORDER)
    assert set(INTEGRATOR_STYLES.keys()) == set(INTEGRATOR_ORDER)

    hex_colors: list[str] = []
    for name in INTEGRATOR_ORDER:
        color = INTEGRATOR_COLORS[name]
        style = INTEGRATOR_STYLES[name]
        assert color.startswith("#")
        assert mcolors.is_color_like(color)
        assert style.color == color
        assert style.label == INTEGRATORS[name].label
        hex_colors.append(color.upper())
    assert len(set(hex_colors)) == 4

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rc_report = get_matplotlib_rc(poster=False)
        rc_poster = get_matplotlib_rc(poster=True)
    assert not caught

    assert rc_report["savefig.dpi"] == 300
    assert rc_poster["savefig.dpi"] == 300
    assert rc_report["pdf.fonttype"] == 42
    assert rc_poster["pdf.fonttype"] == 42

    for key in (
        "font.size",
        "axes.titlesize",
        "axes.labelsize",
        "xtick.labelsize",
        "ytick.labelsize",
        "legend.fontsize",
        "legend.title_fontsize",
        "figure.titlesize",
        "lines.linewidth",
        "lines.markersize",
    ):
        assert float(rc_poster[key]) > float(rc_report[key])


def test_plot_f1_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f1(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F1", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F1"
    assert res_report.poster is False
    assert res_report.pdf_path == fig_dir / "F1.pdf"
    assert res_report.png_path == fig_dir / "F1.png"
    _assert_valid_outputs(res_report)

    assert res_poster.figure_id == "F1"
    assert res_poster.poster is True
    assert res_poster.pdf_path == fig_dir / "F1_poster.pdf"
    assert res_poster.png_path == fig_dir / "F1_poster.png"
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 2
    ax_se, ax_leo = axes

    assert ax_se.get_aspect() == pytest.approx(1.0)
    assert ax_leo.get_aspect() == pytest.approx(1.0)
    assert "AU" in ax_se.get_xlabel()
    assert "AU" in ax_se.get_ylabel()
    assert "km" in ax_leo.get_xlabel()
    assert "km" in ax_leo.get_ylabel()

    se_legend = ax_se.get_legend()
    assert se_legend is not None
    se_texts = [t.get_text() for t in se_legend.get_texts()]
    assert any("Matahari" in text or "Benda pusat" in text for text in se_texts)
    assert any("r_0" in text for text in se_texts)
    assert any("parabola" in text.lower() for text in se_texts)

    circles = [patch for patch in ax_leo.patches if isinstance(patch, Circle)]
    assert len(circles) >= 1
    assert any(
        circle.get_radius() == pytest.approx(R_EARTH / 1000.0, rel=1e-6)
        for circle in circles
    )

    leo_legend = ax_leo.get_legend()
    assert leo_legend is not None
    leo_texts = [t.get_text() for t in leo_legend.get_texts()]
    assert any("tumbukan" in text.lower() for text in leo_texts)

    ax_se_poster = res_poster.figure.axes[0]
    assert float(ax_se_poster.xaxis.label.get_fontsize()) > float(ax_se.xaxis.label.get_fontsize())
    assert float(ax_se_poster.title.get_fontsize()) > float(ax_se.title.get_fontsize())


def test_plot_f2_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f2(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F2", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F2"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 2
    for ax in axes:
        assert ax.get_aspect() == pytest.approx(1.0)
        assert "AU" in ax.get_xlabel()
        assert "AU" in ax.get_ylabel()

        color_by_label = {
            str(line.get_label()): mcolors.to_hex(line.get_color()).upper()
            for line in ax.lines
            if not str(line.get_label()).startswith("_")
        }
        for name in INTEGRATOR_ORDER:
            label = INTEGRATOR_STYLES[name].label
            assert label in color_by_label
            assert color_by_label[label] == INTEGRATOR_COLORS[name].upper()
        assert any(
            "analitik" in lbl.lower() and col == REFERENCE_COLOR.upper()
            for lbl, col in color_by_label.items()
        )

    assert float(res_poster.figure.axes[0].xaxis.label.get_fontsize()) > float(
        axes[0].xaxis.label.get_fontsize()
    )


def test_plot_f3_report_and_poster_with_euler_escape_annotation(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f3(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F3", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F3"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 2
    ax_eps, ax_h = axes

    assert ax_eps.get_yscale() == "log"
    assert ax_h.get_yscale() == "log"
    assert "T_\\mathrm{orbit}" in ax_h.get_xlabel() or "T_orbit" in ax_h.get_xlabel()
    assert "hari" in ax_h.get_xlabel()
    assert "ε" in ax_eps.get_ylabel() or "varepsilon" in ax_eps.get_ylabel()
    assert "h" in ax_h.get_ylabel()

    for ax in axes:
        color_by_label = {
            str(line.get_label()): mcolors.to_hex(line.get_color()).upper()
            for line in ax.lines
            if not str(line.get_label()).startswith("_")
        }
        for name in INTEGRATOR_ORDER:
            label = INTEGRATOR_STYLES[name].label
            assert label in color_by_label
            assert color_by_label[label] == INTEGRATOR_COLORS[name].upper()

    assert any("10^{-12}" in str(line.get_label()) for line in ax_h.lines)
    assert any("lepas pada t =" in text.get_text() for text in ax_eps.texts)

    assert float(res_poster.figure.axes[1].xaxis.label.get_fontsize()) > float(
        ax_h.xaxis.label.get_fontsize()
    )


def test_plot_f3_without_escape_and_with_zero_errors(tmp_path: Path) -> None:
    derived_dir = tmp_path / "derived_syn"
    derived_dir.mkdir(parents=True, exist_ok=True)
    csv_path = derived_dir / "F3.csv"

    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh)
        writer.writerow(F3_COLUMNS)
        for integ, eps_err, h_err in (
            ("verlet", "1e-6", "0"),
            ("rk4", "1e-9", "1e-10"),
        ):
            for idx, (t_s, t_orb) in enumerate(((0.0, 0.0), (1e7, 0.5), (2e7, 1.0))):
                writer.writerow(
                    [
                        f"e2a__sun_earth__k1.2__{integ}__N200",
                        "sun_earth",
                        "1.2",
                        integ,
                        "200",
                        "t_end",
                        "4e7",
                        "4e7",
                        "",
                        "",
                        "",
                        f"{t_s}",
                        f"{t_orb}",
                        "-100",
                        eps_err if idx > 0 else "0",
                        eps_err if idx > 0 else "0",
                        "1e15",
                        h_err,
                        h_err,
                        eps_err,
                        h_err,
                        eps_err,
                        eps_err,
                        "0",
                        "deadbeef",
                    ]
                )

    fig_dir = tmp_path / "figures"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = plot_f3(derived_dir=derived_dir, figures_dir=fig_dir, poster=False)
    assert not caught

    _assert_valid_outputs(res)
    ax_eps, ax_h = res.figure.axes
    assert ax_eps.get_yscale() == "log"
    assert ax_h.get_yscale() == "log"
    assert not any("lepas pada t =" in text.get_text() for text in ax_eps.texts)


def test_plot_f4_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f4(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F4", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F4"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 2
    ax_res, ax_osc = axes

    assert "derajat" in ax_res.get_xlabel().lower()
    assert "theta" in ax_res.get_xlabel().lower() or "θ" in ax_res.get_xlabel()
    assert "p" in ax_res.get_ylabel()

    # Pastikan tidak ada segmen garis melintang wrap-around > 180 derajat pada residual r(theta)
    run_lines = [
        line
        for line in ax_res.lines
        if not str(line.get_label()).startswith("_")
        and mcolors.to_hex(line.get_color()).upper() != REFERENCE_COLOR.upper()
        and "target" not in str(line.get_label()).lower()
    ]
    assert len(run_lines) >= 5
    for line in run_lines:
        xdata = np.asarray(line.get_xdata(), dtype=np.float64)
        finite_pairs = np.isfinite(xdata[:-1]) & np.isfinite(xdata[1:])
        if np.any(finite_pairs):
            jumps = np.abs(np.diff(xdata)[finite_pairs])
            assert float(np.max(jumps)) <= 180.0

    assert ax_osc.get_yscale() == "log"
    assert len(ax_osc.patches) == 5 * 4
    tick_texts = [lbl.get_text() for lbl in ax_osc.get_xticklabels()]
    assert any("0,5" in txt for txt in tick_texts)
    assert any("LEO" in txt for txt in tick_texts)
    assert any("10^{-3}" in str(line.get_label()) for line in ax_osc.lines)

    assert float(res_poster.figure.axes[0].xaxis.label.get_fontsize()) > float(
        ax_res.xaxis.label.get_fontsize()
    )


def test_plot_f5_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f5(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F5", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F5"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 2
    ax_sectors, ax_rate = axes

    assert ax_sectors.get_aspect() == pytest.approx(1.0)
    assert "AU" in ax_sectors.get_xlabel()
    assert "AU" in ax_sectors.get_ylabel()

    polygons = [patch for patch in ax_sectors.patches if isinstance(patch, Polygon)]
    assert len(polygons) == 12
    face_colors = [mcolors.to_hex(poly.get_facecolor(), keep_alpha=True).upper() for poly in polygons]
    assert len(set(face_colors)) == 2
    assert all(face_colors[i] == face_colors[i % 2] for i in range(12))
    assert len(ax_sectors.texts) >= 12
    assert any("AU²" in txt.get_text() or "AU^2" in txt.get_text() for txt in ax_sectors.texts)

    assert "dA/dt" in ax_rate.get_ylabel()
    assert "AU²/hari" in ax_rate.get_ylabel() or "AU^2" in ax_rate.get_ylabel()
    assert "T_\\mathrm{orbit}" in ax_rate.get_xlabel() or "T_orbit" in ax_rate.get_xlabel()
    assert "hari" in ax_rate.get_xlabel()

    color_by_label = {
        str(line.get_label()): mcolors.to_hex(line.get_color()).upper()
        for line in ax_rate.lines
        if not str(line.get_label()).startswith("_")
    }
    for name in INTEGRATOR_ORDER:
        label = INTEGRATOR_STYLES[name].label
        assert label in color_by_label
        assert color_by_label[label] == INTEGRATOR_COLORS[name].upper()
    assert any(
        "h_0/2" in lbl and col == REFERENCE_COLOR.upper()
        for lbl, col in color_by_label.items()
    )

    assert float(res_poster.figure.axes[0].xaxis.label.get_fontsize()) > float(
        ax_sectors.xaxis.label.get_fontsize()
    )


def test_plot_figures_all_and_error_cases(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report_all = plot_figures("all", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster_all = plot_figures("ALL", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    expected_ids = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"]
    assert [res.figure_id for res in res_report_all] == expected_ids
    assert [res.figure_id for res in res_poster_all] == expected_ids
    for res in (*res_report_all, *res_poster_all):
        _assert_valid_outputs(res)
    for fig_id in SUPPORTED_FIGURES:
        assert (fig_dir / f"{fig_id}.pdf").is_file()
        assert (fig_dir / f"{fig_id}.png").is_file()
        assert (fig_dir / f"{fig_id}_poster.pdf").is_file()
        assert (fig_dir / f"{fig_id}_poster.png").is_file()

    # Case-insensitive & whitespace handling for single figure + determinisme output
    res_single = plot_figure(" f6 ", derived_dir=derived_only_dir, figures_dir=tmp_path / "single")
    assert res_single.figure_id == "F6"
    assert res_single.png_path.read_bytes() == res_report_all[5].png_path.read_bytes()

    # Partial derived_dir: hanya F2.csv ada (+ determinisme output terhadap mode all)
    partial_dir = tmp_path / "partial_derived"
    partial_dir.mkdir()
    shutil.copy2(derived_only_dir / "F2.csv", partial_dir / "F2.csv")
    partial_res = plot_figures("all", derived_dir=partial_dir, figures_dir=tmp_path / "partial_figs")
    assert [res.figure_id for res in partial_res] == ["F2"]
    assert partial_res[0].png_path.read_bytes() == res_report_all[1].png_path.read_bytes()

    # Error handling
    empty_dir = tmp_path / "empty_derived"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        plot_figures("all", derived_dir=empty_dir, figures_dir=fig_dir)
    with pytest.raises(FileNotFoundError):
        plot_figure("F1", derived_dir=empty_dir, figures_dir=fig_dir)
    with pytest.raises(FileNotFoundError):
        plot_figure("F6", derived_dir=empty_dir, figures_dir=fig_dir)
    with pytest.raises(ValueError, match="tidak dikenal"):
        plot_figure("F99", derived_dir=derived_only_dir, figures_dir=fig_dir)

    bad_csv = empty_dir / "F1.csv"
    bad_csv.write_text("run_id,scenario\n", encoding="utf-8")
    with pytest.raises(ValueError):
        plot_figure("F1", derived_dir=empty_dir, figures_dir=fig_dir)
    bad_csv.write_text("run_id,scenario,k,orbit_class_analytic,parabolic_sensitive,termination_reason,r0_m,R_central_m,x_m,y_m\n", encoding="utf-8")
    with pytest.raises(ValueError):
        plot_figure("F1", derived_dir=empty_dir, figures_dir=fig_dir)


def test_f3_low_error_escape_and_f5_symplectic_only_edge_cases(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    # 1. F3: kurva lepas berakhir jauh di bawah nilai puncak panel (anotasi mengarah ke atas)
    syn_dir = tmp_path / "syn_edge"
    syn_dir.mkdir()
    with (syn_dir / "F3.csv").open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh)
        writer.writerow(F3_COLUMNS)
        for t_s, t_orb, eps_e in ((0.0, 0.0, "1e-2"), (1e7, 0.5, "1e-10")):
            writer.writerow(
                [
                    "e2a__sun_earth__k1.2__euler__N60",
                    "sun_earth",
                    "1.2",
                    "euler",
                    "60",
                    "escaped",
                    "4e7",
                    "1e7",
                    "1e7",
                    "0.5",
                    "lepas pada t = 0.50 T_orbit",
                    f"{t_s}",
                    f"{t_orb}",
                    "-100",
                    eps_e,
                    eps_e,
                    "1e15",
                    "1e-4",
                    "1e-4",
                    "1e-2",
                    "1e-4",
                    "1e-2",
                    "1e-2",
                    "0",
                    "deadbeef",
                ]
            )

    fig_dir = tmp_path / "edge_figs"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_f3 = plot_f3(derived_dir=syn_dir, figures_dir=fig_dir, poster=False)
    assert not caught
    _assert_valid_outputs(res_f3)
    ann_texts = [t for t in res_f3.figure.axes[0].texts if "lepas pada t =" in t.get_text()]
    assert len(ann_texts) == 1
    assert ann_texts[0].get_verticalalignment() == "bottom"

    # 2. F5 tanpa Euler (hanya verlet) + ubah skenario ke earth_leo untuk uji format luas besar
    with (derived_only_dir / "F5.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())
    verlet_rows = [r for r in rows if r["integrator"] == "verlet"]
    for r in verlet_rows:
        r["scenario"] = "earth_leo"
    with (syn_dir / "F5.csv").open("w", encoding="utf-8", newline="\n") as fh:
        dict_writer = csv.DictWriter(fh, fieldnames=fieldnames)
        dict_writer.writeheader()
        dict_writer.writerows(verlet_rows)

    with warnings.catch_warnings(record=True) as caught_f5:
        warnings.simplefilter("always")
        res_f5 = plot_f5(derived_dir=syn_dir, figures_dir=fig_dir, poster=False)
    assert not caught_f5
    _assert_valid_outputs(res_f5)
    ax_sectors, ax_rate = res_f5.figure.axes
    assert "selang" in ax_sectors.get_title()
    assert "km²" in " ".join(t.get_text() for t in ax_sectors.texts)
    assert "km²/menit" in ax_rate.get_ylabel()
    summary_box = [t for t in ax_rate.texts if "Maks |δ(dA/dt)|:" in t.get_text()]
    assert len(summary_box) == 1
    assert summary_box[0].get_position()[1] == pytest.approx(0.04)


def test_plot_f6_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f6(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F6", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F6"
    assert res_report.pdf_path == fig_dir / "F6.pdf"
    assert res_report.png_path == fig_dir / "F6.png"
    _assert_valid_outputs(res_report)
    assert res_poster.pdf_path == fig_dir / "F6_poster.pdf"
    assert res_poster.png_path == fig_dir / "F6_poster.png"
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 1
    ax = axes[0]
    assert "log_{10}" in ax.get_xlabel()
    assert "m" in ax.get_xlabel()
    assert "log_{10}" in ax.get_ylabel()
    assert "s" in ax.get_ylabel()

    reg_lines = [
        line
        for line in ax.lines
        if "regresi" in str(line.get_label()).lower()
    ]
    assert len(reg_lines) == 2
    for line in reg_lines:
        xs = np.asarray(line.get_xdata(), dtype=np.float64)
        ys = np.asarray(line.get_ydata(), dtype=np.float64)
        slope = float((ys[-1] - ys[0]) / (xs[-1] - xs[0]))
        assert slope == pytest.approx(1.5, abs=0.05)

    point_lines = [
        line
        for line in ax.lines
        if str(line.get_label()) in {"Matahari–Bumi", "Bumi–Satelit LEO"}
    ]
    assert len(point_lines) == 2
    for line, scen in zip(point_lines, ("sun_earth", "earth_leo"), strict=True):
        assert mcolors.to_hex(line.get_color()).upper() == SCENARIO_COLORS[scen].upper()
        assert line.get_marker() == SCENARIO_MARKERS[scen]

    all_text = "\n".join(t.get_text() for t in ax.texts)
    assert "Matahari–Bumi" in all_text
    assert "LEO" in all_text
    assert "s =" in all_text
    assert "±" in all_text
    assert "GM" in all_text
    assert "m³ s⁻²" in all_text

    assert float(res_poster.figure.axes[0].xaxis.label.get_fontsize()) > float(
        ax.xaxis.label.get_fontsize()
    )


def test_plot_f6_single_scenario_zero_sigma_edge_case(tmp_path: Path) -> None:
    derived_dir = tmp_path / "derived_f6_single"
    derived_dir.mkdir(parents=True, exist_ok=True)
    with (derived_dir / "F6.csv").open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh)
        writer.writerow(F6_COLUMNS)
        for k_val, log_a in ((0.8, 10.8), (1.0, 11.1), (1.2, 11.4)):
            log_t = 1.5 * log_a - 9.0
            writer.writerow(
                [
                    "sun_earth",
                    str(k_val),
                    "verlet",
                    "40",
                    "80",
                    f"e2d__sun_earth__k{k_val}__verlet__N40",
                    f"e2d__sun_earth__k{k_val}__verlet__N80",
                    str(10.0**log_a),
                    str(10.0**log_a),
                    str(10.0**log_a),
                    "0",
                    str(10.0**log_t),
                    str(10.0**log_t),
                    str(10.0**log_t),
                    "0",
                    str(log_a),
                    str(log_t),
                    "4",
                    "1.5",
                    "0",
                    "-9.0",
                    "0",
                    "-9.0",
                    "0",
                    "1.32712440018e20",
                    "1.32712440018e20",
                    "0",
                    "0",
                    "deadbeef",
                ]
            )

    fig_dir = tmp_path / "figs"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = plot_f6(derived_dir=derived_dir, figures_dir=fig_dir, poster=False)
    assert not caught
    _assert_valid_outputs(res)
    all_text = "\n".join(t.get_text() for t in res.figure.axes[0].texts)
    assert "Matahari–Bumi" in all_text
    assert "±" in all_text


def test_plot_f7_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f7(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F7", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F7"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 12

    main_axes = axes[0::2]
    res_axes = axes[1::2]
    main_ylabels = " | ".join(ax.get_ylabel() for ax in main_axes)
    assert "AU" in main_ylabels
    assert "hari" in main_ylabels
    assert "MJ/kg" in main_ylabels
    assert "tanpa dimensi" in main_ylabels
    assert "e" in main_ylabels
    assert "1/a" in main_ylabels
    assert "r_p" in main_ylabels
    assert "r_a" in main_ylabels
    assert "T_" in main_ylabels
    assert "varepsilon" in main_ylabels or "ε" in main_ylabels

    for ax_main, ax_res in zip(main_axes, res_axes, strict=True):
        assert "Res." in ax_res.get_ylabel()
        assert "k" in ax_res.get_xlabel().lower()

        v_positions: list[float] = []
        for line in ax_main.lines:
            xs = np.asarray(line.get_xdata(), dtype=np.float64)
            if xs.size == 2 and float(xs[0]) == float(xs[1]):
                v_positions.append(float(xs[0]))
        assert any(abs(v - 1.0) < 1e-9 for v in v_positions)
        assert any(abs(v - float(np.sqrt(2.0))) < 1e-9 for v in v_positions)

        colors = {
            mcolors.to_hex(line.get_color()).upper()
            for line in ax_main.lines
            if not str(line.get_label()).startswith("_")
        }
        assert REFERENCE_COLOR.upper() in colors
        assert INTEGRATOR_COLORS["verlet"].upper() in colors

    assert float(res_poster.figure.axes[1].xaxis.label.get_fontsize()) > float(
        res_axes[0].xaxis.label.get_fontsize()
    )


def test_plot_f7_simulation_only_fallback_and_leo_units(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    syn_dir = tmp_path / "syn_f7"
    syn_dir.mkdir(parents=True, exist_ok=True)
    with (derived_only_dir / "F7.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sim_only = [r for r in rows if r["row_type"] == "simulation"]
    for r in sim_only:
        r["scenario"] = "earth_leo"
    with (syn_dir / "F7.csv").open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=F7_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sim_only)

    fig_dir = tmp_path / "figs_f7"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = plot_f7(derived_dir=syn_dir, figures_dir=fig_dir, poster=False)
    assert not caught
    _assert_valid_outputs(res)
    main_ylabels = " | ".join(ax.get_ylabel() for ax in res.figure.axes[0::2])
    assert "km" in main_ylabels
    assert "menit" in main_ylabels


def test_plot_f8_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f8(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F8", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F8"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 3
    ax1, ax2, ax3 = axes

    assert ax1.get_xscale() == "log"
    assert ax1.get_yscale() == "log"
    assert ax2.get_xscale() == "log"
    assert ax2.get_yscale() == "log"
    assert ax3.get_xscale() == "log"
    assert ax3.get_yscale() == "linear"

    assert any("10^{-4}" in str(line.get_label()) for line in ax1.lines)
    assert any("10^{-4}" in str(line.get_label()) for line in ax2.lines)
    assert any("bias kriteria" in str(line.get_label()).lower() for line in ax2.lines)

    for ax in axes:
        colors = {
            mcolors.to_hex(line.get_color()).upper()
            for line in ax.lines
            if not str(line.get_label()).startswith("_")
        }
        assert INTEGRATOR_COLORS["verlet"].upper() in colors

    # Panel 3 harus memuat asimtot sqrt(2), kurva analitik, area arsir bias kriteria, serta label pemisahan
    assert any(
        "sqrt{2}" in str(line.get_label()) or "ambang lepas" in str(line.get_label()).lower()
        for line in ax3.lines
    )
    assert len(ax3.collections) >= 1
    p3_texts = "\n".join(t.get_text().lower() for t in ax3.texts)
    assert "bias kriteria" in p3_texts
    assert "galat numerik" in p3_texts

    assert float(res_poster.figure.axes[0].xaxis.label.get_fontsize()) > float(
        ax1.xaxis.label.get_fontsize()
    )


def test_plot_f8_partial_subexperiments_edge_case(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    syn_dir = tmp_path / "syn_f8"
    syn_dir.mkdir(parents=True, exist_ok=True)
    with (derived_only_dir / "F8.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    partial = [r for r in rows if r["sub_experiment"] in {"e3b_1", "e3b_2"}]
    with (syn_dir / "F8.csv").open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=F8_COLUMNS)
        writer.writeheader()
        writer.writerows(partial)

    fig_dir = tmp_path / "figs_f8"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = plot_f8(derived_dir=syn_dir, figures_dir=fig_dir, poster=False)
    assert not caught
    _assert_valid_outputs(res)
    assert len(res.figure.axes) == 2


def test_plot_f9_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f9(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F9", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F9"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 2
    ax_e3c, ax_e3d = axes

    for ax in axes:
        assert ax.get_xscale() == "log"
        assert ax.get_yscale() == "log"
        assert "hari" in ax.get_xlabel()
        assert "galat global" in ax.get_ylabel().lower()

        legend = ax.get_legend()
        assert legend is not None
        leg_texts = [t.get_text() for t in legend.get_texts()]
        for name in INTEGRATOR_ORDER:
            label = INTEGRATOR_STYLES[name].label
            assert any(label in txt for txt in leg_texts)

        # Garis acuan batas 1e-1 dan 1e-11 serta tiga segmen acuan kemiringan 1, 2, 4
        h_ys: list[float] = []
        measured_slopes: list[float] = []
        for line in ax.lines:
            xs = np.asarray(line.get_xdata(), dtype=np.float64)
            ys = np.asarray(line.get_ydata(), dtype=np.float64)
            if ys.size == 2 and float(ys[0]) == float(ys[1]):
                h_ys.append(float(ys[0]))
            if (
                line.get_linestyle() == "--"
                and mcolors.to_hex(line.get_color()).upper() == "#555555"
                and xs.size == 2
            ):
                measured_slopes.append(
                    math.log10(float(ys[1]) / float(ys[0]))
                    / math.log10(float(xs[1]) / float(xs[0]))
                )
        assert any(abs(y - 1e-1) < 1e-12 for y in h_ys)
        assert any(abs(y - 1e-11) < 1e-20 for y in h_ys)

        assert len(measured_slopes) == 3
        assert sorted(measured_slopes) == pytest.approx([1.0, 2.0, 4.0], abs=1e-6)

    c_legend = [t.get_text() for t in ax_e3c.get_legend().get_texts()]  # type: ignore[union-attr]
    assert any("Euler eksplisit" in t and "tidak cukup" in t for t in c_legend)
    assert any("Velocity Verlet" in t and "p =" in t for t in c_legend)

    # E3d menyertakan titik lantai round-off (RK4 N=3200 -> marker 'x') dan non-asimtotik (marker berongga)
    assert any(line.get_marker() == "x" for line in ax_e3d.lines)
    assert any(
        str(line.get_markerfacecolor()).lower() in {"white", "#ffffff"}
        for line in ax_e3d.lines
    )

    assert float(res_poster.figure.axes[0].xaxis.label.get_fontsize()) > float(
        ax_e3c.xaxis.label.get_fontsize()
    )


def test_plot_f9_edge_cases_roundoff_early_termination_and_tidak_cukup(tmp_path: Path) -> None:
    syn_dir = tmp_path / "syn_f9"
    syn_dir.mkdir(parents=True, exist_ok=True)
    with (syn_dir / "F9.csv").open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh)
        writer.writerow(F9_COLUMNS)
        # Euler: 1 early_termination, 1 non_asymptotic, 1 valid -> tidak cukup
        euler_rows = [
            ("100", "2e5", "escaped", "5e-2", "false", "early_termination"),
            ("50", "4e5", "t_end", "0.35", "false", "non_asymptotic"),
            ("200", "1e5", "t_end", "2e-2", "true", ""),
        ]
        for n_s, dt_s, term, e_g, inc, reason in euler_rows:
            writer.writerow(
                [
                    "e3c",
                    "elliptic",
                    f"e3c__sun_earth__k1.2__euler__N{n_s}",
                    "sun_earth",
                    "1.2",
                    "euler",
                    "1",
                    n_s,
                    dt_s,
                    "0.01",
                    "1e7",
                    "1e7",
                    term,
                    "1e11",
                    e_g,
                    str(math.log10(float(dt_s))),
                    str(math.log10(float(e_g))),
                    e_g,
                    "1e-2",
                    inc,
                    reason,
                    "tidak cukup",
                    "3",
                    "1",
                    "2",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "titik regresi < 3",
                    "deadbeef",
                ]
            )
        # RK4: fit ok + 1 round_off_floor with e_glob = 0
        rk4_rows = [
            ("25", "8e5", "t_end", "1e-3", "true", ""),
            ("50", "4e5", "t_end", "6.25e-5", "true", ""),
            ("100", "2e5", "t_end", "3.90625e-6", "true", ""),
            ("200", "1e5", "t_end", "0.0", "false", "round_off_floor"),
        ]
        intercept = math.log10(1e-3) - 4.0 * math.log10(8e5)
        for n_s, dt_s, term, e_g, inc, reason in rk4_rows:
            log_e = "" if float(e_g) <= 0.0 else str(math.log10(float(e_g)))
            writer.writerow(
                [
                    "e3c",
                    "elliptic",
                    f"e3c__sun_earth__k1.2__rk4__N{n_s}",
                    "sun_earth",
                    "1.2",
                    "rk4",
                    "4",
                    n_s,
                    dt_s,
                    "0.01",
                    "1e7",
                    "1e7",
                    term,
                    "1e11",
                    e_g,
                    str(math.log10(float(dt_s))),
                    log_e,
                    e_g,
                    "1e-9",
                    inc,
                    reason,
                    "ok",
                    "4",
                    "3",
                    "1",
                    "4.0",
                    "0.01",
                    str(intercept),
                    "0.01",
                    "true",
                    "4.0",
                    "0.01",
                    "",
                    "deadbeef",
                ]
            )

    fig_dir = tmp_path / "figs_f9"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = plot_f9(derived_dir=syn_dir, figures_dir=fig_dir, poster=False)
    assert not caught
    _assert_valid_outputs(res)
    assert len(res.figure.axes) == 1
    ax = res.figure.axes[0]
    assert any(line.get_marker() == "x" for line in ax.lines)
    assert any(str(line.get_markerfacecolor()).lower() in {"white", "#ffffff"} for line in ax.lines)
    leg_texts = [t.get_text() for t in ax.get_legend().get_texts()]  # type: ignore[union-attr]
    assert any("Euler eksplisit" in t and "tidak cukup" in t for t in leg_texts)
    assert any("RK4" in t and "4,00" in t for t in leg_texts)


def test_plot_f10_report_and_poster_from_derived_only(
    derived_only_dir: Path,
    tmp_path: Path,
) -> None:
    fig_dir = tmp_path / "figures"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_report = plot_f10(derived_dir=derived_only_dir, figures_dir=fig_dir, poster=False)
        res_poster = plot_figure("F10", derived_dir=derived_only_dir, figures_dir=fig_dir, poster=True)
    assert not caught

    assert res_report.figure_id == "F10"
    _assert_valid_outputs(res_report)
    _assert_valid_outputs(res_poster)

    axes = res_report.figure.axes
    assert len(axes) == 1
    ax = axes[0]

    assert ax.get_yscale() == "log"
    assert "T_\\mathrm{orbit}" in ax.get_xlabel() or "T_orbit" in ax.get_xlabel()
    assert "hari" in ax.get_xlabel()
    assert "galat posisi" in ax.get_ylabel().lower()

    color_by_label = {
        str(line.get_label()): mcolors.to_hex(line.get_color()).upper()
        for line in ax.lines
        if not str(line.get_label()).startswith("_")
    }
    for name in INTEGRATOR_ORDER:
        label = INTEGRATOR_STYLES[name].label
        assert label in color_by_label
        assert color_by_label[label] == INTEGRATOR_COLORS[name].upper()

    assert any("lepas pada t =" in text.get_text() for text in ax.texts)

    assert float(res_poster.figure.axes[0].xaxis.label.get_fontsize()) > float(
        ax.xaxis.label.get_fontsize()
    )


def test_plot_f10_without_escape_and_zero_errors_edge_case(tmp_path: Path) -> None:
    syn_dir = tmp_path / "syn_f10"
    syn_dir.mkdir(parents=True, exist_ok=True)
    with (syn_dir / "F10.csv").open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh)
        writer.writerow(F10_COLUMNS)
        # Verlet punya t=0 dengan pos_err_over_a=0 lalu positif; RK4 semuanya nol (uji batas log)
        for integ, errs in (
            ("verlet", ("0", "1e-6", "5e-6")),
            ("rk4", ("0", "0", "0")),
        ):
            for t_s, t_orb, err in zip(("0", "1e7", "2e7"), ("0", "0.5", "1.0"), errs, strict=True):
                writer.writerow(
                    [
                        f"e2a__sun_earth__k1.2__{integ}__N200",
                        "sun_earth",
                        "1.2",
                        integ,
                        "200",
                        "t_end",
                        "2.6e11",
                        "4e7",
                        "4e7",
                        "",
                        "",
                        "",
                        t_s,
                        t_orb,
                        "1.5e11",
                        "0",
                        "1.5e11",
                        "0",
                        err,
                        errs[-1],
                        errs[-1],
                        "deadbeef",
                    ]
                )

    fig_dir = tmp_path / "figs_f10"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = plot_f10(derived_dir=syn_dir, figures_dir=fig_dir, poster=False)
    assert not caught
    _assert_valid_outputs(res)
    ax = res.figure.axes[0]
    assert ax.get_yscale() == "log"
    assert not any("lepas pada t =" in text.get_text() for text in ax.texts)



