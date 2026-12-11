"""Pengujian Seam 3 untuk gaya visual terpusat, isolasi ADR 0003, dan grafik F1–F5."""

from __future__ import annotations

import ast
import csv
import shutil
import warnings
from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np
import pytest
from matplotlib.patches import Circle, Polygon
from PIL import Image

import orbitsim.plotting as plotting_mod
from orbitsim.analysis import F3_COLUMNS, analyze_experiment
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
    SUPPORTED_FIGURES,
    PlotResult,
    get_matplotlib_rc,
    plot_f1,
    plot_f2,
    plot_f3,
    plot_f4,
    plot_f5,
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
    """Bangun data turunan F1–F5 mini lalu hapus seluruh data/runs/ demi uji isolasi ADR 0003."""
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
    }

    for filename, text in configs.items():
        cfg_path = cfg_dir / filename
        cfg_path.write_text(text, encoding="utf-8")
        run_experiment(cfg_path, data_dir=staging_data)

    for exp_id in ("e1a", "e1b", "e2a", "e2b", "e2c"):
        analyze_experiment(exp_id, data_dir=staging_data)

    derived_only = root / "isolated_derived"
    derived_only.mkdir(parents=True, exist_ok=True)
    for fig_id in SUPPORTED_FIGURES:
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
    assert SUPPORTED_FIGURES == ("F1", "F2", "F3", "F4", "F5")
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

    assert [res.figure_id for res in res_report_all] == ["F1", "F2", "F3", "F4", "F5"]
    assert [res.figure_id for res in res_poster_all] == ["F1", "F2", "F3", "F4", "F5"]
    for res in (*res_report_all, *res_poster_all):
        _assert_valid_outputs(res)
    for fig_id in SUPPORTED_FIGURES:
        assert (fig_dir / f"{fig_id}.pdf").is_file()
        assert (fig_dir / f"{fig_id}.png").is_file()
        assert (fig_dir / f"{fig_id}_poster.pdf").is_file()
        assert (fig_dir / f"{fig_id}_poster.png").is_file()

    # Case-insensitive & whitespace handling for single figure
    res_single = plot_figure(" f1 ", derived_dir=derived_only_dir, figures_dir=tmp_path / "single")
    assert res_single.figure_id == "F1"

    # Partial derived_dir: hanya F2.csv ada
    partial_dir = tmp_path / "partial_derived"
    partial_dir.mkdir()
    shutil.copy2(derived_only_dir / "F2.csv", partial_dir / "F2.csv")
    partial_res = plot_figures("all", derived_dir=partial_dir, figures_dir=tmp_path / "partial_figs")
    assert [res.figure_id for res in partial_res] == ["F2"]

    # Error handling
    empty_dir = tmp_path / "empty_derived"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        plot_figures("all", derived_dir=empty_dir, figures_dir=fig_dir)
    with pytest.raises(FileNotFoundError):
        plot_figure("F1", derived_dir=empty_dir, figures_dir=fig_dir)
    with pytest.raises(ValueError, match="belum diimplementasikan"):
        plot_figure("F6", derived_dir=derived_only_dir, figures_dir=fig_dir)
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



