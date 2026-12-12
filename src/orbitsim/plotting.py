"""Sistem gaya visual Matplotlib terpusat dan generator grafik publikasi (ADR 0003)."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

import matplotlib as mpl
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator

from orbitsim.constants import AU
from orbitsim.integrators import INTEGRATORS, IntegratorName

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

DEFAULT_DERIVED_DIR: Path = Path("data") / "derived"
DEFAULT_FIGURES_DIR: Path = Path("figures")
EXPORT_DPI: int = 300
LOG_DISPLAY_FLOOR: float = 1e-16

DAY_S: float = 86_400.0
MINUTE_S: float = 60.0
KM_M: float = 1_000.0

SUPPORTED_FIGURES: tuple[str, ...] = (
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
    "F9",
    "F10",
)
PLANNED_FIGURES: tuple[str, ...] = SUPPORTED_FIGURES

INTEGRATOR_ORDER: tuple[IntegratorName, ...] = ("euler", "euler_cromer", "verlet", "rk4")

# Palet Okabe–Ito ramah buta warna, konsisten di seluruh grafik validasi
INTEGRATOR_COLORS: Mapping[IntegratorName, str] = MappingProxyType(
    {
        "euler": "#D55E00",
        "euler_cromer": "#0072B2",
        "verlet": "#009E73",
        "rk4": "#CC79A7",
    }
)

REFERENCE_COLOR: str = "#222222"
COLLISION_MARKER_COLOR: str = "#C00000"

GALLERY_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#009E73",
    "#E69F00",
    "#CC79A7",
    "#D55E00",
    "#56B4E9",
    "#332288",
    "#882255",
)

SCENARIO_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "sun_earth": "#0072B2",
        "earth_leo": "#D55E00",
    }
)

SCENARIO_MARKERS: Mapping[str, str] = MappingProxyType(
    {
        "sun_earth": "o",
        "earth_leo": "s",
    }
)


@dataclass(frozen=True, slots=True)
class IntegratorVisualStyle:
    """Gaya visual baku untuk satu integrator di seluruh grafik."""

    color: str
    linestyle: str
    marker: str
    label: str
    zorder: int


INTEGRATOR_STYLES: Mapping[IntegratorName, IntegratorVisualStyle] = MappingProxyType(
    {
        "euler": IntegratorVisualStyle(
            color=INTEGRATOR_COLORS["euler"],
            linestyle="-",
            marker="^",
            label=INTEGRATORS["euler"].label,
            zorder=3,
        ),
        "euler_cromer": IntegratorVisualStyle(
            color=INTEGRATOR_COLORS["euler_cromer"],
            linestyle="--",
            marker="s",
            label=INTEGRATORS["euler_cromer"].label,
            zorder=4,
        ),
        "verlet": IntegratorVisualStyle(
            color=INTEGRATOR_COLORS["verlet"],
            linestyle="-",
            marker="o",
            label=INTEGRATORS["verlet"].label,
            zorder=5,
        ),
        "rk4": IntegratorVisualStyle(
            color=INTEGRATOR_COLORS["rk4"],
            linestyle="-.",
            marker="D",
            label=INTEGRATORS["rk4"].label,
            zorder=6,
        ),
    }
)


@dataclass(frozen=True, slots=True)
class PlotResult:
    """Keluaran satu ekspor grafik validasi (PDF vektor dan PNG 300 dpi)."""

    figure_id: str
    source_csv: Path
    pdf_path: Path
    png_path: Path
    poster: bool
    dpi: int
    figure: Figure


def get_matplotlib_rc(*, poster: bool = False) -> dict[RcKeyType, Any]:
    """Kembalikan konfigurasi rcParams Matplotlib terpusat untuk mode laporan atau --poster."""
    if poster:
        sizes: dict[RcKeyType, Any] = {
            "font.size": 15.0,
            "axes.titlesize": 17.5,
            "axes.labelsize": 16.0,
            "xtick.labelsize": 14.0,
            "ytick.labelsize": 14.0,
            "legend.fontsize": 13.0,
            "legend.title_fontsize": 14.0,
            "figure.titlesize": 20.0,
            "lines.linewidth": 2.6,
            "lines.markersize": 7.5,
            "axes.linewidth": 1.4,
            "grid.linewidth": 0.9,
        }
    else:
        sizes = {
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "legend.title_fontsize": 9.5,
            "figure.titlesize": 13.0,
            "lines.linewidth": 1.6,
            "lines.markersize": 5.0,
            "axes.linewidth": 0.9,
            "grid.linewidth": 0.6,
        }

    return {
        **sizes,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "grid.alpha": 0.35,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": EXPORT_DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


@contextmanager
def _figure_context(
    figsize: tuple[float, float],
    *,
    poster: bool,
) -> Iterator[Figure]:
    rc = get_matplotlib_rc(poster=poster)
    with mpl.rc_context(rc):
        fig = Figure(figsize=figsize, layout="constrained")
        FigureCanvasAgg(fig)
        yield fig


def _finalize_figure(
    fig: Figure,
    *,
    figure_id: str,
    source_csv: Path,
    figures_dir: Path | str,
    poster: bool,
) -> PlotResult:
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{figure_id}_poster" if poster else figure_id
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=EXPORT_DPI, bbox_inches="tight")
    return PlotResult(
        figure_id=figure_id,
        source_csv=source_csv,
        pdf_path=pdf_path,
        png_path=png_path,
        poster=poster,
        dpi=EXPORT_DPI,
        figure=fig,
    )


def _read_derived_rows(
    csv_path: Path,
    *,
    required_columns: Sequence[str],
) -> list[dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Berkas data turunan tidak ditemukan: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Berkas data turunan {csv_path} tidak memiliki header kolom.")
        missing = [col for col in required_columns if col not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"Berkas data turunan {csv_path} kehilangan kolom wajib: {', '.join(missing)}."
            )
        rows = list(reader)

    if not rows:
        raise ValueError(f"Berkas data turunan {csv_path} tidak memiliki baris data.")
    return rows


def _group_rows_by_run_id(
    rows: Sequence[dict[str, str]],
    csv_path: Path,
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        rid = row["run_id"].strip()
        if not rid:
            raise ValueError(f"Baris pada {csv_path} kehilangan 'run_id'.")
        grouped.setdefault(rid, []).append(row)
    return grouped


def _opt_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    val = float(text)
    if not math.isfinite(val):
        raise ValueError(f"Nilai angka non-berhingga pada data turunan: {raw!r}.")
    return val


def _req_float(raw: str | None, field: str, source: Path) -> float:
    val = _opt_float(raw)
    if val is None:
        raise ValueError(f"Field wajib {field!r} kosong pada {source}.")
    return val


def _opt_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    return int(text)


def _req_int(raw: str | None, field: str, source: Path) -> int:
    val = _opt_int(raw)
    if val is None:
        raise ValueError(f"Field wajib {field!r} kosong pada {source}.")
    return val


def _opt_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    text = raw.strip().lower()
    if not text:
        return None
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(f"Nilai boolean tidak sah pada data turunan: {raw!r}.")


def _parse_optional_series(
    grp: Sequence[dict[str, str]],
    column: str,
) -> npt.NDArray[np.float64] | None:
    vals = [_opt_float(r.get(column)) for r in grp]
    if all(val is not None for val in vals):
        return np.array([val for val in vals if val is not None], dtype=np.float64)
    return None


def _integrator_sort_key(name: str) -> int:
    if name in INTEGRATOR_ORDER:
        return INTEGRATOR_ORDER.index(name)
    return 99


def _integrator_style(name: str, index: int = 0) -> IntegratorVisualStyle:
    if name in INTEGRATOR_ORDER:
        return INTEGRATOR_STYLES[name]
    return IntegratorVisualStyle(
        color=GALLERY_PALETTE[index % len(GALLERY_PALETTE)],
        linestyle="-",
        marker="o",
        label=name,
        zorder=3,
    )


@dataclass(frozen=True, slots=True)
class _ScenarioDisplaySpec:
    order: int
    title: str
    short_label: str
    tick_label: str
    length_scale: float
    length_unit: str
    time_scale: float
    time_unit: str


_SCENARIO_SPECS: Mapping[str, _ScenarioDisplaySpec] = MappingProxyType(
    {
        "sun_earth": _ScenarioDisplaySpec(
            order=0,
            title="Matahari–Bumi",
            short_label="Matahari–Bumi",
            tick_label="SE",
            length_scale=AU,
            length_unit="AU",
            time_scale=DAY_S,
            time_unit="hari",
        ),
        "earth_leo": _ScenarioDisplaySpec(
            order=1,
            title="Bumi–Satelit LEO",
            short_label="LEO",
            tick_label="LEO",
            length_scale=KM_M,
            length_unit="km",
            time_scale=MINUTE_S,
            time_unit="menit",
        ),
    }
)


def _scenario_spec(scenario: str) -> _ScenarioDisplaySpec:
    if scenario in _SCENARIO_SPECS:
        return _SCENARIO_SPECS[scenario]
    return _ScenarioDisplaySpec(
        order=99,
        title=scenario,
        short_label=scenario,
        tick_label=scenario,
        length_scale=1.0,
        length_unit="m",
        time_scale=1.0,
        time_unit="s",
    )


def _area_unit(scenario: str) -> tuple[float, str]:
    spec = _scenario_spec(scenario)
    return (spec.length_scale * spec.length_scale, f"{spec.length_unit}²")


def _sector_velocity_unit(scenario: str) -> tuple[float, str]:
    spec = _scenario_spec(scenario)
    return (
        (spec.length_scale * spec.length_scale) / spec.time_scale,
        f"{spec.length_unit}²/{spec.time_unit}",
    )


def _fmt_comma(value: float, fmt: str = ".4g") -> str:
    return format(value, fmt).replace(".", ",")


_SUPERSCRIPTS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _to_superscript(exp: int) -> str:
    return str(exp).translate(_SUPERSCRIPTS)


def _fmt_sci_comma(value: float, digits: int = 2) -> str:
    if value == 0.0:
        return "0"
    mant_str, exp_str = f"{value:.{digits}e}".split("e")
    exp = int(exp_str)
    mant_comma = mant_str.replace(".", ",")
    if exp == 0:
        return mant_comma
    return f"{mant_comma} × 10{_to_superscript(exp)}"


def _fmt_pm_adaptive(
    value: float,
    err: float,
    *,
    min_decimals: int = 2,
    max_decimals: int = 6,
) -> str:
    if err <= 0.0:
        fmt = f".{min_decimals}f"
        return f"{_fmt_comma(value, fmt)} ± {_fmt_comma(0.0, fmt)}"
    if err < 10.0 ** (-max_decimals):
        return f"{_fmt_comma(value, f'.{max_decimals}f')} ± {_fmt_sci_comma(err, 1)}"
    decimals = (
        min_decimals
        if err >= 1.0
        else max(min_decimals, min(max_decimals, -math.floor(math.log10(err)) + 1))
    )
    fmt = f".{decimals}f"
    return f"{_fmt_comma(value, fmt)} ± {_fmt_comma(err, fmt)}"


def _fmt_gm_pm(gm: float, sigma_gm: float) -> str:
    exp_gm = math.floor(math.log10(abs(gm)))
    scale = 10.0**exp_gm
    if sigma_gm <= 0.0:
        return (
            f"({_fmt_comma(gm / scale, '.4f')} ± 0,0000) "
            f"× 10{_to_superscript(exp_gm)} m³ s⁻²"
        )
    exp_sig = math.floor(math.log10(abs(sigma_gm)))
    diff_exp = exp_gm - exp_sig
    if 0 <= diff_exp <= 5:
        decimals = max(2, min(6, diff_exp + 1))
        fmt = f".{decimals}f"
        return (
            f"({_fmt_comma(gm / scale, fmt)} ± {_fmt_comma(sigma_gm / scale, fmt)}) "
            f"× 10{_to_superscript(exp_gm)} m³ s⁻²"
        )
    return f"({_fmt_sci_comma(gm, 5)} ± {_fmt_sci_comma(sigma_gm, 1)}) m³ s⁻²"


def _fmt_sector_area(value: float, *, precision: int = 3) -> str:
    if value == 0.0:
        return "0"
    abs_v = abs(value)
    if abs_v >= 1000.0 or abs_v < 0.01:
        return _fmt_comma(value, f".{precision}g")
    return _fmt_comma(value, f".{precision}f")


def _format_k_label(k: float) -> str:
    if abs(k - math.sqrt(2.0)) < 1e-6:
        return r"$k = \sqrt{2}$"
    return f"k = {_fmt_comma(k, '.4g')}"


def _orbit_time_x_label(t_orbit_s: float | None, scenario: str) -> str:
    spec = _scenario_spec(scenario)
    if t_orbit_s is not None and t_orbit_s > 0.0:
        t_orb_u = t_orbit_s / spec.time_scale
        return (
            rf"Waktu ($t / T_\mathrm{{orbit}}$; "
            rf"$1\,T_\mathrm{{orbit}}$ = {_fmt_comma(t_orb_u, '.4g')} {spec.time_unit})"
        )
    return f"Waktu ({spec.time_unit})"


def _escape_callout_text(
    annotation: str,
    x_last: float,
    *,
    use_orbits: bool,
    time_unit: str,
) -> str:
    if annotation:
        return annotation
    unit_suffix = r" $T_\mathrm{orbit}$" if use_orbits else f" {time_unit}"
    return f"lepas pada t = {_fmt_comma(x_last, '.3g')}{unit_suffix}"


def _annotate_early_escape(
    ax_primary: Axes,
    *,
    x_last: float,
    y_primary_last: float,
    x_max: float,
    log_y_mid: float,
    style: IntegratorVisualStyle,
    ann_text: str,
    poster: bool,
    secondary_axes: Sequence[Axes] = (),
    y_secondary_lasts: Sequence[float] = (),
) -> None:
    for ax in (ax_primary, *secondary_axes):
        ax.axvline(
            x_last,
            color=style.color,
            linestyle=":",
            linewidth=1.3 if poster else 1.0,
            alpha=0.7,
            zorder=style.zorder,
        )
    for ax, y_last in (
        (ax_primary, y_primary_last),
        *zip(secondary_axes, y_secondary_lasts, strict=True),
    ):
        ax.plot(
            x_last,
            y_last,
            marker="X",
            markersize=9.5 if poster else 7.0,
            color=style.color,
            markeredgecolor="#222222",
            markeredgewidth=0.7,
            linestyle="None",
            zorder=style.zorder + 3,
        )

    place_right = x_last <= 0.65 * x_max
    place_below = math.log10(y_primary_last) >= log_y_mid
    dx = 16 if place_right else -16
    dy = -24 if place_below else 24
    ax_primary.annotate(
        f"{style.label}: {ann_text}",
        xy=(x_last, y_primary_last),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="left" if place_right else "right",
        va="top" if place_below else "bottom",
        fontsize=12.0 if poster else 8.8,
        color=style.color,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": style.color,
            "alpha": 0.92,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": style.color,
            "lw": 1.6 if poster else 1.1,
        },
        zorder=10,
    )


def _draw_central_and_r0_markers(
    ax: Axes,
    *,
    r0_u: float,
    poster: bool,
    central_label: str = "Benda pusat",
    show_in_legend: bool = True,
    draw_spoke: bool = False,
) -> None:
    ax.plot(
        0.0,
        0.0,
        marker="*",
        markersize=13.5 if poster else 9.5,
        color="#E69F00",
        markeredgecolor="#222222",
        markeredgewidth=0.75,
        linestyle="None",
        zorder=8,
        label=central_label if show_in_legend else "_nolegend_",
    )
    if draw_spoke:
        ax.plot(
            [0.0, r0_u],
            [0.0, 0.0],
            color="#666666",
            linestyle=":",
            linewidth=1.3 if poster else 0.9,
            zorder=4,
        )
    ax.plot(
        r0_u,
        0.0,
        marker="D",
        markersize=6.8 if poster else 4.8,
        color="#222222",
        linestyle="None",
        zorder=9,
        label=r"Jarak awal $r_0$" if show_in_legend else "_nolegend_",
    )


def _orbit_class_text(
    orbit_class: str,
    *,
    parabolic_sensitive: bool,
    termination_reason: str,
) -> str:
    if orbit_class == "circular":
        base = "orbit lingkaran"
    elif orbit_class == "elliptic":
        base = "orbit elips"
    elif orbit_class == "parabolic":
        base = "lintasan parabola (sensitif)" if parabolic_sensitive else "lintasan parabola"
    elif orbit_class == "hyperbolic":
        base = "lintasan hiperbola"
    else:
        base = orbit_class

    if termination_reason == "collision":
        return f"{base}, tumbukan"
    return base


@dataclass(frozen=True, slots=True)
class _F1RunData:
    run_id: str
    scenario: str
    k: float
    orbit_class: str
    parabolic_sensitive: bool
    termination_reason: str
    r0_m: float
    R_central_m: float
    x_m: npt.NDArray[np.float64]
    y_m: npt.NDArray[np.float64]


_F1_REQUIRED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "orbit_class_analytic",
    "parabolic_sensitive",
    "termination_reason",
    "r0_m",
    "R_central_m",
    "x_m",
    "y_m",
)


def _load_f1_runs(csv_path: Path) -> dict[str, list[_F1RunData]]:
    rows = _read_derived_rows(csv_path, required_columns=_F1_REQUIRED_COLUMNS)
    grouped = _group_rows_by_run_id(rows, csv_path)

    by_scenario: dict[str, list[_F1RunData]] = {}
    for rid, grp in grouped.items():
        first = grp[0]
        scenario = first["scenario"].strip()
        if not scenario:
            raise ValueError(f"Run {rid!r} pada {csv_path} kehilangan 'scenario'.")
        k_val = _req_float(first.get("k"), "k", csv_path)
        orbit_class = first["orbit_class_analytic"].strip()
        parabolic_sensitive = _opt_bool(first.get("parabolic_sensitive")) is True
        termination_reason = first["termination_reason"].strip()
        r0_m = _req_float(first.get("r0_m"), "r0_m", csv_path)
        r_central_m = _req_float(first.get("R_central_m"), "R_central_m", csv_path)
        x_m = np.array([_req_float(r.get("x_m"), "x_m", csv_path) for r in grp], dtype=np.float64)
        y_m = np.array([_req_float(r.get("y_m"), "y_m", csv_path) for r in grp], dtype=np.float64)
        by_scenario.setdefault(scenario, []).append(
            _F1RunData(
                run_id=rid,
                scenario=scenario,
                k=k_val,
                orbit_class=orbit_class,
                parabolic_sensitive=parabolic_sensitive,
                termination_reason=termination_reason,
                r0_m=r0_m,
                R_central_m=r_central_m,
                x_m=x_m,
                y_m=y_m,
            )
        )

    for runs in by_scenario.values():
        runs.sort(key=lambda item: (item.k, item.run_id))

    ordered_keys = sorted(
        by_scenario.keys(),
        key=lambda s: (_scenario_spec(s).order, s),
    )
    return {key: by_scenario[key] for key in ordered_keys}


def _plot_f1_panel(ax: Axes, scenario: str, runs: list[_F1RunData], *, poster: bool) -> None:
    spec = _scenario_spec(scenario)
    l_scale, l_unit = spec.length_scale, spec.length_unit
    r0_u = runs[0].r0_m / l_scale
    r_central_u = runs[0].R_central_m / l_scale

    ax.set_aspect("equal", adjustable="box")

    if scenario == "earth_leo" or r_central_u >= 0.1 * r0_u:
        earth_patch = Circle(
            (0.0, 0.0),
            radius=r_central_u,
            facecolor="#A6CEE3",
            edgecolor="#1F5A7A",
            linewidth=1.5 if poster else 1.1,
            alpha=0.85,
            zorder=2,
            label=r"Benda pusat: Bumi ($R_\oplus$)",
        )
        ax.add_patch(earth_patch)
        ax.plot(0.0, 0.0, marker="+", color="#1F5A7A", markersize=7 if poster else 5, zorder=3)
        ax.plot(
            [0.0, r0_u],
            [0.0, 0.0],
            color="#666666",
            linestyle=":",
            linewidth=1.3 if poster else 0.9,
            zorder=4,
        )
        ax.plot(
            r0_u,
            0.0,
            marker="D",
            markersize=7 if poster else 5,
            color="#222222",
            linestyle="None",
            zorder=9,
            label=r"Jarak awal $r_0$",
        )
    else:
        _draw_central_and_r0_markers(
            ax,
            r0_u=r0_u,
            poster=poster,
            central_label="Benda pusat (Matahari)",
            draw_spoke=True,
        )

    bound_x: list[float] = [0.0, r0_u]
    bound_y: list[float] = [0.0]
    has_escape = False

    for idx, run in enumerate(runs):
        x_u = run.x_m / l_scale
        y_u = run.y_m / l_scale
        color = GALLERY_PALETTE[idx % len(GALLERY_PALETTE)]

        if run.orbit_class == "parabolic":
            linestyle = "--"
        elif run.orbit_class == "hyperbolic":
            linestyle = "-."
        else:
            linestyle = "-"

        is_escape = (
            run.orbit_class in {"parabolic", "hyperbolic"}
            or run.termination_reason == "escaped"
        )
        if is_escape:
            has_escape = True
        else:
            bound_x.extend([float(np.min(x_u)), float(np.max(x_u))])
            bound_y.extend([float(np.min(y_u)), float(np.max(y_u))])

        label = (
            f"{_format_k_label(run.k)}: "
            f"{_orbit_class_text(run.orbit_class, parabolic_sensitive=run.parabolic_sensitive, termination_reason=run.termination_reason)}"
        )
        ax.plot(
            x_u,
            y_u,
            color=color,
            linestyle=linestyle,
            linewidth=(2.8 if poster else 1.8) if run.termination_reason == "collision" else None,
            zorder=5 + (idx % 3),
            label=label,
        )

        if run.termination_reason == "collision":
            ax.plot(
                float(x_u[-1]),
                float(y_u[-1]),
                marker="X",
                markersize=10 if poster else 7.5,
                color=COLLISION_MARKER_COLOR,
                markeredgecolor="white",
                markeredgewidth=0.7,
                linestyle="None",
                zorder=10,
            )

    if scenario == "earth_leo" or r_central_u >= 0.1 * r0_u:
        bound_r_max = max(
            r0_u,
            max((abs(v) for v in (*bound_x, *bound_y)), default=r0_u),
        )
        half = (
            max(2.1 * r0_u, 1.25 * bound_r_max)
            if has_escape
            else max(1.35 * r0_u, 1.2 * bound_r_max)
        )
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
    else:
        if len(bound_x) > 2:
            x_min_b = min(bound_x)
            x_max_b = max(bound_x)
            y_abs_b = max(abs(min(bound_y)), abs(max(bound_y)))
            x_center = 0.5 * (x_min_b + x_max_b)
            half_span = max(0.5 * (x_max_b - x_min_b), y_abs_b, 1.45 * r0_u) * 1.18
            if has_escape:
                half_span = max(half_span, 2.05 * r0_u)
        else:
            x_center = -0.35 * r0_u
            half_span = 2.2 * r0_u
        ax.set_xlim(x_center - half_span, x_center + half_span)
        ax.set_ylim(-half_span, half_span)

    ax.set_xlabel(f"x ({l_unit})")
    ax.set_ylabel(f"y ({l_unit})")
    ax.set_title(spec.title)
    ax.legend(loc="best", frameon=True, framealpha=0.9)


def plot_f1(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F1 (galeri jenis lintasan E1a) dari data turunan F1.csv."""
    source_csv = Path(derived_dir) / "F1.csv"
    by_scenario = _load_f1_runs(source_csv)
    n_panels = len(by_scenario)
    if n_panels == 1:
        figsize = (8.0, 7.6) if poster else (6.0, 5.6)
    else:
        figsize = (15.6, 7.4) if poster else (11.8, 5.6)

    with _figure_context(figsize, poster=poster) as fig:
        for idx, (scenario, runs) in enumerate(by_scenario.items(), start=1):
            ax = fig.add_subplot(1, n_panels, idx)
            _plot_f1_panel(ax, scenario, runs, poster=poster)
        fig.suptitle("Galeri Jenis Lintasan dalam Medan Gravitasi Gaya Sentral")
        return _finalize_figure(
            fig,
            figure_id="F1",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


class _PlotterProtocol(Protocol):
    def __call__(
        self,
        *,
        derived_dir: Path | str = ...,
        figures_dir: Path | str = ...,
        poster: bool = ...,
    ) -> PlotResult: ...


@dataclass(frozen=True, slots=True)
class _F2RunData:
    run_id: str
    scenario: str
    k: float
    integrator: str
    N: int
    r0_m: float
    T_orbit_s: float | None
    t_s: npt.NDArray[np.float64]
    x_m: npt.NDArray[np.float64]
    y_m: npt.NDArray[np.float64]
    x_ana_m: npt.NDArray[np.float64]
    y_ana_m: npt.NDArray[np.float64]


_F2_REQUIRED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "r0_m",
    "T_orbit_s",
    "t_s",
    "x_m",
    "y_m",
    "x_ana_m",
    "y_ana_m",
)


def _load_f2_runs(csv_path: Path) -> list[_F2RunData]:
    rows = _read_derived_rows(csv_path, required_columns=_F2_REQUIRED_COLUMNS)
    grouped = _group_rows_by_run_id(rows, csv_path)

    runs: list[_F2RunData] = []
    for rid, grp in grouped.items():
        first = grp[0]
        runs.append(
            _F2RunData(
                run_id=rid,
                scenario=first["scenario"].strip(),
                k=_req_float(first.get("k"), "k", csv_path),
                integrator=first["integrator"].strip(),
                N=_req_int(first.get("N"), "N", csv_path),
                r0_m=_req_float(first.get("r0_m"), "r0_m", csv_path),
                T_orbit_s=_opt_float(first.get("T_orbit_s")),
                t_s=np.array(
                    [_req_float(r.get("t_s"), "t_s", csv_path) for r in grp], dtype=np.float64
                ),
                x_m=np.array(
                    [_req_float(r.get("x_m"), "x_m", csv_path) for r in grp], dtype=np.float64
                ),
                y_m=np.array(
                    [_req_float(r.get("y_m"), "y_m", csv_path) for r in grp], dtype=np.float64
                ),
                x_ana_m=np.array(
                    [_req_float(r.get("x_ana_m"), "x_ana_m", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                y_ana_m=np.array(
                    [_req_float(r.get("y_ana_m"), "y_ana_m", csv_path) for r in grp],
                    dtype=np.float64,
                ),
            )
        )

    runs.sort(key=lambda item: (_integrator_sort_key(item.integrator), item.run_id))
    return runs


def plot_f2(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F2 (perbandingan 4 integrator langkah kasar E1b) dari data turunan F2.csv."""
    source_csv = Path(derived_dir) / "F2.csv"
    runs = _load_f2_runs(source_csv)

    ref_candidate = next((r for r in runs if r.integrator == "rk4"), runs[0])
    scenario = ref_candidate.scenario
    spec = _scenario_spec(scenario)
    l_scale, l_unit = spec.length_scale, spec.length_unit
    t_scale, t_unit = spec.time_scale, spec.time_unit
    r0_u = ref_candidate.r0_m / l_scale

    if ref_candidate.T_orbit_s is not None and ref_candidate.T_orbit_s > 0.0:
        mask_one = ref_candidate.t_s <= ref_candidate.T_orbit_s * 1.01
        if int(np.sum(mask_one)) >= 2:
            x_ana_u = ref_candidate.x_ana_m[mask_one] / l_scale
            y_ana_u = ref_candidate.y_ana_m[mask_one] / l_scale
        else:
            x_ana_u = ref_candidate.x_ana_m / l_scale
            y_ana_u = ref_candidate.y_ana_m / l_scale
        n_orbits_val = float(ref_candidate.t_s[-1]) / ref_candidate.T_orbit_s
        t_orb_u = ref_candidate.T_orbit_s / t_scale
        dur_text = (
            f"{_fmt_comma(n_orbits_val, '.3g')} "
            rf"$T_\mathrm{{orbit}}$ ($1\,T_\mathrm{{orbit}}$ = {_fmt_comma(t_orb_u, '.4g')} {t_unit})"
        )
    else:
        x_ana_u = ref_candidate.x_ana_m / l_scale
        y_ana_u = ref_candidate.y_ana_m / l_scale
        dur_text = f"{_fmt_comma(float(ref_candidate.t_s[-1]) / t_scale, '.4g')} {t_unit}"

    max_abs_data = max(
        max(
            float(np.max(np.abs(run.x_m / l_scale))),
            float(np.max(np.abs(run.y_m / l_scale))),
        )
        for run in runs
    )
    half_full = min(max(max_abs_data * 1.08, 3.0 * r0_u), 15.0 * r0_u)

    r_ana_max = float(np.max(np.hypot(x_ana_u, y_ana_u)))
    zoom_xs = [float(np.min(x_ana_u)), float(np.max(x_ana_u))]
    zoom_ys = [float(np.min(y_ana_u)), float(np.max(y_ana_u))]
    for run in runs:
        rx = run.x_m / l_scale
        ry = run.y_m / l_scale
        if float(np.max(np.hypot(rx, ry))) <= 1.6 * r_ana_max:
            zoom_xs.extend([float(np.min(rx)), float(np.max(rx))])
            zoom_ys.extend([float(np.min(ry)), float(np.max(ry))])

    x_zoom_min, x_zoom_max = min(zoom_xs), max(zoom_xs)
    y_zoom_min, y_zoom_max = min(zoom_ys), max(zoom_ys)
    x_zoom_mid = 0.5 * (x_zoom_min + x_zoom_max)
    y_zoom_mid = 0.5 * (y_zoom_min + y_zoom_max)
    half_zoom = (
        max(0.5 * (x_zoom_max - x_zoom_min), 0.5 * (y_zoom_max - y_zoom_min), 1.3 * r0_u) * 1.22
    )

    figsize = (15.6, 7.4) if poster else (11.8, 5.6)
    with _figure_context(figsize, poster=poster) as fig:
        ax_full = fig.add_subplot(1, 2, 1)
        ax_zoom = fig.add_subplot(1, 2, 2)

        for ax, show_extra_markers in ((ax_full, True), (ax_zoom, False)):
            ax.set_aspect("equal", adjustable="box")
            _draw_central_and_r0_markers(
                ax,
                r0_u=r0_u,
                poster=poster,
                show_in_legend=show_extra_markers,
            )
            ax.plot(
                x_ana_u,
                y_ana_u,
                color=REFERENCE_COLOR,
                linestyle="--",
                linewidth=1.9 if poster else 1.3,
                zorder=7,
                label="Tolok ukur analitik",
            )
            for idx, run in enumerate(runs):
                style = _integrator_style(run.integrator, idx)
                ax.plot(
                    run.x_m / l_scale,
                    run.y_m / l_scale,
                    color=style.color,
                    linestyle=style.linestyle,
                    zorder=style.zorder,
                    label=style.label,
                )
            ax.set_xlabel(f"x ({l_unit})")
            ax.set_ylabel(f"y ({l_unit})")

        ax_full.set_xlim(-half_full, half_full)
        ax_full.set_ylim(-half_full, half_full)
        ax_full.set_title("Skala Penuh (Spiral Keluar Euler)")
        ax_full.legend(loc="best", frameon=True, framealpha=0.9)

        ax_zoom.set_xlim(x_zoom_mid - half_zoom, x_zoom_mid + half_zoom)
        ax_zoom.set_ylim(y_zoom_mid - half_zoom, y_zoom_mid + half_zoom)
        ax_zoom.set_title("Tampilan Dekat Orbit Terikat")
        ax_zoom.legend(loc="best", frameon=True, framealpha=0.9)

        fig.suptitle(
            f"Perbandingan Empat Integrator Langkah Kasar "
            f"({spec.title}, k = {_fmt_comma(ref_candidate.k)}, "
            f"N = {ref_candidate.N}, {dur_text})"
        )
        return _finalize_figure(
            fig,
            figure_id="F2",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


@dataclass(frozen=True, slots=True)
class _F3RunData:
    run_id: str
    scenario: str
    k: float
    integrator: str
    N: int
    termination_reason: str
    T_orbit_s: float | None
    t_stop_s: float
    escaped_at_orbits: float | None
    annotation: str
    t_s: npt.NDArray[np.float64]
    t_orbits: npt.NDArray[np.float64] | None
    abs_rel_eps_err: npt.NDArray[np.float64]
    abs_rel_h_err: npt.NDArray[np.float64]


_F3_REQUIRED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "termination_reason",
    "T_orbit_s",
    "t_stop_s",
    "escaped_at_orbits",
    "annotation",
    "t_s",
    "t_orbits",
    "abs_rel_eps_err",
    "abs_rel_h_err",
)


def _load_f3_runs(csv_path: Path) -> list[_F3RunData]:
    rows = _read_derived_rows(csv_path, required_columns=_F3_REQUIRED_COLUMNS)
    grouped = _group_rows_by_run_id(rows, csv_path)

    runs: list[_F3RunData] = []
    for rid, grp in grouped.items():
        first = grp[0]
        runs.append(
            _F3RunData(
                run_id=rid,
                scenario=first["scenario"].strip(),
                k=_req_float(first.get("k"), "k", csv_path),
                integrator=first["integrator"].strip(),
                N=_req_int(first.get("N"), "N", csv_path),
                termination_reason=first["termination_reason"].strip(),
                T_orbit_s=_opt_float(first.get("T_orbit_s")),
                t_stop_s=_req_float(first.get("t_stop_s"), "t_stop_s", csv_path),
                escaped_at_orbits=_opt_float(first.get("escaped_at_orbits")),
                annotation=first.get("annotation", "").strip(),
                t_s=np.array(
                    [_req_float(r.get("t_s"), "t_s", csv_path) for r in grp], dtype=np.float64
                ),
                t_orbits=_parse_optional_series(grp, "t_orbits"),
                abs_rel_eps_err=np.array(
                    [
                        _req_float(r.get("abs_rel_eps_err"), "abs_rel_eps_err", csv_path)
                        for r in grp
                    ],
                    dtype=np.float64,
                ),
                abs_rel_h_err=np.array(
                    [_req_float(r.get("abs_rel_h_err"), "abs_rel_h_err", csv_path) for r in grp],
                    dtype=np.float64,
                ),
            )
        )

    runs.sort(key=lambda item: (_integrator_sort_key(item.integrator), item.run_id))
    return runs


def plot_f3(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F3 (kekekalan |δε(t)| dan |δh(t)| jangka panjang E2a) dari F3.csv."""
    source_csv = Path(derived_dir) / "F3.csv"
    runs = _load_f3_runs(source_csv)

    ref = runs[0]
    scenario = ref.scenario
    spec = _scenario_spec(scenario)
    t_scale, t_unit = spec.time_scale, spec.time_unit
    use_orbits = all(r.t_orbits is not None for r in runs) and (
        ref.T_orbit_s is not None and ref.T_orbit_s > 0.0
    )
    x_label = _orbit_time_x_label(ref.T_orbit_s if use_orbits else None, scenario)

    x_series_list: list[npt.NDArray[np.float64]] = [
        run.t_orbits if (use_orbits and run.t_orbits is not None) else run.t_s / t_scale
        for run in runs
    ]
    eps_series_list = [np.maximum(run.abs_rel_eps_err, LOG_DISPLAY_FLOOR) for run in runs]
    h_series_list = [np.maximum(run.abs_rel_h_err, LOG_DISPLAY_FLOOR) for run in runs]

    x_max = max(float(np.max(xs)) for xs in x_series_list)
    log_eps_min = math.log10(min(float(np.min(vals)) for vals in eps_series_list))
    log_eps_max = math.log10(max(float(np.max(vals)) for vals in eps_series_list))
    log_eps_mid = 0.5 * (log_eps_min + log_eps_max)

    figsize = (13.0, 9.2) if poster else (9.6, 7.0)
    with _figure_context(figsize, poster=poster) as fig:
        ax_eps = fig.add_subplot(2, 1, 1)
        ax_h = fig.add_subplot(2, 1, 2, sharex=ax_eps)

        ax_eps.set_yscale("log")
        ax_h.set_yscale("log")

        for idx, (run, x_vals, eps_vals, h_vals) in enumerate(
            zip(runs, x_series_list, eps_series_list, h_series_list, strict=True)
        ):
            style = _integrator_style(run.integrator, idx)

            ax_eps.plot(
                x_vals,
                eps_vals,
                color=style.color,
                linestyle=style.linestyle,
                zorder=style.zorder,
                label=style.label,
            )
            ax_h.plot(
                x_vals,
                h_vals,
                color=style.color,
                linestyle=style.linestyle,
                zorder=style.zorder,
                label=style.label,
            )

            if run.termination_reason == "escaped" or run.annotation:
                x_last = float(x_vals[-1])
                y_eps_last = float(eps_vals[-1])
                y_h_last = float(h_vals[-1])
                ann_text = _escape_callout_text(
                    run.annotation,
                    x_last,
                    use_orbits=use_orbits,
                    time_unit=t_unit,
                )
                _annotate_early_escape(
                    ax_eps,
                    x_last=x_last,
                    y_primary_last=y_eps_last,
                    x_max=x_max,
                    log_y_mid=log_eps_mid,
                    style=style,
                    ann_text=ann_text,
                    poster=poster,
                    secondary_axes=(ax_h,),
                    y_secondary_lasts=(y_h_last,),
                )

        ref_line = ax_h.axhline(
            1e-12,
            color=REFERENCE_COLOR,
            linestyle=":",
            linewidth=1.6 if poster else 1.1,
            zorder=2,
            label=r"Kriteria kekekalan $10^{-12}$",
        )

        ax_eps.set_ylim(bottom=LOG_DISPLAY_FLOOR * 0.5)
        ax_h.set_ylim(bottom=LOG_DISPLAY_FLOOR * 0.5)
        ax_eps.tick_params(labelbottom=False)

        ax_eps.set_ylabel("Galat energi relatif\n" + r"$|\delta\varepsilon(t)|$ (tanpa dimensi)")
        ax_h.set_ylabel("Galat momentum sudut relatif\n" + r"$|\delta h(t)|$ (tanpa dimensi)")
        ax_h.set_xlabel(x_label)

        ax_eps.set_title("Kekekalan Energi Mekanik Spesifik")
        ax_h.set_title("Kekekalan Momentum Sudut Spesifik")

        ax_eps.legend(loc="best", ncol=2, frameon=True, framealpha=0.92)
        ax_h.legend(handles=[ref_line], loc="lower right", frameon=True, framealpha=0.92)

        fig.suptitle(
            f"Uji Kekekalan Jangka Panjang "
            f"({spec.title}, k = {_fmt_comma(ref.k)}, N = {ref.N})"
        )
        return _finalize_figure(
            fig,
            figure_id="F3",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


def _break_angle_jumps(
    theta_deg: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    if theta_deg.size < 2:
        return theta_deg, values
    jump_idx = np.flatnonzero(np.abs(np.diff(theta_deg)) > 180.0) + 1
    if jump_idx.size == 0:
        return theta_deg, values
    return (
        np.insert(theta_deg, jump_idx, np.nan),
        np.insert(values, jump_idx, np.nan),
    )


@dataclass(frozen=True, slots=True)
class _F4RunData:
    run_id: str
    scenario: str
    k: float
    orbit_class: str
    integrator: str
    N: int
    theta_rad: npt.NDArray[np.float64]
    conic_residual_over_p: npt.NDArray[np.float64]
    max_abs_conic_residual_over_p: float
    max_abs_conic_residual_osc_omega_over_p: float
    abs_mean_e_osc_err: float
    rel_mean_e_osc_err: float | None
    rel_mean_a_osc_err: float


_F4_REQUIRED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "orbit_class",
    "theta_rad",
    "conic_residual_over_p",
    "max_abs_conic_residual_over_p",
    "max_abs_conic_residual_osc_omega_over_p",
    "abs_mean_e_osc_err",
    "rel_mean_e_osc_err",
    "rel_mean_a_osc_err",
)


def _load_f4_runs(csv_path: Path) -> list[_F4RunData]:
    rows = _read_derived_rows(csv_path, required_columns=_F4_REQUIRED_COLUMNS)
    grouped = _group_rows_by_run_id(rows, csv_path)

    runs: list[_F4RunData] = []
    for rid, grp in grouped.items():
        first = grp[0]
        runs.append(
            _F4RunData(
                run_id=rid,
                scenario=first["scenario"].strip(),
                k=_req_float(first.get("k"), "k", csv_path),
                orbit_class=first["orbit_class"].strip(),
                integrator=first["integrator"].strip(),
                N=_req_int(first.get("N"), "N", csv_path),
                theta_rad=np.array(
                    [_req_float(r.get("theta_rad"), "theta_rad", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                conic_residual_over_p=np.array(
                    [
                        _req_float(
                            r.get("conic_residual_over_p"),
                            "conic_residual_over_p",
                            csv_path,
                        )
                        for r in grp
                    ],
                    dtype=np.float64,
                ),
                max_abs_conic_residual_over_p=_req_float(
                    first.get("max_abs_conic_residual_over_p"),
                    "max_abs_conic_residual_over_p",
                    csv_path,
                ),
                max_abs_conic_residual_osc_omega_over_p=_req_float(
                    first.get("max_abs_conic_residual_osc_omega_over_p"),
                    "max_abs_conic_residual_osc_omega_over_p",
                    csv_path,
                ),
                abs_mean_e_osc_err=_req_float(
                    first.get("abs_mean_e_osc_err"),
                    "abs_mean_e_osc_err",
                    csv_path,
                ),
                rel_mean_e_osc_err=_opt_float(first.get("rel_mean_e_osc_err")),
                rel_mean_a_osc_err=_req_float(
                    first.get("rel_mean_a_osc_err"),
                    "rel_mean_a_osc_err",
                    csv_path,
                ),
            )
        )

    runs.sort(
        key=lambda item: (
            _scenario_spec(item.scenario).order,
            item.scenario,
            item.k,
            _integrator_sort_key(item.integrator),
            item.N,
            item.run_id,
        )
    )
    return runs


def plot_f4(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F4 (Hukum Kepler I: residual radial dan elemen oskulasi E2b) dari F4.csv."""
    source_csv = Path(derived_dir) / "F4.csv"
    runs = _load_f4_runs(source_csv)

    figsize = (15.8, 7.2) if poster else (12.2, 5.2)
    with _figure_context(figsize, poster=poster) as fig:
        ax_res = fig.add_subplot(1, 2, 1)
        ax_osc = fig.add_subplot(1, 2, 2)

        has_dup_sk = len({(r.scenario, r.k) for r in runs}) < len(runs)
        has_dup_skn = len({(r.scenario, r.k, r.N) for r in runs}) < len(runs)

        ax_res.axhline(
            0.0,
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.5 if poster else 1.0,
            zorder=2,
            label="Acuan analitik (0)",
        )

        max_abs_res = 0.0
        for idx, run in enumerate(runs):
            theta_deg = np.degrees(np.mod(run.theta_rad, 2.0 * math.pi))
            x_plot, y_plot = _break_angle_jumps(theta_deg, run.conic_residual_over_p)
            max_abs_res = max(max_abs_res, float(np.max(np.abs(run.conic_residual_over_p))))
            color = GALLERY_PALETTE[idx % len(GALLERY_PALETTE)]
            linestyle = "--" if run.scenario == "earth_leo" else "-"
            label = f"{_scenario_spec(run.scenario).short_label}, {_format_k_label(run.k)}"
            if has_dup_skn:
                label = f"{label} ({_integrator_style(run.integrator).label}, N={run.N})"
            elif has_dup_sk:
                label = f"{label} (N={run.N})"
            ax_res.plot(
                x_plot,
                y_plot,
                color=color,
                linestyle=linestyle,
                zorder=3 + (idx % 4),
                label=label,
            )

        if max_abs_res >= 2e-4:
            ax_res.axhline(
                1e-3,
                color="#666666",
                linestyle=":",
                linewidth=1.4 if poster else 1.0,
                zorder=2,
                label=r"Target $\pm 10^{-3}$",
            )
            ax_res.axhline(
                -1e-3,
                color="#666666",
                linestyle=":",
                linewidth=1.4 if poster else 1.0,
                zorder=2,
                label="_nolegend_",
            )

        ax_res.set_xlim(0.0, 360.0)
        ax_res.set_xticks([0, 90, 180, 270, 360])
        ax_res.set_xlabel(r"Sudut orbit $\theta$ (derajat)")
        ax_res.set_ylabel(r"Residual radial $\Delta r(\theta)/p$ (tanpa dimensi)")
        ax_res.set_title("Residual Bentuk Konik Hukum Kepler I")
        ax_res.legend(loc="best", ncol=2 if len(runs) > 5 else 1, frameon=True, framealpha=0.9)

        n_runs = len(runs)
        x_pos = np.arange(n_runs, dtype=np.float64)
        bar_w = 0.19

        e_vals = np.array(
            [
                max(
                    run.rel_mean_e_osc_err
                    if run.rel_mean_e_osc_err is not None
                    else run.abs_mean_e_osc_err,
                    LOG_DISPLAY_FLOOR,
                )
                for run in runs
            ],
            dtype=np.float64,
        )
        a_vals = np.array(
            [max(run.rel_mean_a_osc_err, LOG_DISPLAY_FLOOR) for run in runs],
            dtype=np.float64,
        )
        c_fixed_vals = np.array(
            [max(run.max_abs_conic_residual_over_p, LOG_DISPLAY_FLOOR) for run in runs],
            dtype=np.float64,
        )
        c_osc_vals = np.array(
            [max(run.max_abs_conic_residual_osc_omega_over_p, LOG_DISPLAY_FLOOR) for run in runs],
            dtype=np.float64,
        )

        all_vals = np.concatenate((e_vals, a_vals, c_fixed_vals, c_osc_vals))
        min_bar = float(np.min(all_vals))
        max_bar = float(np.max(all_vals))
        y_floor = max(LOG_DISPLAY_FLOOR * 0.5, 10.0 ** (math.floor(math.log10(min_bar)) - 1.0))

        ax_osc.set_yscale("log")
        bar_specs = (
            (-1.5 * bar_w, e_vals, "#0072B2", r"Galat $\langle e_\mathrm{osk}\rangle$ (rel.; abs. jika $e=0$)"),
            (-0.5 * bar_w, a_vals, "#009E73", r"Galat relatif $\langle a_\mathrm{osk}\rangle$"),
            (0.5 * bar_w, c_fixed_vals, "#D55E00", r"Maks $|\Delta r/p|$ ($\omega$ tetap)"),
            (1.5 * bar_w, c_osc_vals, "#CC79A7", r"Maks $|\Delta r/p|$ ($\omega_\mathrm{osk}$)"),
        )
        for offset, vals, color, label in bar_specs:
            ax_osc.bar(
                x_pos + offset,
                np.maximum(vals - y_floor, y_floor * 0.1),
                width=bar_w,
                bottom=y_floor,
                color=color,
                edgecolor="#222222",
                linewidth=0.5,
                alpha=0.88,
                zorder=3,
                label=label,
            )

        ax_osc.axhline(
            1e-3,
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.6 if poster else 1.1,
            zorder=5,
            label=r"Target $10^{-3}$",
        )
        ax_osc.set_ylim(bottom=y_floor, top=max(max_bar * 25.0, 2e-2))
        ax_osc.set_xticks(x_pos)
        tick_labels = []
        for r in runs:
            base_tick = f"{_scenario_spec(r.scenario).tick_label}\nk={_fmt_comma(r.k, '.3g')}"
            if has_dup_skn:
                base_tick = f"{base_tick}\n({r.integrator}, N={r.N})"
            elif has_dup_sk:
                base_tick = f"{base_tick}\n(N={r.N})"
            tick_labels.append(base_tick)
        ax_osc.set_xticklabels(tick_labels)
        ax_osc.set_xlabel(r"Skenario dan rasio kecepatan $k$")
        ax_osc.set_ylabel("Deviasi relatif / residual (tanpa dimensi)")
        ax_osc.set_title("Elemen Oskulasi dan Residual Konik Maksimum")
        ax_osc.legend(loc="best", frameon=True, framealpha=0.92)

        fig.suptitle("Validasi Hukum Kepler I: Residual Radial dan Elemen Oskulasi")
        return _finalize_figure(
            fig,
            figure_id="F4",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


@dataclass(frozen=True, slots=True)
class _F5StepRunData:
    run_id: str
    scenario: str
    k: float
    integrator: str
    N: int
    T_orbit_s: float | None
    h0_half_m2_s: float
    t_start_s: npt.NDArray[np.float64]
    t_mid_s: npt.NDArray[np.float64]
    t_mid_orbits: npt.NDArray[np.float64] | None
    x_start_m: npt.NDArray[np.float64]
    y_start_m: npt.NDArray[np.float64]
    x_end_m: npt.NDArray[np.float64]
    y_end_m: npt.NDArray[np.float64]
    dA_dt_m2_s: npt.NDArray[np.float64]
    max_abs_rel_dA_dt_err: float


@dataclass(frozen=True, slots=True)
class _F5SectorData:
    run_id: str
    sector_id: int
    t_start_s: float
    t_end_s: float
    x_start_m: float
    y_start_m: float
    x_end_m: float
    y_end_m: float
    sector_area_m2: float
    sector_area_analytic_m2: float
    sector_area_rel_err: float


_F5_REQUIRED_COLUMNS: tuple[str, ...] = (
    "row_type",
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "T_orbit_s",
    "h0_half_m2_s",
    "t_start_s",
    "t_end_s",
    "t_mid_s",
    "t_mid_orbits",
    "x_start_m",
    "y_start_m",
    "x_end_m",
    "y_end_m",
    "dA_dt_m2_s",
    "max_abs_rel_dA_dt_err",
    "sector_id",
    "sector_area_m2",
    "sector_area_analytic_m2",
    "sector_area_rel_err",
)


def _load_f5_data(csv_path: Path) -> tuple[list[_F5StepRunData], list[_F5SectorData]]:
    rows = _read_derived_rows(csv_path, required_columns=_F5_REQUIRED_COLUMNS)
    step_rows: list[dict[str, str]] = []
    sectors: list[_F5SectorData] = []

    for row in rows:
        rt = row["row_type"].strip()
        rid = row["run_id"].strip()
        if not rid:
            raise ValueError(f"Baris pada {csv_path} kehilangan 'run_id'.")
        if rt == "step":
            step_rows.append(row)
        elif rt == "sector":
            sectors.append(
                _F5SectorData(
                    run_id=rid,
                    sector_id=_req_int(row.get("sector_id"), "sector_id", csv_path),
                    t_start_s=_req_float(row.get("t_start_s"), "t_start_s", csv_path),
                    t_end_s=_req_float(row.get("t_end_s"), "t_end_s", csv_path),
                    x_start_m=_req_float(row.get("x_start_m"), "x_start_m", csv_path),
                    y_start_m=_req_float(row.get("y_start_m"), "y_start_m", csv_path),
                    x_end_m=_req_float(row.get("x_end_m"), "x_end_m", csv_path),
                    y_end_m=_req_float(row.get("y_end_m"), "y_end_m", csv_path),
                    sector_area_m2=_req_float(
                        row.get("sector_area_m2"), "sector_area_m2", csv_path
                    ),
                    sector_area_analytic_m2=_req_float(
                        row.get("sector_area_analytic_m2"),
                        "sector_area_analytic_m2",
                        csv_path,
                    ),
                    sector_area_rel_err=_req_float(
                        row.get("sector_area_rel_err"),
                        "sector_area_rel_err",
                        csv_path,
                    ),
                )
            )
        else:
            raise ValueError(f"Nilai row_type tidak dikenal pada {csv_path}: {rt!r}.")

    if not step_rows:
        raise ValueError(f"Berkas {csv_path} tidak memuat baris 'step'.")
    if not sectors:
        raise ValueError(f"Berkas {csv_path} tidak memuat baris 'sector'.")

    grouped_steps = _group_rows_by_run_id(step_rows, csv_path)
    step_runs: list[_F5StepRunData] = []
    for rid, grp in grouped_steps.items():
        first = grp[0]
        step_runs.append(
            _F5StepRunData(
                run_id=rid,
                scenario=first["scenario"].strip(),
                k=_req_float(first.get("k"), "k", csv_path),
                integrator=first["integrator"].strip(),
                N=_req_int(first.get("N"), "N", csv_path),
                T_orbit_s=_opt_float(first.get("T_orbit_s")),
                h0_half_m2_s=_req_float(first.get("h0_half_m2_s"), "h0_half_m2_s", csv_path),
                t_start_s=np.array(
                    [_req_float(r.get("t_start_s"), "t_start_s", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                t_mid_s=np.array(
                    [_req_float(r.get("t_mid_s"), "t_mid_s", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                t_mid_orbits=_parse_optional_series(grp, "t_mid_orbits"),
                x_start_m=np.array(
                    [_req_float(r.get("x_start_m"), "x_start_m", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                y_start_m=np.array(
                    [_req_float(r.get("y_start_m"), "y_start_m", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                x_end_m=np.array(
                    [_req_float(r.get("x_end_m"), "x_end_m", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                y_end_m=np.array(
                    [_req_float(r.get("y_end_m"), "y_end_m", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                dA_dt_m2_s=np.array(
                    [_req_float(r.get("dA_dt_m2_s"), "dA_dt_m2_s", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                max_abs_rel_dA_dt_err=_req_float(
                    first.get("max_abs_rel_dA_dt_err"),
                    "max_abs_rel_dA_dt_err",
                    csv_path,
                ),
            )
        )

    step_runs.sort(key=lambda item: (_integrator_sort_key(item.integrator), item.run_id))
    sectors.sort(key=lambda sec: sec.sector_id)
    return step_runs, sectors


def plot_f5(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F5 (Hukum Kepler II: 12 juring dan kecepatan sektor dA/dt) dari F5.csv."""
    source_csv = Path(derived_dir) / "F5.csv"
    step_runs, sectors = _load_f5_data(source_csv)

    ref_run = next(
        (r for r in step_runs if r.run_id == sectors[0].run_id),
        next((r for r in step_runs if r.integrator == "verlet"), step_runs[0]),
    )
    scenario = ref_run.scenario
    spec = _scenario_spec(scenario)
    l_scale, l_unit = spec.length_scale, spec.length_unit
    t_scale = spec.time_scale
    area_scale, area_unit = _area_unit(scenario)
    vel_scale, vel_unit = _sector_velocity_unit(scenario)

    use_orbits = all(r.t_mid_orbits is not None for r in step_runs) and (
        ref_run.T_orbit_s is not None and ref_run.T_orbit_s > 0.0
    )
    rate_x_label = _orbit_time_x_label(ref_run.T_orbit_s if use_orbits else None, scenario)

    figsize = (16.0, 7.2) if poster else (12.4, 5.4)
    with _figure_context(figsize, poster=poster) as fig:
        ax_sectors = fig.add_subplot(1, 2, 1)
        ax_rate = fig.add_subplot(1, 2, 2)

        ax_sectors.set_aspect("equal", adjustable="box")

        x_traj = np.append(ref_run.x_start_m, ref_run.x_end_m[-1]) / l_scale
        y_traj = np.append(ref_run.y_start_m, ref_run.y_end_m[-1]) / l_scale
        ax_sectors.plot(
            x_traj,
            y_traj,
            color="#1E3A5F",
            linewidth=2.2 if poster else 1.5,
            zorder=4,
            label=f"Lintasan ({_integrator_style(ref_run.integrator).label})",
        )

        sector_colors = ("#009E73", "#56B4E9")
        for idx, sec in enumerate(sectors):
            mask = (ref_run.t_start_s > sec.t_start_s) & (ref_run.t_start_s < sec.t_end_s)
            arc_x = ref_run.x_start_m[mask] / l_scale
            arc_y = ref_run.y_start_m[mask] / l_scale

            xs_start_u = sec.x_start_m / l_scale
            ys_start_u = sec.y_start_m / l_scale
            xs_end_u = sec.x_end_m / l_scale
            ys_end_u = sec.y_end_m / l_scale

            verts: list[tuple[float, float]] = [(0.0, 0.0), (xs_start_u, ys_start_u)]
            verts.extend(
                (float(xv), float(yv)) for xv, yv in zip(arc_x, arc_y, strict=True)
            )
            verts.append((xs_end_u, ys_end_u))

            poly = Polygon(
                verts,
                closed=True,
                facecolor=sector_colors[idx % 2],
                edgecolor="#1E3A5F",
                linewidth=0.9 if poster else 0.65,
                alpha=0.38,
                zorder=2,
            )
            ax_sectors.add_patch(poly)

            ang_s = math.atan2(ys_start_u, xs_start_u)
            ang_e = math.atan2(ys_end_u, xs_end_u)
            d_ang = (ang_e - ang_s) % (2.0 * math.pi)
            ang_mid = ang_s + 0.5 * d_ang

            if arc_x.size > 0:
                mid_idx = arc_x.size // 2
                r_arc = math.hypot(float(arc_x[mid_idx]), float(arc_y[mid_idx]))
            else:
                r_arc = math.hypot(0.5 * (xs_start_u + xs_end_u), 0.5 * (ys_start_u + ys_end_u))
            radial_frac = 0.56 if sec.sector_id % 2 == 1 else 0.75
            tx = radial_frac * r_arc * math.cos(ang_mid)
            ty = radial_frac * r_arc * math.sin(ang_mid)
            area_u = sec.sector_area_m2 / area_scale
            ax_sectors.text(
                tx,
                ty,
                f"{sec.sector_id}\n{_fmt_sector_area(area_u)}",
                ha="center",
                va="center",
                fontsize=9.2 if poster else 6.8,
                fontweight="bold",
                color="#12263A",
                zorder=6,
            )

        r0_u = float(x_traj[0])
        _draw_central_and_r0_markers(ax_sectors, r0_u=r0_u, poster=poster)

        x_min_t = float(np.min(x_traj))
        x_max_t = float(np.max(x_traj))
        y_abs_t = float(np.max(np.abs(y_traj)))
        x_mid_t = 0.5 * (x_min_t + x_max_t)
        half_span = max(0.5 * (x_max_t - x_min_t), y_abs_t, r0_u) * 1.28
        ax_sectors.set_xlim(x_mid_t - half_span, x_mid_t + half_span)
        ax_sectors.set_ylim(-half_span, half_span)

        sec_ana_u = sectors[0].sector_area_analytic_m2 / area_scale
        max_sec_rel_err = max(abs(s.sector_area_rel_err) for s in sectors)
        ax_sectors.text(
            0.02,
            0.02,
            (
                f"Satuan luas juring: {area_unit}\n"
                f"Luas analitik: {_fmt_sector_area(sec_ana_u, precision=4)} {area_unit}\n"
                f"Maks |δA|: {max_sec_rel_err:.2e}"
            ),
            transform=ax_sectors.transAxes,
            ha="left",
            va="bottom",
            fontsize=10.5 if poster else 7.8,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "#999999",
                "alpha": 0.9,
            },
            zorder=10,
        )

        ax_sectors.set_xlabel(f"x ({l_unit})")
        ax_sectors.set_ylabel(f"y ({l_unit})")
        n_sec = len(sectors)
        ax_sectors.set_title(
            rf"{n_sec} Juring Sama-Waktu (selang $T_\mathrm{{orbit}}/{n_sec}$)"
        )
        ax_sectors.legend(loc="upper right", frameon=True, framealpha=0.9)

        h0_half_u = ref_run.h0_half_m2_s / vel_scale
        dA_min = h0_half_u
        dA_max = h0_half_u
        summary_lines: list[str] = ["Maks |δ(dA/dt)|:"]

        for idx, run in enumerate(step_runs):
            style = _integrator_style(run.integrator, idx)
            x_vals = (
                run.t_mid_orbits
                if (use_orbits and run.t_mid_orbits is not None)
                else run.t_mid_s / t_scale
            )
            y_vals = run.dA_dt_m2_s / vel_scale
            dA_min = min(dA_min, float(np.min(y_vals)))
            dA_max = max(dA_max, float(np.max(y_vals)))
            ax_rate.plot(
                x_vals,
                y_vals,
                color=style.color,
                linestyle=style.linestyle,
                zorder=style.zorder,
                label=style.label,
            )
            summary_lines.append(f"• {style.label}: {run.max_abs_rel_dA_dt_err:.2e}")

        ax_rate.axhline(
            h0_half_u,
            color=REFERENCE_COLOR,
            linestyle="--",
            linewidth=1.8 if poster else 1.2,
            zorder=7,
            label=r"Acuan analitik $h_0/2$",
        )

        y_pad = max(0.12 * (dA_max - dA_min), 1e-4 * h0_half_u)
        y_low = dA_min - y_pad
        y_high = dA_max + y_pad
        rel_h0 = (h0_half_u - y_low) / (y_high - y_low)
        if rel_h0 < 0.35:
            box_y = 0.25
        else:
            # Beri ruang bawah khusus agar kotak ringkasan tidak menindih garis acuan h0/2
            y_low = h0_half_u - max(1.6 * (y_high - h0_half_u), 2.5 * y_pad)
            box_y = 0.04

        ax_rate.set_ylim(y_low, y_high)
        ax_rate.text(
            0.98,
            box_y,
            "\n".join(summary_lines),
            transform=ax_rate.transAxes,
            ha="right",
            va="bottom",
            fontsize=10.5 if poster else 7.8,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "#999999",
                "alpha": 0.9,
            },
            zorder=10,
        )
        ax_rate.set_xlabel(rate_x_label)
        ax_rate.set_ylabel(f"Kecepatan sektor dA/dt ({vel_unit})")
        ax_rate.set_title("Kecepatan Sektor Hukum Kepler II")
        ax_rate.legend(loc="best", frameon=True, framealpha=0.92)

        fig.suptitle(
            f"Validasi Hukum Kepler II: Juring Sama-Waktu dan Kecepatan Sektor "
            f"({spec.title}, k = {_fmt_comma(ref_run.k)}, N = {ref_run.N})"
        )
        return _finalize_figure(
            fig,
            figure_id="F5",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


@dataclass(frozen=True, slots=True)
class _F6ScenarioData:
    scenario: str
    integrator: str
    N_low: int
    N_high: int
    k: npt.NDArray[np.float64]
    log10_a: npt.NDArray[np.float64]
    log10_T: npt.NDArray[np.float64]
    slope: float
    sigma_slope: float
    intercept: float
    sigma_intercept: float
    GM_ref: float
    GM_measured: float
    sigma_GM: float
    GM_rel_err: float


_F6_REQUIRED_COLUMNS: tuple[str, ...] = (
    "scenario",
    "k",
    "integrator",
    "N_low",
    "N_high",
    "log10_a",
    "log10_T",
    "slope",
    "sigma_slope",
    "intercept",
    "sigma_intercept",
    "GM_ref",
    "GM_measured",
    "sigma_GM",
    "GM_rel_err",
)


def _load_f6_data(csv_path: Path) -> list[_F6ScenarioData]:
    rows = _read_derived_rows(csv_path, required_columns=_F6_REQUIRED_COLUMNS)
    by_scenario: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        scen = row["scenario"].strip()
        if not scen:
            raise ValueError(f"Baris pada {csv_path} kehilangan 'scenario'.")
        by_scenario.setdefault(scen, []).append(row)

    ordered_scenarios = sorted(
        by_scenario.keys(),
        key=lambda s: (_scenario_spec(s).order, s),
    )

    out: list[_F6ScenarioData] = []
    for scen in ordered_scenarios:
        grp = sorted(
            by_scenario[scen],
            key=lambda r: (
                _req_float(r.get("log10_a"), "log10_a", csv_path),
                _req_float(r.get("k"), "k", csv_path),
            ),
        )
        first = grp[0]
        out.append(
            _F6ScenarioData(
                scenario=scen,
                integrator=first["integrator"].strip(),
                N_low=_req_int(first.get("N_low"), "N_low", csv_path),
                N_high=_req_int(first.get("N_high"), "N_high", csv_path),
                k=np.array([_req_float(r.get("k"), "k", csv_path) for r in grp], dtype=np.float64),
                log10_a=np.array(
                    [_req_float(r.get("log10_a"), "log10_a", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                log10_T=np.array(
                    [_req_float(r.get("log10_T"), "log10_T", csv_path) for r in grp],
                    dtype=np.float64,
                ),
                slope=_req_float(first.get("slope"), "slope", csv_path),
                sigma_slope=_req_float(first.get("sigma_slope"), "sigma_slope", csv_path),
                intercept=_req_float(first.get("intercept"), "intercept", csv_path),
                sigma_intercept=_req_float(
                    first.get("sigma_intercept"), "sigma_intercept", csv_path
                ),
                GM_ref=_req_float(first.get("GM_ref"), "GM_ref", csv_path),
                GM_measured=_req_float(first.get("GM_measured"), "GM_measured", csv_path),
                sigma_GM=_req_float(first.get("sigma_GM"), "sigma_GM", csv_path),
                GM_rel_err=_req_float(first.get("GM_rel_err"), "GM_rel_err", csv_path),
            )
        )
    return out


def plot_f6(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F6 (Hukum Kepler III: log T terhadap log a pada E2d) dari F6.csv."""
    source_csv = Path(derived_dir) / "F6.csv"
    scenarios = _load_f6_data(source_csv)

    all_log_a = np.concatenate([s.log10_a for s in scenarios])
    all_log_t = np.concatenate([s.log10_T for s in scenarios])
    x_min, x_max = float(np.min(all_log_a)), float(np.max(all_log_a))
    y_min, y_max = float(np.min(all_log_t)), float(np.max(all_log_t))
    x_span = max(x_max - x_min, 0.4)
    y_span = max(y_max - y_min, 0.4)
    x_pad_lo = x_min - 0.14 * x_span
    x_pad_hi = x_max + 0.14 * x_span
    y_pad_lo = y_min - 0.16 * y_span
    y_pad_hi = y_max + 0.16 * y_span

    figsize = (11.6, 7.6) if poster else (8.8, 5.8)
    with _figure_context(figsize, poster=poster) as fig:
        ax = fig.add_subplot(1, 1, 1)

        for idx, scen in enumerate(scenarios):
            spec = _scenario_spec(scen.scenario)
            color = SCENARIO_COLORS.get(scen.scenario, GALLERY_PALETTE[idx % len(GALLERY_PALETTE)])
            marker = SCENARIO_MARKERS.get(scen.scenario, "o")

            if len(scenarios) >= 2:
                ext_x = np.array([x_pad_lo, x_pad_hi], dtype=np.float64)
                ext_y = scen.slope * ext_x + scen.intercept
                ax.plot(
                    ext_x,
                    ext_y,
                    color=color,
                    linestyle="--",
                    linewidth=1.5 if poster else 1.0,
                    alpha=0.4,
                    zorder=2,
                    label="_nolegend_",
                )

            xs_fit = np.array([float(np.min(scen.log10_a)), float(np.max(scen.log10_a))])
            if xs_fit[0] == xs_fit[1]:
                xs_fit = np.array([xs_fit[0] - 0.1, xs_fit[1] + 0.1])
            ys_fit = scen.slope * xs_fit + scen.intercept
            s_label = _fmt_pm_adaptive(scen.slope, scen.sigma_slope, min_decimals=3)
            ax.plot(
                xs_fit,
                ys_fit,
                color=color,
                linestyle="-",
                linewidth=2.6 if poster else 1.7,
                zorder=4,
                label=f"Regresi {spec.short_label} (s = {s_label})",
            )

            ax.plot(
                scen.log10_a,
                scen.log10_T,
                color=color,
                marker=marker,
                markersize=9.0 if poster else 6.2,
                markeredgecolor="#222222",
                markeredgewidth=0.7,
                linestyle="None",
                zorder=5,
                label=spec.title,
            )

            gm_str = _fmt_gm_pm(scen.GM_measured, scen.sigma_GM)
            box_text = (
                f"{spec.title}\n"
                f"s = {s_label}\n"
                f"GM = {gm_str}\n"
                f"Galat rel. GM = {_fmt_sci_comma(scen.GM_rel_err, 2)}"
            )
            if idx % 2 == 0 and len(scenarios) >= 2:
                # sun_earth berada di kanan-atas -> letakkan kotak di kanan-bawah
                pos_x, pos_y, ha, va = 0.97, 0.03, "right", "bottom"
            elif len(scenarios) >= 2:
                # earth_leo berada di kiri-bawah -> letakkan kotak di kiri-atas
                pos_x, pos_y, ha, va = 0.03, 0.97, "left", "top"
            else:
                pos_x, pos_y, ha, va = 0.03, 0.97, "left", "top"

            ax.text(
                pos_x,
                pos_y,
                box_text,
                transform=ax.transAxes,
                ha=ha,
                va=va,
                fontsize=11.0 if poster else 8.4,
                color="#1E1E1E",
                bbox={
                    "boxstyle": "round,pad=0.38",
                    "facecolor": "white",
                    "edgecolor": color,
                    "linewidth": 1.6 if poster else 1.1,
                    "alpha": 0.94,
                },
                zorder=8,
            )

        ax.set_xlim(x_pad_lo, x_pad_hi)
        ax.set_ylim(y_pad_lo, y_pad_hi)
        ax.set_xlabel(r"$\log_{10}(a\ /\ \mathrm{m})$ (setengah sumbu panjang)")
        ax.set_ylabel(r"$\log_{10}(T_\mathrm{orbit}\ /\ \mathrm{s})$ (periode orbit)")
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=True,
            framealpha=0.92,
        )

        ref0 = scenarios[0]
        integ_label = _integrator_style(ref0.integrator).label
        fig.suptitle(
            f"Validasi Hukum Kepler III pada Dua Skenario "
            rf"({integ_label}, N = {ref0.N_high}; $u_\mathrm{{Richardson}}$ dari N = {ref0.N_low})"
        )
        return _finalize_figure(
            fig,
            figure_id="F6",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


@dataclass(frozen=True, slots=True)
class _F7SimPoint:
    k: float
    integrator: str
    N: int
    e_analytic: float
    e_sim: float
    e_res_metric: float
    e_uses_abs: bool
    inv_a_analytic: float
    inv_a_sim: float
    inv_a_rel: float
    rp_analytic: float
    rp_sim: float
    rp_rel: float
    ra_analytic: float | None
    ra_sim: float | None
    ra_rel: float | None
    T_analytic: float | None
    T_sim: float | None
    T_rel: float | None
    eps_analytic: float
    eps_sim: float
    eps_rel: float


@dataclass(frozen=True, slots=True)
class _F7AnalyticPoint:
    k: float
    e: float
    inv_a: float
    rp: float
    ra: float | None
    T: float | None
    eps: float


@dataclass(frozen=True, slots=True)
class _F7Data:
    scenario: str
    integrator: str
    N: int
    r0_m: float
    sim_points: list[_F7SimPoint]
    analytic_curve: list[_F7AnalyticPoint]


_F7_REQUIRED_COLUMNS: tuple[str, ...] = (
    "row_type",
    "scenario",
    "k",
    "integrator",
    "N",
    "orbit_class",
    "r0_m",
    "GM",
    "e_analytic",
    "e_sim",
    "e_residual",
    "e_rel_err",
    "inv_a_analytic_m_inv",
    "inv_a_sim_m_inv",
    "inv_a_residual_m_inv",
    "inv_a_rel_err",
    "rp_analytic_m",
    "rp_sim_m",
    "rp_residual_m",
    "rp_rel_err",
    "ra_analytic_m",
    "ra_sim_m",
    "ra_residual_m",
    "ra_rel_err",
    "T_analytic_s",
    "T_sim_s",
    "T_residual_s",
    "T_rel_err",
    "eps_analytic_J_kg",
    "eps_sim_J_kg",
    "eps_residual_J_kg",
    "eps_rel_err",
)


def _load_f7_data(csv_path: Path) -> _F7Data:
    rows = _read_derived_rows(csv_path, required_columns=_F7_REQUIRED_COLUMNS)
    sim_points: list[_F7SimPoint] = []
    analytic_curve: list[_F7AnalyticPoint] = []
    scenario = ""
    r0_m = 0.0

    for row in rows:
        rt = row["row_type"].strip()
        row_scen = row["scenario"].strip()
        if row_scen and not scenario:
            scenario = row_scen
        row_r0 = _req_float(row.get("r0_m"), "r0_m", csv_path)
        if r0_m == 0.0:
            r0_m = row_r0

        if rt == "simulation":
            e_rel = _opt_float(row.get("e_rel_err"))
            e_res = _req_float(row.get("e_residual"), "e_residual", csv_path)
            sim_points.append(
                _F7SimPoint(
                    k=_req_float(row.get("k"), "k", csv_path),
                    integrator=row["integrator"].strip() or "verlet",
                    N=_req_int(row.get("N"), "N", csv_path),
                    e_analytic=_req_float(row.get("e_analytic"), "e_analytic", csv_path),
                    e_sim=_req_float(row.get("e_sim"), "e_sim", csv_path),
                    e_res_metric=e_rel if e_rel is not None else e_res,
                    e_uses_abs=(e_rel is None),
                    inv_a_analytic=_req_float(
                        row.get("inv_a_analytic_m_inv"), "inv_a_analytic_m_inv", csv_path
                    ),
                    inv_a_sim=_req_float(
                        row.get("inv_a_sim_m_inv"), "inv_a_sim_m_inv", csv_path
                    ),
                    inv_a_rel=_req_float(row.get("inv_a_rel_err"), "inv_a_rel_err", csv_path),
                    rp_analytic=_req_float(row.get("rp_analytic_m"), "rp_analytic_m", csv_path),
                    rp_sim=_req_float(row.get("rp_sim_m"), "rp_sim_m", csv_path),
                    rp_rel=_req_float(row.get("rp_rel_err"), "rp_rel_err", csv_path),
                    ra_analytic=_opt_float(row.get("ra_analytic_m")),
                    ra_sim=_opt_float(row.get("ra_sim_m")),
                    ra_rel=_opt_float(row.get("ra_rel_err")),
                    T_analytic=_opt_float(row.get("T_analytic_s")),
                    T_sim=_opt_float(row.get("T_sim_s")),
                    T_rel=_opt_float(row.get("T_rel_err")),
                    eps_analytic=_req_float(
                        row.get("eps_analytic_J_kg"), "eps_analytic_J_kg", csv_path
                    ),
                    eps_sim=_req_float(row.get("eps_sim_J_kg"), "eps_sim_J_kg", csv_path),
                    eps_rel=_req_float(row.get("eps_rel_err"), "eps_rel_err", csv_path),
                )
            )
        elif rt == "analytic_curve":
            analytic_curve.append(
                _F7AnalyticPoint(
                    k=_req_float(row.get("k"), "k", csv_path),
                    e=_req_float(row.get("e_analytic"), "e_analytic", csv_path),
                    inv_a=_req_float(
                        row.get("inv_a_analytic_m_inv"), "inv_a_analytic_m_inv", csv_path
                    ),
                    rp=_req_float(row.get("rp_analytic_m"), "rp_analytic_m", csv_path),
                    ra=_opt_float(row.get("ra_analytic_m")),
                    T=_opt_float(row.get("T_analytic_s")),
                    eps=_req_float(row.get("eps_analytic_J_kg"), "eps_analytic_J_kg", csv_path),
                )
            )
        else:
            raise ValueError(f"Nilai row_type tidak dikenal pada {csv_path}: {rt!r}.")

    if not sim_points:
        raise ValueError(f"Berkas {csv_path} tidak memuat baris 'simulation'.")
    if not scenario:
        raise ValueError(f"Berkas {csv_path} kehilangan 'scenario'.")

    sim_points.sort(key=lambda p: p.k)
    if analytic_curve:
        analytic_curve.sort(key=lambda p: p.k)
    else:
        analytic_curve = [
            _F7AnalyticPoint(
                k=p.k,
                e=p.e_analytic,
                inv_a=p.inv_a_analytic,
                rp=p.rp_analytic,
                ra=p.ra_analytic,
                T=p.T_analytic,
                eps=p.eps_analytic,
            )
            for p in sim_points
        ]

    first = sim_points[0]
    return _F7Data(
        scenario=scenario,
        integrator=first.integrator,
        N=first.N,
        r0_m=r0_m,
        sim_points=sim_points,
        analytic_curve=analytic_curve,
    )


def _plot_f7_quantity_pair(
    ax_main: Axes,
    ax_res: Axes,
    *,
    title: str,
    y_label: str,
    k_ana: npt.NDArray[np.float64],
    y_ana: npt.NDArray[np.float64],
    k_sim: npt.NDArray[np.float64],
    y_sim: npt.NDArray[np.float64],
    residuals: npt.NDArray[np.float64],
    k_limits: tuple[float, float],
    sim_style: IntegratorVisualStyle,
    poster: bool,
    zero_line: bool = False,
    cap_top_from_sim: bool = False,
    min_cap_top: float = 0.0,
    residual_abs_note: bool = False,
) -> tuple[Any, ...]:
    valid_ana = np.isfinite(y_ana)
    valid_sim = np.isfinite(y_sim)
    valid_res = np.isfinite(residuals)

    theory_line = ax_main.plot(
        k_ana[valid_ana],
        y_ana[valid_ana],
        color=REFERENCE_COLOR,
        linestyle="-",
        linewidth=2.2 if poster else 1.5,
        zorder=3,
        label="Teori analitik",
    )[0]
    sim_line = ax_main.plot(
        k_sim[valid_sim],
        y_sim[valid_sim],
        color=sim_style.color,
        marker=sim_style.marker,
        markersize=7.2 if poster else 5.2,
        markeredgecolor="#222222",
        markeredgewidth=0.6,
        linestyle="None",
        zorder=5,
        label=sim_style.label,
    )[0]

    if zero_line:
        ax_main.axhline(
            0.0,
            color="#666666",
            linestyle="-",
            linewidth=1.1 if poster else 0.8,
            alpha=0.65,
            zorder=2,
        )

    if cap_top_from_sim and bool(np.any(valid_sim)):
        sim_max = float(np.max(y_sim[valid_sim]))
        top = max(sim_max * 1.35, min_cap_top)
        if top > 0.0:
            ax_main.set_ylim(bottom=0.0, top=top)

    res_k = k_sim[valid_res]
    res_vals = residuals[valid_res]
    if res_vals.size > 0:
        max_abs = float(np.max(np.abs(res_vals)))
        exp = math.floor(math.log10(max_abs)) if max_abs > 0.0 else 0
    else:
        exp = 0
    if abs(exp) >= 2:
        scale_factor = 10.0**exp
        res_scaled = res_vals / scale_factor
        scale_suffix = rf"($\times 10^{{{exp}}}$)"
    else:
        res_scaled = res_vals
        scale_suffix = ""

    ax_res.axhline(
        0.0,
        color=REFERENCE_COLOR,
        linestyle="-",
        linewidth=1.1 if poster else 0.8,
        alpha=0.65,
        zorder=2,
    )
    if res_k.size > 0:
        ax_res.vlines(
            res_k,
            0.0,
            res_scaled,
            color=sim_style.color,
            linewidth=1.6 if poster else 1.1,
            alpha=0.75,
            zorder=3,
        )
        ax_res.plot(
            res_k,
            res_scaled,
            color=sim_style.color,
            marker=sim_style.marker,
            markersize=5.6 if poster else 4.0,
            markeredgecolor="#222222",
            markeredgewidth=0.5,
            linestyle="None",
            zorder=4,
        )
        lim = max(float(np.max(np.abs(res_scaled))), 1e-6) * 1.32
        ax_res.set_ylim(-lim, lim)
    else:
        ax_res.set_ylim(-1.0, 1.0)

    k_lo, k_hi = k_limits
    guide_handles: list[Any] = [theory_line, sim_line]
    for ax in (ax_main, ax_res):
        ax.set_xlim(k_lo, k_hi)
        if k_lo <= 1.0 <= k_hi:
            h_circ = ax.axvline(
                1.0,
                color="#0072B2",
                linestyle=":",
                linewidth=1.4 if poster else 1.0,
                alpha=0.75,
                zorder=2,
                label=r"$k = 1$ (orbit lingkaran)" if ax is ax_main else "_nolegend_",
            )
            if ax is ax_main:
                guide_handles.append(h_circ)
        sqrt2 = math.sqrt(2.0)
        if k_lo <= sqrt2 <= k_hi:
            h_esc = ax.axvline(
                sqrt2,
                color="#D55E00",
                linestyle="--",
                linewidth=1.4 if poster else 1.0,
                alpha=0.75,
                zorder=2,
                label=r"$k = \sqrt{2}$ (ambang lepas)" if ax is ax_main else "_nolegend_",
            )
            if ax is ax_main:
                guide_handles.append(h_esc)

    ax_main.tick_params(labelbottom=False)
    ax_main.set_title(title)
    ax_main.set_ylabel(y_label)

    res_prefix = "Res. (abs. k=1)" if residual_abs_note else "Res. rel."
    res_ylabel = f"{res_prefix}\n{scale_suffix}" if scale_suffix else res_prefix
    ax_res.set_ylabel(res_ylabel, fontsize=12.5 if poster else 8.8)
    ax_res.set_xlabel(r"Rasio kecepatan $k$ (tanpa dimensi)")
    ax_res.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax_res.yaxis.set_major_locator(MaxNLocator(nbins=3))

    return tuple(guide_handles)


@dataclass(frozen=True, slots=True)
class _F7PanelSpec:
    title: str
    y_label: str
    y_ana: npt.NDArray[np.float64]
    y_sim: npt.NDArray[np.float64]
    res: npt.NDArray[np.float64]
    zero_line: bool = False
    cap_top: bool = False
    min_cap: float = 0.0
    abs_note: bool = False


def plot_f7(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F7 (pengaruh v0 / sapuan k E3a beserta panel residual) dari F7.csv."""
    source_csv = Path(derived_dir) / "F7.csv"
    data = _load_f7_data(source_csv)

    spec = _scenario_spec(data.scenario)
    l_scale, l_unit = spec.length_scale, spec.length_unit
    t_scale, t_unit = spec.time_scale, spec.time_unit
    mj_scale = 1e6

    sim_style_base = _integrator_style(data.integrator)
    sim_style = IntegratorVisualStyle(
        color=sim_style_base.color,
        linestyle=sim_style_base.linestyle,
        marker=sim_style_base.marker,
        label=f"Simulasi ({sim_style_base.label}, N = {data.N})",
        zorder=sim_style_base.zorder,
    )

    k_ana = np.array([p.k for p in data.analytic_curve], dtype=np.float64)
    k_sim = np.array([p.k for p in data.sim_points], dtype=np.float64)
    all_ks = np.concatenate((k_ana, k_sim))
    k_min, k_max = float(np.min(all_ks)), float(np.max(all_ks))
    k_span = max(k_max - k_min, 0.2)
    k_limits = (k_min - 0.05 * k_span, k_max + 0.05 * k_span)

    def _opt_arr(vals: list[float | None], scale: float = 1.0) -> npt.NDArray[np.float64]:
        return np.array(
            [math.nan if v is None else (v / scale) for v in vals],
            dtype=np.float64,
        )

    r0_u = data.r0_m / l_scale
    panels: tuple[_F7PanelSpec, ...] = (
        _F7PanelSpec(
            title="Eksentrisitas $e$",
            y_label=r"$e$ (tanpa dimensi)",
            y_ana=np.array([p.e for p in data.analytic_curve], dtype=np.float64),
            y_sim=np.array([p.e_sim for p in data.sim_points], dtype=np.float64),
            res=np.array([p.e_res_metric for p in data.sim_points], dtype=np.float64),
            abs_note=any(p.e_uses_abs for p in data.sim_points),
        ),
        _F7PanelSpec(
            title="Kebalikan Setengah Sumbu Panjang $1/a$",
            y_label=rf"$1/a$ ({l_unit}$^{{-1}}$)",
            y_ana=np.array([p.inv_a * l_scale for p in data.analytic_curve], dtype=np.float64),
            y_sim=np.array([p.inv_a_sim * l_scale for p in data.sim_points], dtype=np.float64),
            res=np.array([p.inv_a_rel for p in data.sim_points], dtype=np.float64),
            zero_line=True,
        ),
        _F7PanelSpec(
            title="Jarak Perisentrum $r_p$",
            y_label=rf"Perisentrum $r_p$ ({l_unit})",
            y_ana=np.array([p.rp / l_scale for p in data.analytic_curve], dtype=np.float64),
            y_sim=np.array([p.rp_sim / l_scale for p in data.sim_points], dtype=np.float64),
            res=np.array([p.rp_rel for p in data.sim_points], dtype=np.float64),
        ),
        _F7PanelSpec(
            title="Jarak Aposentrum $r_a$ (Orbit Terikat)",
            y_label=rf"Aposentrum $r_a$ ({l_unit})",
            y_ana=_opt_arr([p.ra for p in data.analytic_curve], l_scale),
            y_sim=_opt_arr([p.ra_sim for p in data.sim_points], l_scale),
            res=_opt_arr([p.ra_rel for p in data.sim_points]),
            cap_top=True,
            min_cap=1.5 * r0_u,
        ),
        _F7PanelSpec(
            title=r"Periode Orbit $T_\mathrm{orbit}$ (Orbit Terikat)",
            y_label=rf"Periode $T_\mathrm{{orbit}}$ ({t_unit})",
            y_ana=_opt_arr([p.T for p in data.analytic_curve], t_scale),
            y_sim=_opt_arr([p.T_sim for p in data.sim_points], t_scale),
            res=_opt_arr([p.T_rel for p in data.sim_points]),
            cap_top=True,
        ),
        _F7PanelSpec(
            title=r"Energi Mekanik Spesifik $\varepsilon$",
            y_label=r"Energi $\varepsilon$ (MJ/kg)",
            y_ana=np.array([p.eps / mj_scale for p in data.analytic_curve], dtype=np.float64),
            y_sim=np.array([p.eps_sim / mj_scale for p in data.sim_points], dtype=np.float64),
            res=np.array([p.eps_rel for p in data.sim_points], dtype=np.float64),
            zero_line=True,
        ),
    )

    figsize = (18.6, 12.6) if poster else (14.4, 9.6)
    with _figure_context(figsize, poster=poster) as fig:
        outer = fig.add_gridspec(2, 3)
        legend_handles: tuple[Any, ...] = ()
        for idx, cfg in enumerate(panels):
            inner = outer[idx // 3, idx % 3].subgridspec(2, 1, height_ratios=[2.2, 1.05])
            ax_main = fig.add_subplot(inner[0, 0])
            ax_res = fig.add_subplot(inner[1, 0], sharex=ax_main)
            handles = _plot_f7_quantity_pair(
                ax_main,
                ax_res,
                title=cfg.title,
                y_label=cfg.y_label,
                k_ana=k_ana,
                y_ana=cfg.y_ana,
                k_sim=k_sim,
                y_sim=cfg.y_sim,
                residuals=cfg.res,
                k_limits=k_limits,
                sim_style=sim_style,
                poster=poster,
                zero_line=cfg.zero_line,
                cap_top_from_sim=cfg.cap_top,
                min_cap_top=cfg.min_cap,
                residual_abs_note=cfg.abs_note,
            )
            if idx == 0:
                legend_handles = handles

        fig.suptitle(
            f"Pengaruh Rasio Kecepatan $k$ terhadap Elemen dan Besaran Orbit "
            f"({spec.title}, {sim_style_base.label}, N = {data.N})"
        )
        if legend_handles:
            fig.legend(
                handles=list(legend_handles),
                loc="outside lower center",
                ncol=len(legend_handles),
                frameon=True,
                framealpha=0.92,
            )
        return _finalize_figure(
            fig,
            figure_id="F7",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


@dataclass(frozen=True, slots=True)
class _F8SearchRow:
    sub_experiment: str
    kind: str
    scenario: str
    integrator: str
    N: int
    r_max_factor: float
    k_true: float
    k_analytic: float
    k_num: float
    criteria_bias: float
    abs_criteria_bias: float
    numerical_error: float
    abs_numerical_error: float
    total_error: float
    abs_total_error: float
    u_richardson: float | None


@dataclass(frozen=True, slots=True)
class _F8CurveRow:
    sub_experiment: str
    r_max_factor: float
    k_true: float
    k_analytic: float


@dataclass(frozen=True, slots=True)
class _F8Data:
    scenario: str
    integrator: str
    searches_by_sub: dict[str, list[_F8SearchRow]]
    curves_by_sub: dict[str, list[_F8CurveRow]]


_F8_REQUIRED_COLUMNS: tuple[str, ...] = (
    "row_type",
    "sub_experiment",
    "kind",
    "scenario",
    "integrator",
    "N",
    "r_max_factor",
    "k_true",
    "k_analytic",
    "k_num",
    "criteria_bias",
    "abs_criteria_bias",
    "numerical_error",
    "abs_numerical_error",
    "total_error",
    "abs_total_error",
    "u_richardson",
)


def _load_f8_data(csv_path: Path) -> _F8Data:
    rows = _read_derived_rows(csv_path, required_columns=_F8_REQUIRED_COLUMNS)
    searches_by_sub: dict[str, list[_F8SearchRow]] = {}
    curves_by_sub: dict[str, list[_F8CurveRow]] = {}
    scenario = ""
    integrator = ""

    for row in rows:
        rt = row["row_type"].strip()
        sub = row["sub_experiment"].strip()
        if not sub:
            raise ValueError(f"Baris pada {csv_path} kehilangan 'sub_experiment'.")
        row_scen = row["scenario"].strip()
        if row_scen and not scenario:
            scenario = row_scen

        if rt == "search":
            row_int = row["integrator"].strip() or "verlet"
            if not integrator:
                integrator = row_int
            searches_by_sub.setdefault(sub, []).append(
                _F8SearchRow(
                    sub_experiment=sub,
                    kind=row["kind"].strip(),
                    scenario=row_scen or scenario,
                    integrator=row_int,
                    N=_req_int(row.get("N"), "N", csv_path),
                    r_max_factor=_req_float(row.get("r_max_factor"), "r_max_factor", csv_path),
                    k_true=_req_float(row.get("k_true"), "k_true", csv_path),
                    k_analytic=_req_float(row.get("k_analytic"), "k_analytic", csv_path),
                    k_num=_req_float(row.get("k_num"), "k_num", csv_path),
                    criteria_bias=_req_float(row.get("criteria_bias"), "criteria_bias", csv_path),
                    abs_criteria_bias=_req_float(
                        row.get("abs_criteria_bias"), "abs_criteria_bias", csv_path
                    ),
                    numerical_error=_req_float(
                        row.get("numerical_error"), "numerical_error", csv_path
                    ),
                    abs_numerical_error=_req_float(
                        row.get("abs_numerical_error"), "abs_numerical_error", csv_path
                    ),
                    total_error=_req_float(row.get("total_error"), "total_error", csv_path),
                    abs_total_error=_req_float(
                        row.get("abs_total_error"), "abs_total_error", csv_path
                    ),
                    u_richardson=_opt_float(row.get("u_richardson")),
                )
            )
        elif rt == "analytic_curve":
            curves_by_sub.setdefault(sub, []).append(
                _F8CurveRow(
                    sub_experiment=sub,
                    r_max_factor=_req_float(row.get("r_max_factor"), "r_max_factor", csv_path),
                    k_true=_req_float(row.get("k_true"), "k_true", csv_path),
                    k_analytic=_req_float(row.get("k_analytic"), "k_analytic", csv_path),
                )
            )
        else:
            raise ValueError(f"Nilai row_type tidak dikenal pada {csv_path}: {rt!r}.")

    if not searches_by_sub:
        raise ValueError(f"Berkas {csv_path} tidak memuat baris 'search'.")

    for items in searches_by_sub.values():
        items.sort(key=lambda r: (r.r_max_factor, r.N))
    for curve_items in curves_by_sub.values():
        curve_items.sort(key=lambda c: c.r_max_factor)

    return _F8Data(
        scenario=scenario or "sun_earth",
        integrator=integrator or "verlet",
        searches_by_sub=searches_by_sub,
        curves_by_sub=curves_by_sub,
    )


def _plot_f8_convergence_panel(
    ax: Axes,
    rows: list[_F8SearchRow],
    *,
    is_escape: bool,
    poster: bool,
) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")

    style = _integrator_style(rows[0].integrator)
    ns = np.array([r.N for r in rows], dtype=np.float64)
    errs = np.maximum(
        np.array([r.abs_numerical_error for r in rows], dtype=np.float64),
        LOG_DISPLAY_FLOOR,
    )

    err_label = (
        rf"$|k^*_\mathrm{{num}} - k^*_\mathrm{{ana}}|$ ({style.label})"
        if is_escape
        else rf"$|k_\mathrm{{lingkar}} - 1|$ ({style.label})"
    )
    ax.plot(
        ns,
        errs,
        color=style.color,
        marker=style.marker,
        markersize=8.0 if poster else 5.8,
        markeredgecolor="#222222",
        markeredgewidth=0.65,
        linestyle="-",
        linewidth=2.2 if poster else 1.5,
        zorder=5,
        label=err_label,
    )

    rich_pts = [
        (r.N, r.u_richardson)
        for r in rows
        if r.u_richardson is not None and r.u_richardson > 0.0
    ]
    y_candidates: list[npt.NDArray[np.float64]] = [errs, np.array([1e-4], dtype=np.float64)]
    if rich_pts:
        r_ns = np.array([pt[0] for pt in rich_pts], dtype=np.float64)
        r_us = np.maximum(np.array([pt[1] for pt in rich_pts], dtype=np.float64), LOG_DISPLAY_FLOOR)
        y_candidates.append(r_us)
        ax.plot(
            r_ns,
            r_us,
            color="#56B4E9",
            marker="d",
            markersize=6.8 if poster else 4.8,
            markeredgecolor="#222222",
            markeredgewidth=0.55,
            linestyle=":",
            linewidth=1.8 if poster else 1.3,
            zorder=4,
            label=r"Ketidakpastian $u_\mathrm{Richardson}$",
        )

    ax.axhline(
        1e-4,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=1.6 if poster else 1.1,
        zorder=3,
        label=r"Kriteria $10^{-4}$",
    )

    if is_escape:
        abs_bias = max(rows[0].abs_criteria_bias, LOG_DISPLAY_FLOOR)
        y_candidates.append(np.array([abs_bias], dtype=np.float64))
        ax.axhline(
            abs_bias,
            color="#E69F00",
            linestyle=":",
            linewidth=2.0 if poster else 1.4,
            zorder=3,
            label=f"|Bias kriteria| = {_fmt_sci_comma(abs_bias, 2)}",
        )

    unique_ns = sorted({r.N for r in rows})
    ax.xaxis.set_major_locator(FixedLocator(unique_ns))
    ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in unique_ns]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    if len(unique_ns) == 1:
        ax.set_xlim(unique_ns[0] * 0.7, unique_ns[0] * 1.4)
    else:
        ax.set_xlim(unique_ns[0] * 0.80, unique_ns[-1] * 1.25)

    all_y = np.concatenate(y_candidates)
    y_min = max(LOG_DISPLAY_FLOOR * 0.5, float(np.min(all_y)) * 0.35)
    y_max = float(np.max(all_y)) * ((70.0 if poster else 40.0) if is_escape else 8.0)
    if y_max <= y_min:
        y_max = y_min * 10.0
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel(r"Langkah per periode $N$")
    if is_escape:
        rmf_text = _fmt_comma(rows[0].r_max_factor, "g")
        ax.set_ylabel(r"$|k^*_\mathrm{num} - k^*_\mathrm{ana}|$ (tanpa dimensi)")
        ax.set_title(rf"Ambang Lepas Terukur vs $N$ (E3b-2, $r_\mathrm{{maks}} = {rmf_text}\,r_0$)")
    else:
        ax.set_ylabel(r"$|k_\mathrm{lingkar} - 1|$ (tanpa dimensi)")
        ax.set_title("Pencarian Orbit Lingkaran vs $N$ (E3b-1)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)


def _plot_f8_rmax_panel(
    ax: Axes,
    rows: list[_F8SearchRow],
    curve_rows: list[_F8CurveRow],
    *,
    poster: bool,
) -> None:
    ax.set_xscale("log")

    style = _integrator_style(rows[0].integrator)
    k_true = rows[0].k_true
    search_rmf = np.array([r.r_max_factor for r in rows], dtype=np.float64)
    search_knum = np.array([r.k_num for r in rows], dtype=np.float64)

    if curve_rows:
        curve_rmf = np.array([c.r_max_factor for c in curve_rows], dtype=np.float64)
        curve_kana = np.array([c.k_analytic for c in curve_rows], dtype=np.float64)
    else:
        curve_rmf = search_rmf
        curve_kana = np.array([r.k_analytic for r in rows], dtype=np.float64)

    ax.axhline(
        k_true,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=1.8 if poster else 1.2,
        zorder=3,
        label=r"Ambang lepas $\sqrt{2}$",
    )
    ax.plot(
        curve_rmf,
        curve_kana,
        color="#0072B2",
        linestyle="-",
        linewidth=2.2 if poster else 1.5,
        zorder=4,
        label=r"Kurva analitik $k^*_\mathrm{ana}(r_\mathrm{maks})$",
    )
    ax.fill_between(
        curve_rmf,
        curve_kana,
        k_true,
        color="#E69F00",
        alpha=0.20,
        zorder=2,
        label=r"Bias kriteria ($k^*_\mathrm{ana} - \sqrt{2}$)",
    )
    ax.plot(
        search_rmf,
        search_knum,
        color=style.color,
        marker=style.marker,
        markersize=8.2 if poster else 6.0,
        markeredgecolor="#222222",
        markeredgewidth=0.7,
        linestyle="None",
        zorder=6,
        label=rf"$k^*_\mathrm{{num}}$ ({style.label}, $N = {rows[0].N}$)",
    )

    x0_rmf = float(search_rmf[0])
    y0_ana = float(rows[0].k_analytic)
    if abs(k_true - y0_ana) > 1e-9:
        ax.annotate(
            "",
            xy=(x0_rmf, k_true),
            xytext=(x0_rmf, y0_ana),
            arrowprops={"arrowstyle": "<->", "color": "#9A5B00", "lw": 1.6 if poster else 1.1},
            zorder=7,
        )
        ax.text(
            x0_rmf * 1.08,
            0.32 * y0_ana + 0.68 * k_true,
            "Bias kriteria",
            ha="left",
            va="center",
            fontsize=10.5 if poster else 8.2,
            fontweight="bold",
            color="#9A5B00",
            zorder=7,
        )

    ref_row = next((r for r in rows if math.isclose(r.r_max_factor, 50.0)), rows[len(rows) // 2])
    box_text = (
        rf"Pada $r_\mathrm{{maks}} = {_fmt_comma(ref_row.r_max_factor, 'g')}\,r_0$:"
        "\n"
        f"• |Bias kriteria| = {_fmt_sci_comma(ref_row.abs_criteria_bias, 2)}\n"
        f"• |Galat numerik| = {_fmt_sci_comma(ref_row.abs_numerical_error, 2)}\n"
        f"• |Galat total| = {_fmt_sci_comma(ref_row.abs_total_error, 2)}"
    )
    ax.text(
        0.97,
        0.04,
        box_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.2 if poster else 7.9,
        color="#1E1E1E",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#888888",
            "alpha": 0.94,
        },
        zorder=8,
    )

    unique_rmfs = sorted({float(r.r_max_factor) for r in rows})
    ax.xaxis.set_major_locator(FixedLocator(unique_rmfs))
    ax.xaxis.set_major_formatter(FixedFormatter([_fmt_comma(v, "g") for v in unique_rmfs]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    if len(unique_rmfs) == 1:
        ax.set_xlim(unique_rmfs[0] * 0.7, unique_rmfs[0] * 1.5)
    else:
        ax.set_xlim(unique_rmfs[0] * 0.80, unique_rmfs[-1] * 1.25)

    y_lo = min(float(np.min(curve_kana)), float(np.min(search_knum)))
    y_hi = max(k_true, float(np.max(search_knum)))
    y_span = max(y_hi - y_lo, 0.02)
    ax.set_ylim(y_lo - 0.28 * y_span, y_hi + 0.16 * y_span)

    ax.set_xlabel(r"Jarak batas lepas $r_\mathrm{maks} / r_0$ (tanpa dimensi)")
    ax.set_ylabel(r"Ambang lepas terukur $k^*$ (tanpa dimensi)")
    ax.set_title("Bias Kriteria vs Galat Numerik (E3b-3)")
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.29),
        fontsize=10.8 if poster else 8.2,
        frameon=True,
        framealpha=0.92,
    )


def plot_f8(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F8 (pencarian k_lingkar dan ambang lepas terukur E3b) dari F8.csv."""
    source_csv = Path(derived_dir) / "F8.csv"
    data = _load_f8_data(source_csv)

    preferred_order = ("e3b_1", "e3b_2", "e3b_3")
    present_subs = [s for s in preferred_order if s in data.searches_by_sub]
    for extra in sorted(data.searches_by_sub):
        if extra not in present_subs:
            present_subs.append(extra)

    n_panels = len(present_subs)
    if n_panels == 1:
        figsize = (8.6, 6.4) if poster else (6.6, 4.8)
    elif n_panels == 2:
        figsize = (13.2, 6.4) if poster else (10.2, 4.8)
    else:
        figsize = (18.6, 6.6) if poster else (14.4, 5.0)

    spec = _scenario_spec(data.scenario)
    integ_label = _integrator_style(data.integrator).label

    with _figure_context(figsize, poster=poster) as fig:
        for idx, sub in enumerate(present_subs, start=1):
            ax = fig.add_subplot(1, n_panels, idx)
            sub_rows = data.searches_by_sub[sub]
            if sub == "e3b_3" or len({r.r_max_factor for r in sub_rows}) > 1:
                _plot_f8_rmax_panel(
                    ax,
                    sub_rows,
                    data.curves_by_sub.get(sub, []),
                    poster=poster,
                )
            else:
                _plot_f8_convergence_panel(
                    ax,
                    sub_rows,
                    is_escape=(sub_rows[0].kind == "escape_threshold"),
                    poster=poster,
                )

        fig.suptitle(
            f"Pencarian Kondisi Awal Numerik: Orbit Lingkaran dan Ambang Lepas Terukur "
            f"({spec.title}, {integ_label})"
        )
        return _finalize_figure(
            fig,
            figure_id="F8",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


@dataclass(frozen=True, slots=True)
class _F9Point:
    N: int
    dt_s: float
    termination_reason: str
    e_glob: float
    included_in_fit: bool
    exclusion_reason: str


@dataclass(frozen=True, slots=True)
class _F9IntegratorSeries:
    integrator: str
    expected_order: int
    fit_status: str
    n_points_total: int
    n_points_used: int
    p_observed: float | None
    sigma_p: float | None
    fit_intercept: float | None
    points: list[_F9Point]


@dataclass(frozen=True, slots=True)
class _F9ExperimentData:
    experiment: str
    orbit_type: str
    scenario: str
    k: float
    integrators: list[_F9IntegratorSeries]


_F9_REQUIRED_COLUMNS: tuple[str, ...] = (
    "experiment",
    "orbit_type",
    "run_id",
    "scenario",
    "k",
    "integrator",
    "expected_order",
    "N",
    "dt_s",
    "termination_reason",
    "e_glob",
    "included_in_fit",
    "exclusion_reason",
    "fit_status",
    "n_points_total",
    "n_points_used",
    "p_observed",
    "sigma_p",
    "fit_intercept",
)


def _load_f9_data(csv_path: Path) -> list[_F9ExperimentData]:
    rows = _read_derived_rows(csv_path, required_columns=_F9_REQUIRED_COLUMNS)
    by_exp: dict[str, dict[str, list[dict[str, str]]]] = {}
    for row in rows:
        exp_id = row["experiment"].strip().lower()
        integ = row["integrator"].strip()
        if not exp_id or not integ:
            raise ValueError(f"Baris pada {csv_path} kehilangan 'experiment' atau 'integrator'.")
        by_exp.setdefault(exp_id, {}).setdefault(integ, []).append(row)

    preferred = ("e3c", "e3d")
    ordered_exps = [e for e in preferred if e in by_exp]
    for extra in sorted(by_exp):
        if extra not in ordered_exps:
            ordered_exps.append(extra)

    out: list[_F9ExperimentData] = []
    for exp_id in ordered_exps:
        integ_map = by_exp[exp_id]
        ordered_integs = sorted(
            integ_map.keys(),
            key=lambda name: (_integrator_sort_key(name), name),
        )
        series_list: list[_F9IntegratorSeries] = []
        first_exp_row: dict[str, str] | None = None

        for integ in ordered_integs:
            grp = sorted(
                integ_map[integ],
                key=lambda r: _req_float(r.get("dt_s"), "dt_s", csv_path),
            )
            first = grp[0]
            if first_exp_row is None:
                first_exp_row = first
            pts = [
                _F9Point(
                    N=_req_int(r.get("N"), "N", csv_path),
                    dt_s=_req_float(r.get("dt_s"), "dt_s", csv_path),
                    termination_reason=r["termination_reason"].strip(),
                    e_glob=_req_float(r.get("e_glob"), "e_glob", csv_path),
                    included_in_fit=_opt_bool(r.get("included_in_fit")) is True,
                    exclusion_reason=r["exclusion_reason"].strip(),
                )
                for r in grp
            ]
            series_list.append(
                _F9IntegratorSeries(
                    integrator=integ,
                    expected_order=_req_int(first.get("expected_order"), "expected_order", csv_path),
                    fit_status=first["fit_status"].strip(),
                    n_points_total=_req_int(first.get("n_points_total"), "n_points_total", csv_path),
                    n_points_used=_req_int(first.get("n_points_used"), "n_points_used", csv_path),
                    p_observed=_opt_float(first.get("p_observed")),
                    sigma_p=_opt_float(first.get("sigma_p")),
                    fit_intercept=_opt_float(first.get("fit_intercept")),
                    points=pts,
                )
            )

        assert first_exp_row is not None
        out.append(
            _F9ExperimentData(
                experiment=exp_id,
                orbit_type=first_exp_row["orbit_type"].strip(),
                scenario=first_exp_row["scenario"].strip(),
                k=_req_float(first_exp_row.get("k"), "k", csv_path),
                integrators=series_list,
            )
        )
    return out


def _plot_f9_panel(
    ax: Axes,
    exp_data: _F9ExperimentData,
    *,
    poster: bool,
) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")

    spec = _scenario_spec(exp_data.scenario)
    t_scale, t_unit = spec.time_scale, spec.time_unit

    all_dts = [pt.dt_s / t_scale for s in exp_data.integrators for pt in s.points]
    all_errs = [max(pt.e_glob, LOG_DISPLAY_FLOOR) for s in exp_data.integrators for pt in s.points]
    x_min, x_max = min(all_dts), max(all_dts)
    y_min = min(min(all_errs), 1e-11)
    y_max = max(max(all_errs), 1e-1)

    x_lim_lo = x_min * 0.65 if x_max > x_min else x_min * 0.5
    x_lim_hi = x_max * 2.25 if x_max > x_min else x_max * 2.0
    y_lim_lo = max(LOG_DISPLAY_FLOOR * 0.3, y_min * 0.12)
    y_lim_hi = max(y_max * (5000.0 if poster else 1800.0), 1000.0)

    ax.axhspan(1e-1, y_lim_hi, color="#888888", alpha=0.07, zorder=1)
    ax.axhspan(y_lim_lo, 1e-11, color="#888888", alpha=0.07, zorder=1)
    ax.axhline(1e-1, color="#666666", linestyle=":", linewidth=1.3 if poster else 0.9, zorder=2)
    ax.axhline(1e-11, color="#666666", linestyle=":", linewidth=1.3 if poster else 0.9, zorder=2)

    ax.text(
        0.98,
        max(y_max * 2.1, 0.18),
        r"Non-asimtotik ($> 10^{-1}$)",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=9.6 if poster else 7.6,
        color="#555555",
        zorder=3,
    )
    ax.text(
        0.98,
        6.5e-12,
        r"Lantai round-off ($< 10^{-11}$)",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=9.6 if poster else 7.6,
        color="#555555",
        zorder=3,
    )

    has_non_asym = False
    has_roundoff = False

    for idx, series in enumerate(exp_data.integrators):
        style = _integrator_style(series.integrator, idx)
        all_x = np.array([pt.dt_s / t_scale for pt in series.points], dtype=np.float64)
        all_y = np.array(
            [max(pt.e_glob, LOG_DISPLAY_FLOOR) for pt in series.points],
            dtype=np.float64,
        )
        ax.plot(
            all_x,
            all_y,
            color=style.color,
            linestyle=":",
            linewidth=1.1 if poster else 0.8,
            alpha=0.35,
            zorder=style.zorder - 1,
            label="_nolegend_",
        )

        included = [pt for pt in series.points if pt.included_in_fit]
        excl_non_asym = [
            pt
            for pt in series.points
            if not pt.included_in_fit and pt.exclusion_reason != "round_off_floor"
        ]
        excl_roundoff = [
            pt
            for pt in series.points
            if not pt.included_in_fit and pt.exclusion_reason == "round_off_floor"
        ]

        if (
            series.fit_status == "ok"
            and series.p_observed is not None
            and series.sigma_p is not None
        ):
            p_str = _fmt_pm_adaptive(series.p_observed, series.sigma_p, min_decimals=2)
            leg_label = f"{style.label} (p = {p_str})"
        else:
            leg_label = (
                f"{style.label} (p: tidak cukup, {series.n_points_used}/{series.n_points_total})"
            )

        has_fit_line = (
            series.fit_status == "ok"
            and series.p_observed is not None
            and series.fit_intercept is not None
            and len(included) >= 2
        )
        if has_fit_line:
            assert series.p_observed is not None
            assert series.fit_intercept is not None
            dt_fit = np.array([included[0].dt_s, included[-1].dt_s], dtype=np.float64)
            e_fit = np.power(10.0, series.p_observed * np.log10(dt_fit) + series.fit_intercept)
            ax.plot(
                dt_fit / t_scale,
                e_fit,
                color=style.color,
                linestyle=style.linestyle,
                linewidth=2.3 if poster else 1.5,
                zorder=style.zorder,
                label=leg_label,
            )

        if included:
            inc_x = np.array([pt.dt_s / t_scale for pt in included], dtype=np.float64)
            inc_y = np.array(
                [max(pt.e_glob, LOG_DISPLAY_FLOOR) for pt in included],
                dtype=np.float64,
            )
            ax.plot(
                inc_x,
                inc_y,
                color=style.color,
                marker=style.marker,
                markersize=7.6 if poster else 5.5,
                markeredgecolor="#222222",
                markeredgewidth=0.65,
                linestyle="None",
                zorder=style.zorder + 1,
                label="_nolegend_" if has_fit_line else leg_label,
            )
        elif not has_fit_line:
            ax.plot(
                [],
                [],
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                markersize=7.6 if poster else 5.5,
                label=leg_label,
            )

        if excl_non_asym:
            has_non_asym = True
            ex_x = np.array([pt.dt_s / t_scale for pt in excl_non_asym], dtype=np.float64)
            ex_y = np.array(
                [max(pt.e_glob, LOG_DISPLAY_FLOOR) for pt in excl_non_asym],
                dtype=np.float64,
            )
            ax.plot(
                ex_x,
                ex_y,
                marker=style.marker,
                markersize=7.6 if poster else 5.5,
                markerfacecolor="white",
                markeredgecolor=style.color,
                markeredgewidth=1.8 if poster else 1.3,
                linestyle="None",
                zorder=style.zorder + 1,
                label="_nolegend_",
            )

        if excl_roundoff:
            has_roundoff = True
            ro_x = np.array([pt.dt_s / t_scale for pt in excl_roundoff], dtype=np.float64)
            ro_y = np.array(
                [max(pt.e_glob, LOG_DISPLAY_FLOOR) for pt in excl_roundoff],
                dtype=np.float64,
            )
            ax.plot(
                ro_x,
                ro_y,
                marker="x",
                markersize=8.2 if poster else 6.0,
                color=style.color,
                markeredgewidth=2.0 if poster else 1.4,
                linestyle="None",
                zorder=style.zorder + 1,
                label="_nolegend_",
            )

    # Tiga segmen acuan kemiringan tepat 1, 2, dan 4 di area kanan-bawah yang lengang
    ratio = min(2.4, max(1.5, (x_max / x_min) ** 0.26)) if x_max > x_min else 2.0
    x_ref_hi = x_max * 0.92
    x_ref_lo = x_ref_hi / ratio
    slope_specs: tuple[tuple[int, float], ...] = (
        (4, 2.5e-11),
        (2, 1.5e-9),
        (1, 1.5e-8),
    )
    for order, y0_ref in slope_specs:
        y1_ref = y0_ref * (ratio**order)
        ax.plot(
            [x_ref_lo, x_ref_hi],
            [y0_ref, y1_ref],
            color="#555555",
            linestyle="--",
            linewidth=1.5 if poster else 1.0,
            alpha=0.85,
            zorder=2,
            label="_nolegend_",
        )
        ax.text(
            x_ref_hi * 1.05,
            y1_ref,
            rf"$\propto \Delta t^{{{order}}}$",
            ha="left",
            va="center",
            fontsize=10.2 if poster else 8.0,
            color="#444444",
            zorder=3,
        )

    ax.set_xlim(x_lim_lo, x_lim_hi)
    ax.set_ylim(y_lim_lo, y_lim_hi)
    ax.set_xlabel(rf"Langkah waktu $\Delta t$ ({t_unit})")
    ax.set_ylabel(r"Galat global $e_\mathrm{glob} = \|\mathbf{r}_\mathrm{num} - \mathbf{r}_\mathrm{ana}\| / |a|$ (tanpa dimensi)")

    orbit_desc = (
        "Orbit Elips"
        if exp_data.orbit_type == "elliptic"
        else "Lintasan Hiperbola"
        if exp_data.orbit_type == "hyperbolic"
        else exp_data.orbit_type
    )
    ax.set_title(
        f"{exp_data.experiment.upper()}: Konvergensi {orbit_desc} (k = {_fmt_comma(exp_data.k, '.4g')})"
    )

    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            color="#555555",
            linestyle="--",
            linewidth=1.5 if poster else 1.0,
            label="Acuan kemiringan 1, 2, 4",
        )
    )
    labels.append("Acuan kemiringan 1, 2, 4")
    if has_non_asym:
        handles.append(
            Line2D(
                [],
                [],
                color="#444444",
                marker="o",
                markerfacecolor="white",
                markeredgecolor="#444444",
                markeredgewidth=1.5,
                linestyle="None",
                markersize=7.0 if poster else 5.2,
                label="Dikecualikan (non-asimtotik / henti dini)",
            )
        )
        labels.append("Dikecualikan (non-asimtotik / henti dini)")
    if has_roundoff:
        handles.append(
            Line2D(
                [],
                [],
                color="#444444",
                marker="x",
                markeredgewidth=1.7,
                linestyle="None",
                markersize=7.2 if poster else 5.5,
                label="Dikecualikan (lantai round-off)",
            )
        )
        labels.append("Dikecualikan (lantai round-off)")

    ax.legend(
        handles=handles,
        labels=labels,
        loc="upper left",
        fontsize=10.2 if poster else 7.6,
        frameon=True,
        framealpha=0.92,
        borderpad=0.35,
        labelspacing=0.32,
    )


def plot_f9(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F9 (uji konvergensi Δt E3c & E3d pada skala log-log) dari F9.csv."""
    source_csv = Path(derived_dir) / "F9.csv"
    experiments = _load_f9_data(source_csv)

    n_panels = len(experiments)
    if n_panels == 1:
        figsize = (9.0, 7.2) if poster else (6.8, 5.4)
    else:
        figsize = (16.4, 7.6) if poster else (12.8, 5.7)

    spec = _scenario_spec(experiments[0].scenario)
    with _figure_context(figsize, poster=poster) as fig:
        for idx, exp_data in enumerate(experiments, start=1):
            ax = fig.add_subplot(1, n_panels, idx)
            _plot_f9_panel(ax, exp_data, poster=poster)

        fig.suptitle(f"Uji Konvergensi Langkah Waktu Δt ({spec.title})")
        return _finalize_figure(
            fig,
            figure_id="F9",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


@dataclass(frozen=True, slots=True)
class _F10RunData:
    run_id: str
    scenario: str
    k: float
    integrator: str
    N: int
    termination_reason: str
    T_orbit_s: float | None
    t_stop_s: float
    annotation: str
    t_s: npt.NDArray[np.float64]
    t_orbits: npt.NDArray[np.float64] | None
    pos_err_over_a: npt.NDArray[np.float64]


_F10_REQUIRED_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "k",
    "integrator",
    "N",
    "termination_reason",
    "T_orbit_s",
    "t_stop_s",
    "annotation",
    "t_s",
    "t_orbits",
    "pos_err_over_a",
)


def _load_f10_runs(csv_path: Path) -> list[_F10RunData]:
    rows = _read_derived_rows(csv_path, required_columns=_F10_REQUIRED_COLUMNS)
    grouped = _group_rows_by_run_id(rows, csv_path)

    runs: list[_F10RunData] = []
    for rid, grp in grouped.items():
        first = grp[0]
        runs.append(
            _F10RunData(
                run_id=rid,
                scenario=first["scenario"].strip(),
                k=_req_float(first.get("k"), "k", csv_path),
                integrator=first["integrator"].strip(),
                N=_req_int(first.get("N"), "N", csv_path),
                termination_reason=first["termination_reason"].strip(),
                T_orbit_s=_opt_float(first.get("T_orbit_s")),
                t_stop_s=_req_float(first.get("t_stop_s"), "t_stop_s", csv_path),
                annotation=first.get("annotation", "").strip(),
                t_s=np.array(
                    [_req_float(r.get("t_s"), "t_s", csv_path) for r in grp], dtype=np.float64
                ),
                t_orbits=_parse_optional_series(grp, "t_orbits"),
                pos_err_over_a=np.array(
                    [_req_float(r.get("pos_err_over_a"), "pos_err_over_a", csv_path) for r in grp],
                    dtype=np.float64,
                ),
            )
        )

    runs.sort(key=lambda item: (_integrator_sort_key(item.integrator), item.run_id))
    return runs


def plot_f10(
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Bangun grafik F10 (pertumbuhan galat posisi vs waktu per integrator E2a) dari F10.csv."""
    source_csv = Path(derived_dir) / "F10.csv"
    runs = _load_f10_runs(source_csv)

    ref = runs[0]
    scenario = ref.scenario
    spec = _scenario_spec(scenario)
    t_scale, t_unit = spec.time_scale, spec.time_unit
    use_orbits = all(r.t_orbits is not None for r in runs) and (
        ref.T_orbit_s is not None and ref.T_orbit_s > 0.0
    )
    x_label = _orbit_time_x_label(ref.T_orbit_s if use_orbits else None, scenario)

    x_series_list: list[npt.NDArray[np.float64]] = []
    y_series_list: list[npt.NDArray[np.float64]] = []
    for run in runs:
        x_raw = run.t_orbits if (use_orbits and run.t_orbits is not None) else run.t_s / t_scale
        pos_mask = run.pos_err_over_a > 0.0
        if bool(np.any(pos_mask)):
            x_series_list.append(x_raw[pos_mask])
            y_series_list.append(np.maximum(run.pos_err_over_a[pos_mask], LOG_DISPLAY_FLOOR))
        else:
            x_series_list.append(x_raw)
            y_series_list.append(np.full_like(run.pos_err_over_a, LOG_DISPLAY_FLOOR))

    x_max = max(float(np.max(xs)) for xs in x_series_list)
    y_min = min(float(np.min(ys)) for ys in y_series_list)
    y_max = max(float(np.max(ys)) for ys in y_series_list)
    log_y_mid = 0.5 * (math.log10(y_min) + math.log10(y_max))

    figsize = (12.4, 6.8) if poster else (9.4, 5.2)
    with _figure_context(figsize, poster=poster) as fig:
        ax = fig.add_subplot(1, 1, 1)
        ax.set_yscale("log")

        for idx, (run, x_vals, y_vals) in enumerate(
            zip(runs, x_series_list, y_series_list, strict=True)
        ):
            style = _integrator_style(run.integrator, idx)
            ax.plot(
                x_vals,
                y_vals,
                color=style.color,
                linestyle=style.linestyle,
                zorder=style.zorder,
                label=style.label,
            )

            if run.termination_reason == "escaped" or run.annotation:
                x_last = float(x_vals[-1])
                y_last = float(y_vals[-1])
                ann_text = _escape_callout_text(
                    run.annotation,
                    x_last,
                    use_orbits=use_orbits,
                    time_unit=t_unit,
                )
                _annotate_early_escape(
                    ax,
                    x_last=x_last,
                    y_primary_last=y_last,
                    x_max=x_max,
                    log_y_mid=log_y_mid,
                    style=style,
                    ann_text=ann_text,
                    poster=poster,
                )

        if y_max >= 0.2:
            ax.axhline(
                1.0,
                color=REFERENCE_COLOR,
                linestyle=":",
                linewidth=1.5 if poster else 1.0,
                zorder=2,
                label=r"Skala orbit ($|\Delta\mathbf{r}|/|a| = 1$)",
            )

        y_bot = max(LOG_DISPLAY_FLOOR * 0.5, y_min * 0.35)
        y_top = max(y_max * 6.0, 2.0 if y_max >= 0.2 else y_min * 10.0)
        if y_top <= y_bot:
            y_top = y_bot * 10.0
        ax.set_ylim(y_bot, y_top)

        ax.set_xlabel(x_label)
        ax.set_ylabel(
            r"Galat posisi ternormalisasi $|\mathbf{r}_\mathrm{num}(t) - \mathbf{r}_\mathrm{ana}(t)| / |a|$ (tanpa dimensi)"
        )
        ax.set_title(
            f"Pertumbuhan Galat Posisi terhadap Waktu "
            f"({spec.title}, k = {_fmt_comma(ref.k)}, N = {ref.N})"
        )
        ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)

        return _finalize_figure(
            fig,
            figure_id="F10",
            source_csv=source_csv,
            figures_dir=figures_dir,
            poster=poster,
        )


_PLOTTERS: Mapping[str, _PlotterProtocol] = MappingProxyType(
    {
        "F1": plot_f1,
        "F2": plot_f2,
        "F3": plot_f3,
        "F4": plot_f4,
        "F5": plot_f5,
        "F6": plot_f6,
        "F7": plot_f7,
        "F8": plot_f8,
        "F9": plot_f9,
        "F10": plot_f10,
    }
)


def plot_figure(
    figure_id: str,
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> PlotResult:
    """Render satu grafik validasi berdasarkan ID-nya (mis. F1..F10) dari data turunan saja."""
    key = figure_id.strip().upper()
    if key in _PLOTTERS:
        plotter = _PLOTTERS[key]
        return plotter(
            derived_dir=derived_dir,
            figures_dir=figures_dir,
            poster=poster,
        )
    if key in PLANNED_FIGURES:
        raise ValueError(
            f"Grafik {key!r} belum diimplementasikan (tersedia saat ini: {', '.join(SUPPORTED_FIGURES)})."
        )
    available = ", ".join((*SUPPORTED_FIGURES, "all"))
    raise ValueError(f"ID grafik tidak dikenal: {figure_id!r}. Pilihan tersedia: {available}.")


def plot_figures(
    target: str,
    *,
    derived_dir: Path | str = DEFAULT_DERIVED_DIR,
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    poster: bool = False,
) -> list[PlotResult]:
    """Render satu grafik atau seluruh grafik yang data turunannya tersedia ('all')."""
    if target.strip().lower() == "all":
        derived_root = Path(derived_dir)
        results: list[PlotResult] = []
        for fig_id in SUPPORTED_FIGURES:
            csv_path = derived_root / f"{fig_id}.csv"
            if csv_path.is_file():
                results.append(
                    plot_figure(
                        fig_id,
                        derived_dir=derived_root,
                        figures_dir=figures_dir,
                        poster=poster,
                    )
                )
        if not results:
            raise FileNotFoundError(
                f"Tidak ada data turunan grafik yang tersedia di {derived_root}."
            )
        return results

    return [
        plot_figure(
            target,
            derived_dir=derived_dir,
            figures_dir=figures_dir,
            poster=poster,
        )
    ]


__all__ = [
    "COLLISION_MARKER_COLOR",
    "DAY_S",
    "DEFAULT_DERIVED_DIR",
    "DEFAULT_FIGURES_DIR",
    "EXPORT_DPI",
    "GALLERY_PALETTE",
    "INTEGRATOR_COLORS",
    "INTEGRATOR_ORDER",
    "INTEGRATOR_STYLES",
    "KM_M",
    "LOG_DISPLAY_FLOOR",
    "MINUTE_S",
    "PLANNED_FIGURES",
    "REFERENCE_COLOR",
    "SCENARIO_COLORS",
    "SCENARIO_MARKERS",
    "SUPPORTED_FIGURES",
    "IntegratorVisualStyle",
    "PlotResult",
    "get_matplotlib_rc",
    "plot_f1",
    "plot_f2",
    "plot_f3",
    "plot_f4",
    "plot_f5",
    "plot_f6",
    "plot_f7",
    "plot_f8",
    "plot_f9",
    "plot_f10",
    "plot_figure",
    "plot_figures",
]
