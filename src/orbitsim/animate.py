"""Mesin animasi klip orbit (MP4 via ffmpeg dengan cadangan GIF) dari data mentah."""

from __future__ import annotations

import math
import shutil
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import numpy as np
import numpy.typing as npt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from orbitsim.constants import AU
from orbitsim.integrators import IntegratorName
from orbitsim.io import RawRun, list_runs, read_run
from orbitsim.physics import specific_energy
from orbitsim.plotting import (
    GALLERY_PALETTE,
    INTEGRATOR_STYLES,
    _fmt_comma,
    _fmt_sci_comma,
    _format_k_label,
    get_matplotlib_rc,
)

DEFAULT_ANIMATIONS_DIR: Path = Path("animations")
DEFAULT_DATA_DIR: Path = Path("data")
DEFAULT_FRAMES: int = 300
DEFAULT_FPS: int = 30
ANIMATION_DPI: int = 100
YEAR_S: float = 365.25 * 86_400.0
CLIP_NAMES: tuple[str, ...] = ("gallery", "euler_vs_verlet")
GALLERY_K_VALUES: tuple[float, ...] = (0.7, 1.0, 1.2, math.sqrt(2.0), 1.6)
EULER_VS_VERLET_K: float = 1.2
EULER_VS_VERLET_N: int = 100
ANIMATION_FORMATS: tuple[str, ...] = ("auto", "mp4", "gif")


@dataclass(frozen=True, slots=True)
class OrbitTrack:
    """Satu lintasan benda uji yang dianimasikan (SI, float64)."""

    label: str
    color: str
    GM: float
    t: npt.NDArray[np.float64]
    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    vx: npt.NDArray[np.float64]
    vy: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class AnimationPanel:
    """Satu panel bidang orbit berisi benda pusat dan satu atau lebih lintasan."""

    title: str
    tracks: tuple[OrbitTrack, ...]
    half_extent_m: float


@dataclass(frozen=True, slots=True)
class AnimationResult:
    """Keluaran ekspor satu klip animasi."""

    clip: str
    path: Path
    format: Literal["mp4", "gif"]
    n_frames: int
    used_fallback: bool


def ffmpeg_available() -> bool:
    """Apakah ffmpeg dapat dipakai Matplotlib untuk menulis MP4."""
    path = str(mpl.rcParams["animation.ffmpeg_path"])
    return FFMpegWriter.isAvailable() and shutil.which(path) is not None


def _validate_frames(n_frames: int) -> int:
    if isinstance(n_frames, bool) or not isinstance(n_frames, int) or n_frames < 2:
        raise ValueError(f"Jumlah frame harus bilangan bulat >= 2, diterima {n_frames!r}.")
    return n_frames


def _sample_track(
    track: OrbitTrack, times: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], ...]:
    """Interpolasi linear keadaan pada waktu `times` (ditahan di titik akhir lintasan)."""
    return tuple(np.interp(times, track.t, arr) for arr in (track.x, track.y, track.vx, track.vy))


def _energy_text(eps: float) -> str:
    return rf"$\varepsilon$ = {_fmt_sci_comma(eps, 3)} J/kg"


def _init_panel_axes(ax: Axes, panel: AnimationPanel) -> None:
    ext = panel.half_extent_m / AU
    ax.set_xlim(-ext, ext)
    ax.set_ylim(-ext, ext)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_title(panel.title)
    ax.plot(
        0.0,
        0.0,
        marker="*",
        markersize=12,
        color="#E69F00",
        markeredgecolor="#222222",
        markeredgewidth=0.75,
        linestyle="None",
        zorder=8,
    )


def _resolve_format(fmt: str) -> tuple[Literal["mp4", "gif"], bool]:
    """Tentukan format akhir dan apakah itu hasil fallback dari MP4."""
    key = fmt.strip().lower()
    if key not in ANIMATION_FORMATS:
        raise ValueError(
            f"Format animasi tidak dikenal: {fmt!r}. Pilihan: {', '.join(ANIMATION_FORMATS)}."
        )
    if key == "gif":
        return "gif", False
    if ffmpeg_available():
        return "mp4", False
    return "gif", True


def animate_panels(
    panels: Sequence[AnimationPanel],
    output_path: Path | str,
    *,
    clip: str = "clip",
    suptitle: str | None = None,
    n_frames: int = DEFAULT_FRAMES,
    fps: int = DEFAULT_FPS,
    fmt: str = "auto",
) -> AnimationResult:
    """Animasikan panel orbit (titik bergerak, jejak, waktu, dan epsilon langsung) ke berkas.

    MP4 ditulis dengan ffmpeg (libx264, yuv420p) bila tersedia; jika tidak (atau bila
    ffmpeg gagal) otomatis jatuh ke GIF melalui Pillow.
    """
    if not panels:
        raise ValueError("Minimal satu panel animasi diperlukan.")
    frames = _validate_frames(n_frames)
    if fps < 1:
        raise ValueError(f"fps harus >= 1, diterima {fps!r}.")
    final_fmt, fallback = _resolve_format(fmt)

    t_max = max(float(trk.t[-1]) for pnl in panels for trk in pnl.tracks)
    times = np.linspace(0.0, t_max, frames)
    sampled = [[_sample_track(trk, times) for trk in pnl.tracks] for pnl in panels]
    energies = [
        [
            specific_energy(s[0], s[1], s[2], s[3], trk.GM)
            for s, trk in zip(samp, pnl.tracks, strict=True)
        ]
        for samp, pnl in zip(sampled, panels, strict=True)
    ]

    n_pan = len(panels)
    width = 5.0 * n_pan + 0.5
    with mpl.rc_context(get_matplotlib_rc(poster=False)):
        fig = Figure(figsize=(width, 5.6), dpi=ANIMATION_DPI, layout="constrained")
        FigureCanvasAgg(fig)
        if suptitle:
            fig.suptitle(suptitle)
        axes = fig.subplots(1, n_pan, squeeze=False)[0]
        trails = []
        dots = []
        eps_texts = []
        time_texts = []
        for ax, pnl in zip(axes, panels, strict=True):
            _init_panel_axes(ax, pnl)
            p_trails = []
            p_dots = []
            for trk in pnl.tracks:
                (trail,) = ax.plot([], [], color=trk.color, linewidth=1.4, label=trk.label)
                (dot,) = ax.plot(
                    [],
                    [],
                    marker="o",
                    markersize=7,
                    color=trk.color,
                    markeredgecolor="#222222",
                    markeredgewidth=0.6,
                    linestyle="None",
                    zorder=7,
                )
                p_trails.append(trail)
                p_dots.append(dot)
            trails.append(p_trails)
            dots.append(p_dots)
            time_texts.append(
                ax.text(0.03, 0.96, "", transform=ax.transAxes, va="top", fontsize=10.5)
            )
            eps_texts.append(
                ax.text(
                    0.03,
                    0.04,
                    "",
                    transform=ax.transAxes,
                    va="bottom",
                    fontsize=9.5,
                    linespacing=1.4,
                )
            )
            if len(pnl.tracks) > 1:
                ax.legend(loc="upper right", fontsize=8.5)

        def update(i: int) -> list[Artist]:
            artists: list[Artist] = []
            for p_idx, pnl in enumerate(panels):
                lines = []
                for t_idx, trk in enumerate(pnl.tracks):
                    sx, sy = sampled[p_idx][t_idx][0], sampled[p_idx][t_idx][1]
                    trails[p_idx][t_idx].set_data(sx[: i + 1] / AU, sy[: i + 1] / AU)
                    dots[p_idx][t_idx].set_data([sx[i] / AU], [sy[i] / AU])
                    eps = float(energies[p_idx][t_idx][i])
                    if len(pnl.tracks) == 1:
                        lines.append(_energy_text(eps))
                    else:
                        lines.append(f"{trk.label}: {_energy_text(eps)}")
                    artists += [trails[p_idx][t_idx], dots[p_idx][t_idx]]
                time_texts[p_idx].set_text(f"t = {_fmt_comma(times[i] / YEAR_S, '.2f')} tahun")
                eps_texts[p_idx].set_text("\n".join(lines))
                artists += [time_texts[p_idx], eps_texts[p_idx]]
            return artists

        anim = FuncAnimation(fig, update, frames=frames, interval=1000 // fps, blit=False)
        out = Path(output_path).with_suffix(f".{final_fmt}")
        out.parent.mkdir(parents=True, exist_ok=True)
        used_fallback = fallback
        if final_fmt == "mp4":
            try:
                writer = FFMpegWriter(
                    fps=fps,
                    codec="libx264",
                    extra_args=["-pix_fmt", "yuv420p"],
                )
                anim.save(out, writer=writer, dpi=ANIMATION_DPI)
            except Exception as exc:  # noqa: BLE001 - ffmpeg gagal: jatuh ke GIF
                warnings.warn(
                    f"Ekspor MP4 gagal ({exc!r}); memakai cadangan GIF.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                out.unlink(missing_ok=True)
                final_fmt = "gif"
                used_fallback = True
                out = out.with_suffix(".gif")
        if final_fmt == "gif":
            anim.save(out, writer=PillowWriter(fps=fps), dpi=ANIMATION_DPI)

    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"Ekspor animasi gagal: berkas {out} kosong atau tidak ada.")
    return AnimationResult(
        clip=clip, path=out, format=final_fmt, n_frames=frames, used_fallback=used_fallback
    )


def _track_from_run(run: RawRun, *, label: str, color: str) -> OrbitTrack:
    return OrbitTrack(
        label=label,
        color=color,
        GM=run.metadata.GM,
        t=run.t,
        x=run.x,
        y=run.y,
        vx=run.vx,
        vy=run.vy,
    )


def _load_runs(data_dir: Path, experiment: str) -> list[RawRun]:
    dirs = list_runs(data_dir=data_dir, experiment=experiment)
    if not dirs:
        raise FileNotFoundError(
            f"Data mentah eksperimen {experiment} tidak ditemukan di {data_dir / 'runs'}; "
            f"jalankan 'orbitsim run experiments/{experiment}.yaml' terlebih dahulu."
        )
    return [read_run(d) for d in dirs]


def _half_extent(tracks: Sequence[OrbitTrack], *, bound_only: bool) -> float:
    extent = 0.0
    for trk in tracks:
        eps = float(specific_energy(trk.x[0], trk.y[0], trk.vx[0], trk.vy[0], trk.GM))
        if bound_only and eps >= 0.0:
            continue
        extent = max(extent, float(np.max(np.hypot(trk.x, trk.y))))
    if extent <= 0.0:
        extent = max(float(np.hypot(trk.x[0], trk.y[0])) for trk in tracks) * 2.0
    return 1.1 * extent


def build_gallery_panels(data_dir: Path | str = DEFAULT_DATA_DIR) -> list[AnimationPanel]:
    """Susun panel klip galeri: lima lintasan Matahari-Bumi E1a serentak."""
    runs = [r for r in _load_runs(Path(data_dir), "e1a") if r.metadata.scenario == "sun_earth"]
    tracks: list[OrbitTrack] = []
    for idx, k in enumerate(GALLERY_K_VALUES):
        match = [r for r in runs if math.isclose(r.metadata.k, k, rel_tol=1e-9, abs_tol=1e-9)]
        if not match:
            raise FileNotFoundError(f"Run E1a Matahari-Bumi untuk k = {k:.6g} tidak ditemukan.")
        label = _format_k_label(k).replace("$", "").replace("\\sqrt{2}", "√2")
        tracks.append(
            _track_from_run(
                match[0], label=label, color=GALLERY_PALETTE[idx % len(GALLERY_PALETTE)]
            )
        )
    return [
        AnimationPanel(
            title="Galeri lintasan Matahari–Bumi",
            tracks=tuple(tracks),
            half_extent_m=_half_extent(tracks, bound_only=True),
        )
    ]


def build_euler_vs_verlet_panels(
    data_dir: Path | str = DEFAULT_DATA_DIR,
) -> list[AnimationPanel]:
    """Susun panel berdampingan Euler eksplisit vs Velocity Verlet dari E1b."""
    runs = [
        r
        for r in _load_runs(Path(data_dir), "e1b")
        if r.metadata.scenario == "sun_earth"
        and math.isclose(r.metadata.k, EULER_VS_VERLET_K, rel_tol=1e-9)
        and r.metadata.N == EULER_VS_VERLET_N
    ]
    by_name: dict[IntegratorName, RawRun] = {r.metadata.integrator: r for r in runs}
    tracks: list[OrbitTrack] = []
    wanted: tuple[IntegratorName, ...] = ("euler", "verlet")
    for key in wanted:
        if key not in by_name:
            raise FileNotFoundError(f"Run E1b untuk integrator {key} tidak ditemukan.")
        style = INTEGRATOR_STYLES[key]
        tracks.append(_track_from_run(by_name[key], label=style.label, color=style.color))
    # Kedua panel berskala sama, mengikuti elips Verlet; spiral Euler tumbuh hingga keluar bingkai
    half = _half_extent(tracks[1:], bound_only=False)
    return [AnimationPanel(title=trk.label, tracks=(trk,), half_extent_m=half) for trk in tracks]


def animate_clip(
    clip: str,
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = DEFAULT_ANIMATIONS_DIR,
    n_frames: int = DEFAULT_FRAMES,
    fps: int = DEFAULT_FPS,
    fmt: str = "auto",
) -> AnimationResult:
    """Render satu klip bernama ('gallery' atau 'euler_vs_verlet')."""
    key = clip.strip().lower()
    out_base = Path(output_dir) / key
    if key == "gallery":
        panels = build_gallery_panels(data_dir)
        suptitle = "Galeri lintasan: rasio kecepatan awal k"
    elif key == "euler_vs_verlet":
        panels = build_euler_vs_verlet_panels(data_dir)
        suptitle = (
            f"Euler eksplisit vs Velocity Verlet ({_format_k_label(EULER_VS_VERLET_K)}, "
            f"N = {EULER_VS_VERLET_N})"
        )
    else:
        raise ValueError(
            f"Klip animasi tidak dikenal: {clip!r}. Pilihan: {', '.join((*CLIP_NAMES, 'all'))}."
        )
    return animate_panels(
        panels, out_base, clip=key, suptitle=suptitle, n_frames=n_frames, fps=fps, fmt=fmt
    )


def animate_clips(
    target: str,
    *,
    data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = DEFAULT_ANIMATIONS_DIR,
    n_frames: int = DEFAULT_FRAMES,
    fps: int = DEFAULT_FPS,
    fmt: str = "auto",
) -> list[AnimationResult]:
    """Render satu klip atau seluruh klip ('all')."""
    names = CLIP_NAMES if target.strip().lower() == "all" else (target,)
    return [
        animate_clip(
            name, data_dir=data_dir, output_dir=output_dir, n_frames=n_frames, fps=fps, fmt=fmt
        )
        for name in names
    ]


__all__ = [
    "ANIMATION_FORMATS",
    "CLIP_NAMES",
    "DEFAULT_ANIMATIONS_DIR",
    "AnimationPanel",
    "AnimationResult",
    "OrbitTrack",
    "animate_clip",
    "animate_clips",
    "animate_panels",
    "build_euler_vs_verlet_panels",
    "build_gallery_panels",
    "ffmpeg_available",
]
