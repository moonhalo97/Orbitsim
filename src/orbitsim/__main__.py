"""Entrypoint CLI untuk pipeline simulasi orbit gaya sentral (orbitsim)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from orbitsim.analysis import analyze_experiment
from orbitsim.animate import (
    ANIMATION_FORMATS,
    CLIP_NAMES,
    DEFAULT_ANIMATIONS_DIR,
    DEFAULT_FPS,
    DEFAULT_FRAMES,
    animate_clips,
)
from orbitsim.experiment import run_experiment
from orbitsim.io import package_raw_dataset
from orbitsim.plotting import (
    DEFAULT_DERIVED_DIR,
    DEFAULT_FIGURES_DIR,
    plot_figures,
)


def build_parser() -> argparse.ArgumentParser:
    """Bangun parser argumen CLI untuk subperintah run, analyze, plot, package, animate, dan all."""
    parser = argparse.ArgumentParser(
        prog="orbitsim",
        description="Pipeline simulasi orbit gaya sentral 2D dan analisis validasi Kepler.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Jalankan eksperimen dari berkas konfigurasi YAML dan tulis data mentah.",
    )
    run_parser.add_argument(
        "config",
        type=Path,
        help="Path menuju berkas konfigurasi eksperimen YAML.",
    )
    run_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Direktori akar data (bawaan: data).",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analisis data mentah untuk menghasilkan data turunan CSV.",
    )
    analyze_parser.add_argument(
        "experiment",
        type=str,
        help=(
            "ID eksperimen yang dianalisis (mis. e1a, e1b, e2a..e2d, e3a..e3d), "
            "'summary', atau 'all'."
        ),
    )
    analyze_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Direktori akar data (bawaan: data).",
    )

    plot_parser = subparsers.add_parser(
        "plot",
        help="Hasilkan grafik PDF vektor dan PNG 300 dpi hanya dari data turunan (ADR 0003).",
    )
    plot_parser.add_argument(
        "figure",
        type=str,
        help="ID grafik yang digambar (F1..F10) atau 'all'.",
    )
    plot_parser.add_argument(
        "--poster",
        action="store_true",
        help="Gunakan varian gaya poster (ukuran font dan ketebalan garis lebih besar).",
    )
    plot_parser.add_argument(
        "--derived-dir",
        type=Path,
        default=DEFAULT_DERIVED_DIR,
        help="Direktori berkas CSV data turunan (bawaan: data/derived).",
    )
    plot_parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Direktori keluaran grafik PDF dan PNG (bawaan: figures).",
    )

    package_parser = subparsers.add_parser(
        "package",
        help="Kemas seluruh data mentah menjadi arsip zip siap rilis GitHub.",
    )
    package_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Direktori akar data (bawaan: data).",
    )
    package_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("dataset.zip"),
        help="Path berkas arsip zip keluaran (bawaan: dataset.zip).",
    )

    animate_parser = subparsers.add_parser(
        "animate",
        help="Render klip animasi MP4 (cadangan GIF) dari data mentah E1a/E1b.",
    )
    animate_parser.add_argument(
        "clip",
        type=str,
        help="Klip yang dirender: gallery, euler_vs_verlet, atau 'all'.",
    )
    _add_animation_options(animate_parser)
    animate_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Direktori akar data (bawaan: data).",
    )

    all_parser = subparsers.add_parser(
        "all",
        help="Reproduksi penuh dari nol: run, analyze, plot (laporan & poster), animate, package.",
    )
    all_parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=Path("experiments"),
        help="Direktori konfigurasi eksperimen YAML (bawaan: experiments).",
    )
    all_parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Direktori akar data (bawaan: data).",
    )
    all_parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Direktori keluaran grafik (bawaan: figures).",
    )
    all_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("dataset.zip"),
        help="Path arsip zip data mentah (bawaan: dataset.zip).",
    )
    _add_animation_options(all_parser)

    return parser


def _add_animation_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--frames",
        type=int,
        default=DEFAULT_FRAMES,
        help=f"Jumlah frame per klip (bawaan: {DEFAULT_FRAMES}).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Frame per detik (bawaan: {DEFAULT_FPS}).",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=ANIMATION_FORMATS,
        default="auto",
        help="Format keluaran: auto (MP4 bila ffmpeg ada, jika tidak GIF), mp4, atau gif.",
    )
    parser.add_argument(
        "--animations-dir",
        type=Path,
        default=DEFAULT_ANIMATIONS_DIR,
        help="Direktori keluaran klip animasi (bawaan: animations).",
    )


def _run_animate(args: argparse.Namespace, data_dir: Path) -> None:
    clips = animate_clips(
        cast(str, args.clip),
        data_dir=data_dir,
        output_dir=cast(Path, args.animations_dir),
        n_frames=cast(int, args.frames),
        fps=cast(int, args.fps),
        fmt=cast(str, args.fmt),
    )
    outputs = ", ".join(str(c.path) for c in clips)
    note = " (ffmpeg tidak tersedia, memakai GIF)" if any(c.used_fallback for c in clips) else ""
    print(f"Selesai merender {len(clips)} klip animasi{note} -> {outputs}.")


def _verify_all_artifacts(
    data_dir: Path, plotted: Sequence[Path], animations_dir: Path, out_zip: Path
) -> None:
    """Pastikan seluruh artefak akhir reproduksi penuh ada dan tidak kosong."""
    expected = [out_zip]
    expected += [data_dir / "derived" / name for name in ("summary.json", "summary.md")]
    expected += list(plotted)
    for clip in CLIP_NAMES:
        expected.append(next(iter(animations_dir.glob(f"{clip}.*")), animations_dir / clip))
    missing = [str(p) for p in expected if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(
            f"Artefak reproduksi penuh hilang atau kosong: {', '.join(missing)}."
        )


def _run_all(args: argparse.Namespace) -> None:
    experiments_dir = cast(Path, args.experiments_dir)
    data_dir = cast(Path, args.data_dir)
    figures_dir = cast(Path, args.figures_dir)
    configs = sorted(experiments_dir.glob("*.yaml"))
    if not configs:
        raise FileNotFoundError(f"Tidak ada konfigurasi eksperimen YAML di {experiments_dir}.")
    for config in configs:
        metas = run_experiment(config, data_dir=data_dir)
        print(f"[run] {config.stem}: {len(metas)} run.")
    results = analyze_experiment("all", data_dir=data_dir)
    print(f"[analyze] {len(results)} hasil analisis (termasuk summary).")
    derived_dir = data_dir / "derived"
    plotted: list[Path] = []
    for poster in (False, True):
        plots = plot_figures("all", derived_dir=derived_dir, figures_dir=figures_dir, poster=poster)
        plotted += [p for res in plots for p in (res.pdf_path, res.png_path)]
        print(f"[plot] {len(plots)} grafik (mode {'poster' if poster else 'laporan'}).")
    args.clip = "all"
    _run_animate(args, data_dir)
    out_zip = package_raw_dataset(data_dir=data_dir, output_path=cast(Path, args.output))
    _verify_all_artifacts(data_dir, plotted, cast(Path, args.animations_dir), out_zip)
    print(f"[package] Arsip data mentah selesai dikemas ke {out_zip}.")
    print("Reproduksi penuh selesai.")


def main(argv: Sequence[str] | None = None) -> int:
    """Jalankan CLI orbitsim dan kembalikan kode keluar proses."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = cast(str, args.command)

    try:
        if command == "run":
            config_path = cast(Path, args.config)
            data_dir = cast(Path, args.data_dir)
            metas = run_experiment(config_path, data_dir=data_dir)
            print(f"Selesai menjalankan {len(metas)} run ke {data_dir / 'runs'}.")
        elif command == "analyze":
            experiment = cast(str, args.experiment)
            data_dir = cast(Path, args.data_dir)
            results = analyze_experiment(experiment, data_dir=data_dir)
            outputs = ", ".join(
                dict.fromkeys(str(path) for res in results for path in res.derived_files)
            )
            print(f"Selesai menganalisis {len(results)} eksperimen -> {outputs}.")
        elif command == "plot":
            figure_target = cast(str, args.figure)
            poster = cast(bool, args.poster)
            derived_dir = cast(Path, args.derived_dir)
            figures_dir = cast(Path, args.figures_dir)
            plot_results = plot_figures(
                figure_target,
                derived_dir=derived_dir,
                figures_dir=figures_dir,
                poster=poster,
            )
            outputs = ", ".join(f"{res.pdf_path} & {res.png_path}" for res in plot_results)
            mode_label = "poster" if poster else "laporan"
            print(f"Selesai merender {len(plot_results)} grafik (mode {mode_label}) -> {outputs}.")
        elif command == "package":
            data_dir = cast(Path, args.data_dir)
            output_path = cast(Path, args.output)
            out_zip = package_raw_dataset(data_dir=data_dir, output_path=output_path)
            print(f"Arsip data mentah selesai dikemas ke {out_zip}.")
        elif command == "animate":
            _run_animate(args, cast(Path, args.data_dir))
        elif command == "all":
            _run_all(args)
        else:  # pragma: no cover - dijaga oleh argparse subparsers
            raise ValueError(f"Subperintah tidak dikenal: {command!r}.")
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"Galat: {exc}", file=sys.stderr)
        return 1

    return 0


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
