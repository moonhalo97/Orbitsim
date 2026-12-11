"""Entrypoint CLI untuk pipeline simulasi orbit gaya sentral (orbitsim)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from orbitsim.analysis import analyze_experiment
from orbitsim.experiment import run_experiment
from orbitsim.io import package_raw_dataset
from orbitsim.plotting import DEFAULT_DERIVED_DIR, DEFAULT_FIGURES_DIR, plot_figures


def build_parser() -> argparse.ArgumentParser:
    """Bangun parser argumen CLI untuk subperintah run, analyze, plot, dan package."""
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
        help="ID grafik yang digambar (F1..F5, direncanakan F1..F10) atau 'all'.",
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

    return parser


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
            print(
                f"Selesai merender {len(plot_results)} grafik (mode {mode_label}) -> {outputs}."
            )
        elif command == "package":
            data_dir = cast(Path, args.data_dir)
            output_path = cast(Path, args.output)
            out_zip = package_raw_dataset(data_dir=data_dir, output_path=output_path)
            print(f"Arsip data mentah selesai dikemas ke {out_zip}.")
        else:  # pragma: no cover - dijaga oleh argparse subparsers
            raise ValueError(f"Subperintah tidak dikenal: {command!r}.")
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"Galat: {exc}", file=sys.stderr)
        return 1

    return 0


__all__ = ["build_parser", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
