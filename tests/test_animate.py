"""Pengujian Seam 3 untuk mesin animasi klip (frame minimal agar cepat di CI)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

import orbitsim.animate as animate_mod
from orbitsim.animate import (
    animate_clip,
    animate_clips,
    build_euler_vs_verlet_panels,
    build_gallery_panels,
    ffmpeg_available,
)
from orbitsim.experiment import run_experiment

E1A_CONFIG = """\
id: e1a
description: Galeri minimal untuk tes animasi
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
"""

E1B_CONFIG = """\
id: e1b
description: Euler vs Verlet minimal untuk tes animasi
scenario: sun_earth
k: 1.2
integrators: [euler, euler_cromer, verlet, rk4]
N: 100
t_end: {orbits: 2}
r_max_factor: 50
"""


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for name, text in (("e1a", E1A_CONFIG), ("e1b", E1B_CONFIG)):
        cfg = tmp_path / f"{name}.yaml"
        cfg.write_text(text, encoding="utf-8")
        run_experiment(cfg, data_dir=root)
    return root


def test_gallery_panel_has_five_tracks_and_euler_vs_verlet_two_panels(data_dir: Path) -> None:
    gallery = build_gallery_panels(data_dir)
    assert len(gallery) == 1
    assert len(gallery[0].tracks) == 5
    assert gallery[0].half_extent_m > 0.0

    pair = build_euler_vs_verlet_panels(data_dir)
    assert len(pair) == 2
    assert pair[0].half_extent_m == pair[1].half_extent_m
    assert [p.tracks[0].label for p in pair] == ["Euler eksplisit", pair[1].tracks[0].label]


def test_gif_output_is_non_empty_with_requested_frame_count(data_dir: Path, tmp_path: Path) -> None:
    out = animate_clip(
        "gallery", data_dir=data_dir, output_dir=tmp_path / "anim", n_frames=4, fps=5, fmt="gif"
    )
    assert out.format == "gif"
    assert not out.used_fallback
    assert out.path.suffix == ".gif"
    assert out.path.stat().st_size > 0
    with Image.open(out.path) as img:
        assert getattr(img, "n_frames", 1) == 4


def test_falls_back_to_gif_when_ffmpeg_unavailable(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(animate_mod, "ffmpeg_available", lambda: False)
    out = animate_clip(
        "euler_vs_verlet", data_dir=data_dir, output_dir=tmp_path / "anim", n_frames=3, fmt="mp4"
    )
    assert out.format == "gif"
    assert out.used_fallback
    assert out.path.suffix == ".gif"
    assert out.path.stat().st_size > 0
    assert not (tmp_path / "anim" / "euler_vs_verlet.mp4").exists()


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg tidak tersedia")
def test_mp4_uses_h264_yuv420p_when_ffmpeg_available(data_dir: Path, tmp_path: Path) -> None:
    out = animate_clip(
        "gallery", data_dir=data_dir, output_dir=tmp_path / "anim", n_frames=4, fmt="auto"
    )
    assert out.format == "mp4"
    assert not out.used_fallback
    assert out.path.stat().st_size > 0
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        pytest.skip("ffprobe tidak tersedia")
    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt",
            "-of",
            "csv=p=0",
            str(out.path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "h264,yuv420p"


def test_animate_all_writes_both_clips(data_dir: Path, tmp_path: Path) -> None:
    results = animate_clips(
        "all", data_dir=data_dir, output_dir=tmp_path / "anim", n_frames=3, fmt="gif"
    )
    assert [r.clip for r in results] == ["gallery", "euler_vs_verlet"]
    assert all(r.path.is_file() and r.path.stat().st_size > 0 for r in results)


def test_invalid_inputs_raise(data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Klip animasi tidak dikenal"):
        animate_clip("nope", data_dir=data_dir, output_dir=tmp_path)
    with pytest.raises(ValueError, match="frame"):
        animate_clip("gallery", data_dir=data_dir, output_dir=tmp_path, n_frames=1)
    with pytest.raises(ValueError, match="Format animasi"):
        animate_clip("gallery", data_dir=data_dir, output_dir=tmp_path, n_frames=3, fmt="avi")
    with pytest.raises(FileNotFoundError, match="e1a"):
        animate_clip("gallery", data_dir=tmp_path / "kosong", output_dir=tmp_path)
