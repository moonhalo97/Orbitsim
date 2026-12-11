"""Kontrak I/O data mentah simulasi (CSV %.17g, meta.json, dan arsip zip)."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from orbitsim import __version__
from orbitsim.initial_conditions import OrbitClass
from orbitsim.integrators import INTEGRATORS, IntegratorName
from orbitsim.simulate import SimulationResult, TerminationReason

TRAJECTORY_COLUMNS: tuple[str, ...] = ("t", "x", "y", "vx", "vy")
TRAJECTORY_FILENAME: str = "trajectory.csv"
METADATA_FILENAME: str = "meta.json"
RUNS_SUBDIR: str = "runs"
DERIVED_SUBDIR: str = "derived"

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_VALID_ORBIT_CLASSES: frozenset[str] = frozenset(
    {"circular", "elliptic", "parabolic", "hyperbolic"}
)
_VALID_TERMINATION_REASONS: frozenset[str] = frozenset(
    {"t_end", "escaped", "collision", "apocenter_reached"}
)


@dataclass(frozen=True, slots=True)
class AnalyticMetadata:
    """Ringkasan besaran analitik awal dalam metadata run (SI, float64)."""

    eps0: float
    h0: float
    e: float
    a: float | None
    p: float
    T_orbit: float | None
    T_ref: float
    orbit_class: OrbitClass


@dataclass(frozen=True, slots=True)
class RunMetadata:
    """Metadata lengkap dan terlacak untuk satu run simulasi."""

    run_id: str
    experiment: str
    scenario: str
    GM: float
    r0: float
    R_central: float
    k: float
    v0: float
    integrator: IntegratorName
    N: int
    dt_s: float
    t_end_s: float
    r_max: float
    n_steps: int
    output_stride: int
    termination_reason: TerminationReason
    t_stop_s: float
    analytic: AnalyticMetadata
    git_commit: str
    git_dirty: bool
    created_at: str
    orbitsim_version: str


@dataclass(frozen=True, slots=True)
class RawRun:
    """Gabungan metadata dan deret waktu keadaan mentah (t, x, y, vx, vy) dari disk."""

    metadata: RunMetadata
    t: npt.NDArray[np.float64]
    x: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    vx: npt.NDArray[np.float64]
    vy: npt.NDArray[np.float64]


def _validate_token(name: str, value: str) -> str:
    if not isinstance(value, str) or not _SAFE_TOKEN_RE.fullmatch(value):
        raise ValueError(
            f"Token {name} harus tidak kosong dan hanya memuat [A-Za-z0-9_-], diterima {value!r}."
        )
    return value


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} harus berupa bilangan bulat >= 1, diterima {value!r}.")
    return value


def _validate_positive_finite(name: str, value: float) -> float:
    val = float(value)
    if isinstance(value, bool) or not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} harus bernilai positif dan berhingga, diterima {value!r}.")
    return val


def format_k_token(k: float) -> str:
    """Format rasio kecepatan k menjadi token string deterministik untuk run_id."""
    k_val = _validate_positive_finite("k", k)
    token = f"{k_val:.12g}"
    if "." not in token and "e" not in token and "E" not in token:
        token = f"{token}.0"
    return token


def make_run_id(
    experiment: str,
    scenario: str,
    k: float,
    integrator: str,
    N: int,
) -> str:
    """Bangun run_id deterministik: <experiment>__<scenario>__k<k>__<integrator>__N<N>."""
    exp_tok = _validate_token("experiment", experiment)
    scen_tok = _validate_token("scenario", scenario)
    int_tok = _validate_token("integrator", integrator)
    n_val = _validate_positive_int("N", N)
    k_tok = format_k_token(k)
    return f"{exp_tok}__{scen_tok}__k{k_tok}__{int_tok}__N{n_val}"


def _probe_git_dir(cwd: Path) -> tuple[str, bool] | None:
    if not cwd.exists():
        return None
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if rev.returncode != 0:
        return None
    commit = rev.stdout.strip()
    if not commit:
        return None
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else False
    return commit, dirty


def get_git_provenance(repo_dir: Path | str | None = None) -> tuple[str, bool]:
    """Ambil hash commit git HEAD dan status kotor repositori untuk keterlacakan."""
    if repo_dir is not None:
        probed = _probe_git_dir(Path(repo_dir))
        return probed if probed is not None else ("unknown", False)

    for candidate in (Path(__file__).resolve().parents[2], Path.cwd()):
        probed = _probe_git_dir(candidate)
        if probed is not None:
            return probed
    return ("unknown", False)


def build_run_metadata(
    experiment: str,
    result: SimulationResult,
    *,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at: str | None = None,
) -> RunMetadata:
    """Susun objek RunMetadata lengkap dari satu SimulationResult."""
    ic = result.initial_condition
    run_id = make_run_id(
        experiment=experiment,
        scenario=ic.scenario.name,
        k=ic.k,
        integrator=result.integrator,
        N=result.N,
    )

    if git_commit is None or git_dirty is None:
        detected_commit, detected_dirty = get_git_provenance()
        commit_val = detected_commit if git_commit is None else git_commit
        dirty_val = detected_dirty if git_dirty is None else git_dirty
    else:
        commit_val = git_commit
        dirty_val = git_dirty

    if not isinstance(commit_val, str) or not commit_val.strip():
        raise ValueError("git_commit tidak boleh kosong.")

    timestamp = (
        datetime.now(UTC).isoformat().replace("+00:00", "Z")
        if created_at is None
        else created_at
    )

    analytic = AnalyticMetadata(
        eps0=float(ic.eps0),
        h0=float(ic.h0),
        e=float(ic.e),
        a=None if not math.isfinite(ic.a) else float(ic.a),
        p=float(ic.p),
        T_orbit=None if ic.T_orbit is None else float(ic.T_orbit),
        T_ref=float(ic.T_ref),
        orbit_class=ic.orbit_class,
    )

    return RunMetadata(
        run_id=run_id,
        experiment=experiment,
        scenario=ic.scenario.name,
        GM=float(ic.scenario.GM),
        r0=float(ic.scenario.r0),
        R_central=float(ic.scenario.R_central),
        k=float(ic.k),
        v0=float(ic.v0),
        integrator=result.integrator,
        N=int(result.N),
        dt_s=float(result.dt_s),
        t_end_s=float(result.t_end_s),
        r_max=float(result.r_max),
        n_steps=int(result.n_steps),
        output_stride=int(result.output_stride),
        termination_reason=result.termination_reason,
        t_stop_s=float(result.t_stop_s),
        analytic=analytic,
        git_commit=commit_val,
        git_dirty=bool(dirty_val),
        created_at=timestamp,
        orbitsim_version=__version__,
    )


def _validate_trajectory_arrays(result: SimulationResult) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    arrays = (
        np.asarray(result.t, dtype=np.float64),
        np.asarray(result.x, dtype=np.float64),
        np.asarray(result.y, dtype=np.float64),
        np.asarray(result.vx, dtype=np.float64),
        np.asarray(result.vy, dtype=np.float64),
    )
    lengths = {arr.shape for arr in arrays}
    if len(lengths) != 1 or arrays[0].ndim != 1 or arrays[0].size == 0:
        raise ValueError(
            "Array lintasan (t, x, y, vx, vy) harus 1D, tidak kosong, dan sama panjang."
        )
    for col, arr in zip(TRAJECTORY_COLUMNS, arrays, strict=True):
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Kolom {col!r} memuat nilai non-berhingga.")

    t_last = float(arrays[0][-1])
    if not math.isclose(t_last, result.t_stop_s, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(
            f"Baris terakhir lintasan (t={t_last}) tidak cocok dengan t_stop_s ({result.t_stop_s})."
        )
    return arrays


def write_run(
    experiment: str,
    result: SimulationResult,
    *,
    data_dir: Path | str = Path("data"),
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at: str | None = None,
) -> RunMetadata:
    """Tulis data mentah (trajectory.csv berformat %.17g dan meta.json) ke data_dir/runs."""
    t_arr, x_arr, y_arr, vx_arr, vy_arr = _validate_trajectory_arrays(result)
    meta = build_run_metadata(
        experiment,
        result,
        git_commit=git_commit,
        git_dirty=git_dirty,
        created_at=created_at,
    )

    run_dir = Path(data_dir) / RUNS_SUBDIR / meta.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    csv_path = run_dir / TRAJECTORY_FILENAME
    with csv_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(TRAJECTORY_COLUMNS) + "\n")
        for idx in range(t_arr.size):
            fh.write(
                f"{float(t_arr[idx]):.17g},"
                f"{float(x_arr[idx]):.17g},"
                f"{float(y_arr[idx]):.17g},"
                f"{float(vx_arr[idx]):.17g},"
                f"{float(vy_arr[idx]):.17g}\n"
            )

    meta_path = run_dir / METADATA_FILENAME
    meta_text = json.dumps(asdict(meta), indent=2, allow_nan=False) + "\n"
    meta_path.write_text(meta_text, encoding="utf-8")
    return meta


def _require_mapping(raw: object, label: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise TypeError(f"{label} harus berupa objek JSON.")
    out: dict[str, object] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            raise TypeError(f"Kunci pada {label} harus berupa string.")
        out[k] = v
    return out


def _require_str(mapping: dict[str, object], key: str, label: str) -> str:
    if key not in mapping:
        raise ValueError(f"Field wajib {key!r} hilang dari {label}.")
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field {key!r} pada {label} harus string tidak kosong, diterima {val!r}.")
    return val


def _require_bool(mapping: dict[str, object], key: str, label: str) -> bool:
    if key not in mapping:
        raise ValueError(f"Field wajib {key!r} hilang dari {label}.")
    val = mapping[key]
    if not isinstance(val, bool):
        raise TypeError(f"Field {key!r} pada {label} harus boolean, diterima {val!r}.")
    return val


def _require_int(mapping: dict[str, object], key: str, label: str) -> int:
    if key not in mapping:
        raise ValueError(f"Field wajib {key!r} hilang dari {label}.")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"Field {key!r} pada {label} harus bilangan bulat, diterima {val!r}.")
    return val


def _require_finite_float(mapping: dict[str, object], key: str, label: str) -> float:
    if key not in mapping:
        raise ValueError(f"Field wajib {key!r} hilang dari {label}.")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"Field {key!r} pada {label} harus angka, diterima {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Field {key!r} pada {label} harus berhingga, diterima {val!r}.")
    return fval


def _require_optional_finite_float(
    mapping: dict[str, object], key: str, label: str
) -> float | None:
    if key not in mapping:
        raise ValueError(f"Field wajib {key!r} hilang dari {label}.")
    val = mapping[key]
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"Field {key!r} pada {label} harus angka atau null, diterima {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Field {key!r} pada {label} harus berhingga, diterima {val!r}.")
    return fval


def _parse_metadata_dict(raw: object, source: Path) -> RunMetadata:
    root = _require_mapping(raw, f"metadata ({source})")
    analytic_raw = _require_mapping(root.get("analytic"), f"analytic ({source})")

    orbit_class_str = _require_str(analytic_raw, "orbit_class", "analytic")
    if orbit_class_str not in _VALID_ORBIT_CLASSES:
        raise ValueError(f"Nilai orbit_class tidak dikenal: {orbit_class_str!r}.")

    integrator_str = _require_str(root, "integrator", "metadata")
    if integrator_str not in INTEGRATORS:
        raise ValueError(f"Nilai integrator tidak dikenal: {integrator_str!r}.")

    termination_str = _require_str(root, "termination_reason", "metadata")
    if termination_str not in _VALID_TERMINATION_REASONS:
        raise ValueError(f"Nilai termination_reason tidak dikenal: {termination_str!r}.")

    analytic = AnalyticMetadata(
        eps0=_require_finite_float(analytic_raw, "eps0", "analytic"),
        h0=_require_finite_float(analytic_raw, "h0", "analytic"),
        e=_require_finite_float(analytic_raw, "e", "analytic"),
        a=_require_optional_finite_float(analytic_raw, "a", "analytic"),
        p=_require_finite_float(analytic_raw, "p", "analytic"),
        T_orbit=_require_optional_finite_float(analytic_raw, "T_orbit", "analytic"),
        T_ref=_require_finite_float(analytic_raw, "T_ref", "analytic"),
        orbit_class=cast(OrbitClass, orbit_class_str),
    )

    return RunMetadata(
        run_id=_require_str(root, "run_id", "metadata"),
        experiment=_require_str(root, "experiment", "metadata"),
        scenario=_require_str(root, "scenario", "metadata"),
        GM=_require_finite_float(root, "GM", "metadata"),
        r0=_require_finite_float(root, "r0", "metadata"),
        R_central=_require_finite_float(root, "R_central", "metadata"),
        k=_require_finite_float(root, "k", "metadata"),
        v0=_require_finite_float(root, "v0", "metadata"),
        integrator=cast(IntegratorName, integrator_str),
        N=_validate_positive_int("N", _require_int(root, "N", "metadata")),
        dt_s=_validate_positive_finite("dt_s", _require_finite_float(root, "dt_s", "metadata")),
        t_end_s=_validate_positive_finite(
            "t_end_s", _require_finite_float(root, "t_end_s", "metadata")
        ),
        r_max=_validate_positive_finite("r_max", _require_finite_float(root, "r_max", "metadata")),
        n_steps=_validate_positive_int("n_steps", _require_int(root, "n_steps", "metadata")),
        output_stride=_validate_positive_int(
            "output_stride", _require_int(root, "output_stride", "metadata")
        ),
        termination_reason=cast(TerminationReason, termination_str),
        t_stop_s=_validate_positive_finite(
            "t_stop_s", _require_finite_float(root, "t_stop_s", "metadata")
        ),
        analytic=analytic,
        git_commit=_require_str(root, "git_commit", "metadata"),
        git_dirty=_require_bool(root, "git_dirty", "metadata"),
        created_at=_require_str(root, "created_at", "metadata"),
        orbitsim_version=_require_str(root, "orbitsim_version", "metadata"),
    )


def _read_trajectory_csv(
    csv_path: Path,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Berkas lintasan tidak ditemukan: {csv_path}")

    ts: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    vxs: list[float] = []
    vys: list[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None or tuple(header) != TRAJECTORY_COLUMNS:
            raise ValueError(
                f"Header kolom CSV data mentah harus tepat {list(TRAJECTORY_COLUMNS)}, "
                f"diterima {header!r} pada {csv_path}."
            )
        for line_no, row in enumerate(reader, start=2):
            if len(row) != len(TRAJECTORY_COLUMNS):
                raise ValueError(
                    f"Baris {line_no} pada {csv_path} harus memiliki 5 kolom, "
                    f"diterima {len(row)}."
                )
            vals = [float(cell) for cell in row]
            if not all(math.isfinite(val) for val in vals):
                raise ValueError(f"Baris {line_no} pada {csv_path} memuat nilai non-berhingga.")
            ts.append(vals[0])
            xs.append(vals[1])
            ys.append(vals[2])
            vxs.append(vals[3])
            vys.append(vals[4])

    if not ts:
        raise ValueError(f"Berkas lintasan {csv_path} tidak memiliki baris data.")

    return (
        np.asarray(ts, dtype=np.float64),
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(vxs, dtype=np.float64),
        np.asarray(vys, dtype=np.float64),
    )


def read_run(run_dir: Path | str) -> RawRun:
    """Baca satu run data mentah (meta.json + trajectory.csv) dari direktori run."""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"Direktori run tidak ditemukan: {run_path}")

    meta_path = run_path / METADATA_FILENAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"Berkas metadata tidak ditemukan: {meta_path}")

    raw_meta: object = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata = _parse_metadata_dict(raw_meta, meta_path)
    t, x, y, vx, vy = _read_trajectory_csv(run_path / TRAJECTORY_FILENAME)
    return RawRun(metadata=metadata, t=t, x=x, y=y, vx=vx, vy=vy)


def list_runs(
    *,
    data_dir: Path | str = Path("data"),
    experiment: str | None = None,
) -> list[Path]:
    """Daftarkan seluruh direktori run di data_dir/runs secara terurut."""
    runs_dir = Path(data_dir) / RUNS_SUBDIR
    if not runs_dir.is_dir():
        return []

    candidates = sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    if experiment is None:
        return candidates

    matched: list[Path] = []
    for run_dir in candidates:
        meta_path = run_dir / METADATA_FILENAME
        if not meta_path.is_file():
            continue
        raw_meta: object = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(raw_meta, dict) and raw_meta.get("experiment") == experiment:
            matched.append(run_dir)
    return matched


def package_raw_dataset(
    *,
    data_dir: Path | str = Path("data"),
    output_path: Path | str = Path("dataset.zip"),
) -> Path:
    """Kemas seluruh data mentah di data_dir/runs ke arsip zip siap rilis GitHub."""
    run_dirs = list_runs(data_dir=data_dir)
    if not run_dirs:
        raise FileNotFoundError(
            f"Tidak ada data mentah run ditemukan di {Path(data_dir) / RUNS_SUBDIR}."
        )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for run_dir in run_dirs:
            # Validasi isi data mentah sebelum dikemas
            read_run(run_dir)
            for fname in (TRAJECTORY_FILENAME, METADATA_FILENAME):
                src = run_dir / fname
                arcname = f"data/{RUNS_SUBDIR}/{run_dir.name}/{fname}"
                zf.write(src, arcname=arcname)

    return out_path


__all__ = [
    "DERIVED_SUBDIR",
    "METADATA_FILENAME",
    "RUNS_SUBDIR",
    "TRAJECTORY_COLUMNS",
    "TRAJECTORY_FILENAME",
    "AnalyticMetadata",
    "RawRun",
    "RunMetadata",
    "TerminationReason",
    "build_run_metadata",
    "format_k_token",
    "get_git_provenance",
    "list_runs",
    "make_run_id",
    "package_raw_dataset",
    "read_run",
    "write_run",
]
