"""Pemuatan konfigurasi YAML, ekspansi parameter, dan orkestrasi eksperimen."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml

from orbitsim.constants import get_scenario
from orbitsim.initial_conditions import make_initial_condition
from orbitsim.integrators import DEFAULT_INTEGRATOR, IntegratorName, get_integrator
from orbitsim.io import RunMetadata, get_git_provenance, make_run_id, write_run
from orbitsim.simulate import simulate

HorizonUnit = Literal["orbits", "ref_periods", "seconds"]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ALLOWED_HORIZON_UNITS: frozenset[str] = frozenset({"orbits", "ref_periods", "seconds"})
_ALLOWED_BLOCK_KEYS: frozenset[str] = frozenset(
    {
        "scenario",
        "scenarios",
        "k",
        "v0",
        "integrator",
        "integrators",
        "N",
        "t_end",
        "r_max_factor",
        "r_max",
        "output_stride",
    }
)
_ALLOWED_ROOT_KEYS: frozenset[str] = _ALLOWED_BLOCK_KEYS | frozenset({"id", "description", "runs"})


@dataclass(frozen=True, slots=True)
class TimeHorizon:
    """Batas waktu akhir simulasi dalam satuan orbit terikat, periode acuan, atau detik."""

    unit: HorizonUnit
    value: float


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Spesifikasi satu run hasil ekspansi konfigurasi YAML."""

    experiment: str
    scenario: str
    k: float | None
    v0: float | None
    integrator: IntegratorName
    N: int
    t_end: TimeHorizon
    r_max_factor: float | None = None
    r_max: float | None = None
    output_stride: int | None = None


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Konfigurasi eksperimen lengkap berisi metadata dan daftar RunSpec tervalidasi."""

    id: str
    description: str
    run_specs: tuple[RunSpec, ...]


def _as_str_dict(raw: object, label: str) -> dict[str, object]:
    if not isinstance(raw, dict):
        raise TypeError(f"{label} harus berupa mapping YAML.")
    result: dict[str, object] = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"Semua kunci pada {label} harus berupa string.")
        result[key] = value
    return result


def _require_nonempty_str(mapping: dict[str, object], key: str, label: str) -> str:
    if key not in mapping:
        raise ValueError(f"Field wajib {key!r} tidak ditemukan pada {label}.")
    val = mapping[key]
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field {key!r} pada {label} harus string tidak kosong, diterima {val!r}.")
    return val.strip()


def _parse_positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} harus berupa angka positif berhingga, diterima {value!r}.")
    val = float(value)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} harus bernilai positif dan berhingga, diterima {value!r}.")
    return val


def _parse_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} harus berupa bilangan bulat >= 1, diterima {value!r}.")
    return value


def _as_list(raw: object, name: str) -> list[object]:
    if isinstance(raw, list):
        if not raw:
            raise ValueError(f"Daftar {name!r} tidak boleh kosong.")
        return list(raw)
    return [raw]


def _parse_k_entry(value: object) -> float:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"sqrt2", "sqrt(2)"}:
            return math.sqrt(2.0)
        raise ValueError(f"Token string untuk 'k' tidak dikenal: {value!r}.")
    return _parse_positive_float("k", value)


def _parse_scenarios(block: dict[str, object]) -> list[str]:
    has_single = "scenario" in block
    has_multi = "scenarios" in block
    if has_single and has_multi:
        raise ValueError("Gunakan salah satu antara 'scenario' atau 'scenarios', bukan keduanya.")
    if not has_single and not has_multi:
        raise ValueError("Blok konfigurasi wajib menyertakan 'scenario' atau 'scenarios'.")

    raw = block["scenario"] if has_single else block["scenarios"]
    items = _as_list(raw, "scenario")
    out: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Nama skenario harus string tidak kosong, diterima {item!r}.")
        out.append(get_scenario(item.strip()).name)
    return out


def _parse_speeds(block: dict[str, object]) -> tuple[list[float] | None, list[float] | None]:
    has_k = "k" in block
    has_v0 = "v0" in block
    if has_k == has_v0:
        raise ValueError("Blok konfigurasi harus menentukan tepat satu antara 'k' atau 'v0'.")

    if has_k:
        k_vals = [_parse_k_entry(item) for item in _as_list(block["k"], "k")]
        return k_vals, None

    v0_vals = [_parse_positive_float("v0", item) for item in _as_list(block["v0"], "v0")]
    return None, v0_vals


def _parse_integrators(block: dict[str, object]) -> list[IntegratorName]:
    has_single = "integrator" in block
    has_multi = "integrators" in block
    if has_single and has_multi:
        raise ValueError(
            "Gunakan salah satu antara 'integrator' atau 'integrators', bukan keduanya."
        )
    if not has_single and not has_multi:
        return [DEFAULT_INTEGRATOR]

    raw = block["integrator"] if has_single else block["integrators"]
    items = _as_list(raw, "integrator")
    out: list[IntegratorName] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Nama integrator harus string tidak kosong, diterima {item!r}.")
        out.append(get_integrator(item.strip()).id)
    return out


def _parse_t_end(raw: object) -> TimeHorizon:
    mapping = _as_str_dict(raw, "t_end")
    if len(mapping) != 1:
        raise ValueError(
            "Field 't_end' harus memiliki tepat satu kunci dari "
            f"{sorted(_ALLOWED_HORIZON_UNITS)}, diterima {list(mapping.keys())!r}."
        )
    unit_key, raw_val = next(iter(mapping.items()))
    if unit_key not in _ALLOWED_HORIZON_UNITS:
        raise ValueError(
            f"Satuan 't_end' tidak dikenal: {unit_key!r}. "
            f"Pilihan tersedia: {sorted(_ALLOWED_HORIZON_UNITS)}."
        )
    val = _parse_positive_float(f"t_end.{unit_key}", raw_val)
    return TimeHorizon(unit=cast(HorizonUnit, unit_key), value=val)


def _merge_run_block(defaults: dict[str, object], override_raw: object, index: int) -> dict[str, object]:
    override = _as_str_dict(override_raw, f"runs[{index}]")
    unknown = set(override.keys()) - _ALLOWED_BLOCK_KEYS
    if unknown:
        raise ValueError(f"Kunci tidak dikenal pada runs[{index}]: {sorted(unknown)}.")

    if "k" in override and "v0" in override:
        raise ValueError(f"runs[{index}] tidak boleh menentukan 'k' dan 'v0' bersamaan.")
    if "integrator" in override and "integrators" in override:
        raise ValueError(
            f"runs[{index}] tidak boleh menentukan 'integrator' dan 'integrators' bersamaan."
        )
    if "scenario" in override and "scenarios" in override:
        raise ValueError(
            f"runs[{index}] tidak boleh menentukan 'scenario' dan 'scenarios' bersamaan."
        )
    if "r_max" in override and "r_max_factor" in override:
        raise ValueError(
            f"runs[{index}] tidak boleh menentukan 'r_max' dan 'r_max_factor' bersamaan."
        )

    merged = dict(defaults)
    if "k" in override:
        merged.pop("v0", None)
    if "v0" in override:
        merged.pop("k", None)
    if "integrator" in override or "integrators" in override:
        merged.pop("integrator", None)
        merged.pop("integrators", None)
    if "scenario" in override or "scenarios" in override:
        merged.pop("scenario", None)
        merged.pop("scenarios", None)
    if "r_max" in override or "r_max_factor" in override:
        merged.pop("r_max", None)
        merged.pop("r_max_factor", None)

    merged.update(override)
    return merged


def _expand_block(
    exp_id: str,
    block: dict[str, object],
    seen_run_ids: set[str],
) -> list[RunSpec]:
    if "t_end" not in block:
        raise ValueError("Blok konfigurasi wajib menyertakan 't_end'.")
    if "N" not in block:
        raise ValueError("Blok konfigurasi wajib menyertakan 'N'.")
    if "r_max" in block and "r_max_factor" in block:
        raise ValueError("Tentukan paling banyak satu antara 'r_max' atau 'r_max_factor'.")

    scenarios = _parse_scenarios(block)
    k_vals, v0_vals = _parse_speeds(block)
    integrators = _parse_integrators(block)
    n_vals = [_parse_positive_int("N", item) for item in _as_list(block["N"], "N")]
    t_end = _parse_t_end(block["t_end"])

    r_max_factor: float | None = None
    if "r_max_factor" in block and block["r_max_factor"] is not None:
        r_max_factor = _parse_positive_float("r_max_factor", block["r_max_factor"])
        if r_max_factor <= 1.0:
            raise ValueError(
                f"r_max_factor harus lebih besar daripada 1.0, diterima {r_max_factor}."
            )

    r_max: float | None = None
    if "r_max" in block and block["r_max"] is not None:
        r_max = _parse_positive_float("r_max", block["r_max"])

    output_stride: int | None = None
    if "output_stride" in block and block["output_stride"] is not None:
        output_stride = _parse_positive_int("output_stride", block["output_stride"])

    speed_pairs: list[tuple[float | None, float | None]]
    if k_vals is not None:
        speed_pairs = [(k_val, None) for k_val in k_vals]
    else:
        assert v0_vals is not None
        speed_pairs = [(None, v0_val) for v0_val in v0_vals]

    specs: list[RunSpec] = []
    for scen in scenarios:
        for k_val, v0_val in speed_pairs:
            ic = make_initial_condition(scen, k=k_val, v0=v0_val)
            if t_end.unit == "orbits" and ic.T_orbit is None:
                raise ValueError(
                    f"Satuan t_end 'orbits' tidak berlaku untuk lintasan {ic.orbit_class!r} "
                    f"(skenario={scen}, k={ic.k})."
                )
            if r_max is not None and r_max <= ic.scenario.r0:
                raise ValueError(
                    f"r_max ({r_max}) harus lebih besar daripada r0 ({ic.scenario.r0})."
                )
            for integ in integrators:
                for n_val in n_vals:
                    run_id = make_run_id(exp_id, scen, ic.k, integ, n_val)
                    if run_id in seen_run_ids:
                        raise ValueError(
                            f"Konfigurasi menghasilkan run_id duplikat: {run_id!r}."
                        )
                    seen_run_ids.add(run_id)
                    specs.append(
                        RunSpec(
                            experiment=exp_id,
                            scenario=scen,
                            k=k_val,
                            v0=v0_val,
                            integrator=integ,
                            N=n_val,
                            t_end=t_end,
                            r_max_factor=r_max_factor,
                            r_max=r_max,
                            output_stride=output_stride,
                        )
                    )
    return specs


def load_experiment_config(config_path: Path | str) -> ExperimentConfig:
    """Muat dan validasi berkas konfigurasi eksperimen YAML."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Berkas konfigurasi tidak ditemukan: {path}")

    raw_doc: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _as_str_dict(raw_doc, f"konfigurasi ({path})")

    unknown_root = set(root.keys()) - _ALLOWED_ROOT_KEYS
    if unknown_root:
        raise ValueError(
            f"Kunci tidak dikenal pada konfigurasi {path}: {sorted(unknown_root)}."
        )

    exp_id = _require_nonempty_str(root, "id", f"konfigurasi ({path})")
    description = _require_nonempty_str(root, "description", f"konfigurasi ({path})")
    if not _SAFE_ID_RE.fullmatch(exp_id):
        raise ValueError(
            f"ID eksperimen harus hanya memuat [A-Za-z0-9_-], diterima {exp_id!r}."
        )

    seen_run_ids: set[str] = set()
    specs: list[RunSpec] = []

    if "runs" in root:
        raw_runs = root["runs"]
        if not isinstance(raw_runs, list) or not raw_runs:
            raise ValueError("Field 'runs' harus berupa daftar blok run yang tidak kosong.")
        defaults = {k: v for k, v in root.items() if k in _ALLOWED_BLOCK_KEYS}
        for idx, entry in enumerate(raw_runs):
            merged = _merge_run_block(defaults, entry, idx)
            specs.extend(_expand_block(exp_id, merged, seen_run_ids))
    else:
        block = {k: v for k, v in root.items() if k in _ALLOWED_BLOCK_KEYS}
        specs.extend(_expand_block(exp_id, block, seen_run_ids))

    return ExperimentConfig(id=exp_id, description=description, run_specs=tuple(specs))


def run_experiment(
    config_or_path: ExperimentConfig | Path | str,
    *,
    data_dir: Path | str = Path("data"),
) -> list[RunMetadata]:
    """Jalankan seluruh run dalam satu konfigurasi eksperimen dan tulis data mentah."""
    config = (
        config_or_path
        if isinstance(config_or_path, ExperimentConfig)
        else load_experiment_config(config_or_path)
    )

    git_commit, git_dirty = get_git_provenance()
    metas: list[RunMetadata] = []

    for spec in config.run_specs:
        ic = make_initial_condition(spec.scenario, k=spec.k, v0=spec.v0)
        orbits = spec.t_end.value if spec.t_end.unit == "orbits" else None
        ref_periods = spec.t_end.value if spec.t_end.unit == "ref_periods" else None
        t_end_s = spec.t_end.value if spec.t_end.unit == "seconds" else None

        result = simulate(
            ic,
            N=spec.N,
            integrator=spec.integrator,
            t_end_s=t_end_s,
            orbits=orbits,
            ref_periods=ref_periods,
            r_max=spec.r_max,
            r_max_factor=spec.r_max_factor,
            output_stride=spec.output_stride,
        )
        meta = write_run(
            config.id,
            result,
            data_dir=data_dir,
            git_commit=git_commit,
            git_dirty=git_dirty,
        )
        metas.append(meta)

    return metas


__all__ = [
    "ExperimentConfig",
    "HorizonUnit",
    "RunSpec",
    "TimeHorizon",
    "load_experiment_config",
    "run_experiment",
]
