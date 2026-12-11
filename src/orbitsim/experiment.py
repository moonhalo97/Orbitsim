"""Pemuatan konfigurasi YAML, ekspansi parameter, dan orkestrasi eksperimen."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import yaml

from orbitsim.constants import Scenario, get_scenario
from orbitsim.initial_conditions import make_initial_condition
from orbitsim.integrators import DEFAULT_INTEGRATOR, IntegratorName, get_integrator
from orbitsim.io import (
    RunMetadata,
    SearchKind,
    SearchRecord,
    build_search_batch,
    get_git_provenance,
    make_run_id,
    write_run,
    write_search_batch,
)
from orbitsim.simulate import DEFAULT_R_MAX_FACTOR, SimulationResult, simulate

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
_ALLOWED_ROOT_KEYS: frozenset[str] = _ALLOWED_BLOCK_KEYS | frozenset(
    {"id", "description", "runs", "searches"}
)
_ALLOWED_SEARCH_DEFAULT_KEYS: frozenset[str] = frozenset(
    {
        "scenario",
        "scenarios",
        "integrator",
        "integrators",
        "N",
        "k_bracket",
        "tol",
        "r_max_factor",
        "t_end",
        "t_end_factor",
    }
)
_ALLOWED_SEARCH_BLOCK_KEYS: frozenset[str] = _ALLOWED_SEARCH_DEFAULT_KEYS | frozenset(
    {"id", "kind", "richardson_N"}
)
_ALLOWED_SEARCH_ROOT_KEYS: frozenset[str] = _ALLOWED_SEARCH_DEFAULT_KEYS | frozenset(
    {"id", "description", "searches"}
)
_VALID_SEARCH_KINDS: frozenset[str] = frozenset({"circular", "escape_threshold"})
_GOLDEN_INV_PHI: float = (math.sqrt(5.0) - 1.0) / 2.0
_PROBE_LARGE_STRIDE: int = 10_000_000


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
class SearchSpec:
    """Spesifikasi satu pencarian numerik kondisi awal dari konfigurasi YAML."""

    experiment: str
    sub_experiment: str
    kind: SearchKind
    scenario: str
    integrator: IntegratorName
    N: int
    k_bracket: tuple[float, float]
    tol: float
    r_max_factor: float
    t_end: TimeHorizon | None = None
    t_end_factor: float | None = None
    is_richardson_companion: bool = False


@dataclass(frozen=True, slots=True)
class GoldenSectionResult:
    """Hasil minimisasi satu dimensi dengan golden-section search."""

    x_min: float
    f_min: float
    x_low: float
    x_high: float
    bracket_width: float
    n_iterations: int
    n_evaluations: int


@dataclass(frozen=True, slots=True)
class BisectionResult:
    """Hasil pencarian titik transisi False -> True menggunakan metode biseksi."""

    x_mid: float
    x_low: float
    x_high: float
    bracket_width: float
    n_iterations: int
    n_evaluations: int


@dataclass(frozen=True, slots=True)
class CircularSearchResult:
    """Hasil pencarian rasio kecepatan k untuk orbit lingkaran (E3b-1)."""

    scenario: str
    integrator: IntegratorName
    N: int
    k_found: float
    k_low: float
    k_high: float
    bracket_width: float
    objective_value: float
    n_iterations: int
    n_evaluations: int
    simulation_result: SimulationResult


@dataclass(frozen=True, slots=True)
class EscapeSearchResult:
    """Hasil pencarian ambang lepas terukur k* untuk r_maks/r0 tertentu (E3b-2/3)."""

    scenario: str
    integrator: IntegratorName
    N: int
    r_max_factor: float
    r_max: float
    t_end_s: float
    t_end_factor: float
    k_found: float
    k_low: float
    k_high: float
    bracket_width: float
    n_iterations: int
    n_evaluations: int
    simulation_result: SimulationResult


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Konfigurasi eksperimen lengkap berisi metadata dan daftar RunSpec/SearchSpec tervalidasi."""

    id: str
    description: str
    run_specs: tuple[RunSpec, ...]
    search_specs: tuple[SearchSpec, ...] = ()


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


def _resolve_scenario_arg(scenario: Scenario | str) -> Scenario:
    return get_scenario(scenario) if isinstance(scenario, str) else scenario


def _validate_search_bracket(low: float, high: float, tol: float, max_iter: int) -> tuple[float, float, float, int]:
    if isinstance(low, bool) or isinstance(high, bool) or isinstance(tol, bool):
        raise TypeError("Batas bracket dan toleransi pencarian harus berupa angka, bukan bool.")
    lo = float(low)
    hi = float(high)
    tol_val = float(tol)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError(f"Selang pencarian tidak valid: [{low!r}, {high!r}] (harus lo < hi).")
    if not (math.isfinite(tol_val) and tol_val > 0.0):
        raise ValueError(f"Toleransi pencarian harus positif dan berhingga, diterima {tol!r}.")
    max_it = _parse_positive_int("max_iter", max_iter)
    return lo, hi, tol_val, max_it


def golden_section_minimize(
    func: Callable[[float], float],
    low: float,
    high: float,
    *,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> GoldenSectionResult:
    """Minimalkan fungsi unimodal pada [low, high] memakai golden-section search."""
    a, b, tol_val, max_it = _validate_search_bracket(low, high, tol, max_iter)
    inv_phi = _GOLDEN_INV_PHI
    inv_phi2 = 1.0 - inv_phi

    span = b - a
    c = a + inv_phi2 * span
    d = a + inv_phi * span
    fc = float(func(c))
    fd = float(func(d))
    if not (math.isfinite(fc) and math.isfinite(fd)):
        raise ValueError("Nilai fungsi objektif golden-section harus berhingga.")
    n_eval = 2
    n_iter = 0

    while (b - a) > tol_val:
        if n_iter >= max_it:
            raise RuntimeError(
                f"Golden-section search tidak konvergen dalam {max_it} iterasi "
                f"(lebar={b - a:.3e}, tol={tol_val:.3e})."
            )
        n_iter += 1
        if fc <= fd:
            b = d
            d = c
            fd = fc
            c = b - inv_phi * (b - a)
            fc = float(func(c))
            if not math.isfinite(fc):
                raise ValueError("Nilai fungsi objektif golden-section harus berhingga.")
        else:
            a = c
            c = d
            fc = fd
            d = a + inv_phi * (b - a)
            fd = float(func(d))
            if not math.isfinite(fd):
                raise ValueError("Nilai fungsi objektif golden-section harus berhingga.")
        n_eval += 1

    x_min, f_min = (c, fc) if fc <= fd else (d, fd)
    return GoldenSectionResult(
        x_min=x_min,
        f_min=f_min,
        x_low=a,
        x_high=b,
        bracket_width=b - a,
        n_iterations=n_iter,
        n_evaluations=n_eval,
    )


def bisection_threshold(
    predicate: Callable[[float], bool],
    low: float,
    high: float,
    *,
    tol: float = 1e-7,
    max_iter: int = 200,
) -> BisectionResult:
    """Temukan titik transisi predicate False -> True pada [low, high] dengan biseksi."""
    a, b, tol_val, max_it = _validate_search_bracket(low, high, tol, max_iter)
    pred_low = bool(predicate(a))
    pred_high = bool(predicate(b))
    n_eval = 2
    if pred_low or not pred_high:
        raise ValueError(
            "Bracket biseksi harus memenuhi predicate(low)=False dan predicate(high)=True, "
            f"diterima low={a}->{pred_low}, high={b}->{pred_high}."
        )

    n_iter = 0
    while (b - a) > tol_val:
        if n_iter >= max_it:
            raise RuntimeError(
                f"Pencarian biseksi tidak konvergen dalam {max_it} iterasi "
                f"(lebar={b - a:.3e}, tol={tol_val:.3e})."
            )
        mid = 0.5 * (a + b)
        if mid == a or mid == b:
            break
        n_iter += 1
        n_eval += 1
        if predicate(mid):
            b = mid
        else:
            a = mid

    return BisectionResult(
        x_mid=0.5 * (a + b),
        x_low=a,
        x_high=b,
        bracket_width=b - a,
        n_iterations=n_iter,
        n_evaluations=n_eval,
    )


def escape_search_t_end_s(
    scenario: Scenario | str,
    r_max_factor: float,
    *,
    t_end_factor: float = 1.2,
) -> float:
    """Hitung batas waktu t_akhir = t_end_factor * 0.5 * T_orbit pada k*_ana(r_maks)."""
    scen = _resolve_scenario_arg(scenario)
    factor = _parse_positive_float("r_max_factor", r_max_factor)
    if factor <= 1.0:
        raise ValueError(f"r_max_factor harus > 1.0, diterima {factor}.")
    horizon_factor = _parse_positive_float("t_end_factor", t_end_factor)

    a_star = 0.5 * scen.r0 * (1.0 + factor)
    half_period = math.pi * a_star * math.sqrt(a_star / scen.GM)
    return horizon_factor * half_period


def search_circular_k(
    scenario: Scenario | str,
    *,
    N: int,
    integrator: str = DEFAULT_INTEGRATOR,
    k_bracket: tuple[float, float] = (0.9, 1.1),
    tol: float = 1e-8,
    ref_periods: float | None = None,
    t_end_s: float | None = None,
    r_max_factor: float = DEFAULT_R_MAX_FACTOR,
    max_iter: int = 200,
) -> CircularSearchResult:
    """Cari rasio kecepatan k orbit lingkaran (E3b-1) dengan golden-section search."""
    scen = _resolve_scenario_arg(scenario)
    n_val = _parse_positive_int("N", N)
    integ_spec = get_integrator(integrator)
    r_max_f = _parse_positive_float("r_max_factor", r_max_factor)
    if r_max_f <= 1.0:
        raise ValueError(f"r_max_factor harus > 1.0, diterima {r_max_f}.")

    if ref_periods is not None and t_end_s is not None:
        raise ValueError("Tentukan paling banyak satu antara 'ref_periods' atau 't_end_s'.")
    resolved_ref: float | None = None
    resolved_t_end: float | None = None
    if t_end_s is not None:
        resolved_t_end = _parse_positive_float("t_end_s", t_end_s)
    else:
        resolved_ref = 2.0 if ref_periods is None else _parse_positive_float("ref_periods", ref_periods)

    k_lo, k_hi, tol_val, max_it = _validate_search_bracket(
        k_bracket[0], k_bracket[1], tol, max_iter
    )
    if k_lo <= 0.0:
        raise ValueError(f"Batas bawah k_bracket harus > 0, diterima {k_lo}.")

    def _radial_span(k_val: float) -> float:
        ic = make_initial_condition(scen, k=k_val)
        sim = simulate(
            ic,
            N=n_val,
            integrator=integ_spec.id,
            ref_periods=resolved_ref,
            t_end_s=resolved_t_end,
            r_max_factor=r_max_f,
            output_stride=1,
        )
        r_arr = np.hypot(sim.x, sim.y)
        return float((np.max(r_arr) - np.min(r_arr)) / scen.r0)

    gs = golden_section_minimize(_radial_span, k_lo, k_hi, tol=tol_val, max_iter=max_it)
    final_sim = simulate(
        make_initial_condition(scen, k=gs.x_min),
        N=n_val,
        integrator=integ_spec.id,
        ref_periods=resolved_ref,
        t_end_s=resolved_t_end,
        r_max_factor=r_max_f,
        output_stride=None,
    )
    return CircularSearchResult(
        scenario=scen.name,
        integrator=integ_spec.id,
        N=n_val,
        k_found=gs.x_min,
        k_low=gs.x_low,
        k_high=gs.x_high,
        bracket_width=gs.bracket_width,
        objective_value=gs.f_min,
        n_iterations=gs.n_iterations,
        n_evaluations=gs.n_evaluations,
        simulation_result=final_sim,
    )


def search_escape_threshold_k(
    scenario: Scenario | str,
    *,
    N: int,
    r_max_factor: float = DEFAULT_R_MAX_FACTOR,
    integrator: str = DEFAULT_INTEGRATOR,
    k_bracket: tuple[float, float] = (1.3, 1.5),
    tol: float = 1e-7,
    t_end_factor: float = 1.2,
    max_iter: int = 200,
) -> EscapeSearchResult:
    """Cari ambang lepas terukur k* (E3b-2/3) memakai biseksi dengan deteksi apocenter."""
    scen = _resolve_scenario_arg(scenario)
    n_val = _parse_positive_int("N", N)
    integ_spec = get_integrator(integrator)
    r_max_f = _parse_positive_float("r_max_factor", r_max_factor)
    if r_max_f <= 1.0:
        raise ValueError(f"r_max_factor harus > 1.0, diterima {r_max_f}.")
    t_factor = _parse_positive_float("t_end_factor", t_end_factor)

    k_lo, k_hi, tol_val, max_it = _validate_search_bracket(
        k_bracket[0], k_bracket[1], tol, max_iter
    )
    if k_lo <= 0.0:
        raise ValueError(f"Batas bawah k_bracket harus > 0, diterima {k_lo}.")

    t_end_s = escape_search_t_end_s(scen, r_max_f, t_end_factor=t_factor)

    def _escapes(k_val: float) -> bool:
        ic = make_initial_condition(scen, k=k_val)
        sim = simulate(
            ic,
            N=n_val,
            integrator=integ_spec.id,
            t_end_s=t_end_s,
            r_max_factor=r_max_f,
            stop_at_apocenter=True,
            output_stride=_PROBE_LARGE_STRIDE,
        )
        return sim.termination_reason == "escaped"

    bs = bisection_threshold(_escapes, k_lo, k_hi, tol=tol_val, max_iter=max_it)
    final_sim = simulate(
        make_initial_condition(scen, k=bs.x_mid),
        N=n_val,
        integrator=integ_spec.id,
        t_end_s=t_end_s,
        r_max_factor=r_max_f,
        stop_at_apocenter=True,
        output_stride=None,
    )
    return EscapeSearchResult(
        scenario=scen.name,
        integrator=integ_spec.id,
        N=n_val,
        r_max_factor=r_max_f,
        r_max=r_max_f * scen.r0,
        t_end_s=t_end_s,
        t_end_factor=t_factor,
        k_found=bs.x_mid,
        k_low=bs.x_low,
        k_high=bs.x_high,
        bracket_width=bs.bracket_width,
        n_iterations=bs.n_iterations,
        n_evaluations=bs.n_evaluations,
        simulation_result=final_sim,
    )


def _format_rmax_token(r_max_factor: float) -> str:
    if r_max_factor.is_integer():
        return str(int(r_max_factor))
    return f"{r_max_factor:g}".replace(".", "p").replace("-", "m")


def _parse_k_bracket(raw: object) -> tuple[float, float]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"Field 'k_bracket' harus berupa daftar [k_low, k_high], diterima {raw!r}.")
    k_lo = _parse_positive_float("k_bracket[0]", raw[0])
    k_hi = _parse_positive_float("k_bracket[1]", raw[1])
    if k_lo >= k_hi:
        raise ValueError(f"k_bracket harus memenuhi k_low < k_high, diterima [{k_lo}, {k_hi}].")
    return (k_lo, k_hi)


def _merge_search_block(
    defaults: dict[str, object],
    override_raw: object,
    index: int,
) -> dict[str, object]:
    override = _as_str_dict(override_raw, f"searches[{index}]")
    unknown = set(override.keys()) - _ALLOWED_SEARCH_BLOCK_KEYS
    if unknown:
        raise ValueError(f"Kunci tidak dikenal pada searches[{index}]: {sorted(unknown)}.")

    if "integrator" in override and "integrators" in override:
        raise ValueError(
            f"searches[{index}] tidak boleh menentukan 'integrator' dan 'integrators' bersamaan."
        )
    if "scenario" in override and "scenarios" in override:
        raise ValueError(
            f"searches[{index}] tidak boleh menentukan 'scenario' dan 'scenarios' bersamaan."
        )

    merged = dict(defaults)
    if "integrator" in override or "integrators" in override:
        merged.pop("integrator", None)
        merged.pop("integrators", None)
    if "scenario" in override or "scenarios" in override:
        merged.pop("scenario", None)
        merged.pop("scenarios", None)

    merged.update(override)
    return merged


def _expand_search_block(
    exp_id: str,
    block: dict[str, object],
    index: int,
    seen_search_keys: set[tuple[str, str, IntegratorName, int, float, bool]],
    seen_run_keys: set[tuple[str, str, IntegratorName, int]],
) -> list[SearchSpec]:
    label = f"searches[{index}]"
    sub_id = _require_nonempty_str(block, "id", label)
    if not _SAFE_ID_RE.fullmatch(sub_id):
        raise ValueError(
            f"ID sub-eksperimen pencarian harus memuat [A-Za-z0-9_-], diterima {sub_id!r}."
        )
    kind_str = _require_nonempty_str(block, "kind", label)
    if kind_str not in _VALID_SEARCH_KINDS:
        raise ValueError(
            f"Nilai 'kind' tidak dikenal pada {label}: {kind_str!r}. "
            f"Pilihan tersedia: {sorted(_VALID_SEARCH_KINDS)}."
        )
    kind = cast(SearchKind, kind_str)

    if "N" not in block:
        raise ValueError(f"{label} wajib menyertakan 'N'.")
    if "k_bracket" not in block:
        raise ValueError(f"{label} wajib menyertakan 'k_bracket'.")
    if "tol" not in block:
        raise ValueError(f"{label} wajib menyertakan 'tol'.")

    scenarios = _parse_scenarios(block)
    integrators = _parse_integrators(block)
    n_vals = [_parse_positive_int("N", item) for item in _as_list(block["N"], "N")]
    k_bracket = _parse_k_bracket(block["k_bracket"])
    tol = _parse_positive_float("tol", block["tol"])
    if tol >= (k_bracket[1] - k_bracket[0]):
        raise ValueError(
            f"Toleransi pencarian tol ({tol}) harus lebih kecil daripada lebar bracket "
            f"({k_bracket[1] - k_bracket[0]})."
        )

    r_max_factors: list[float]
    if "r_max_factor" in block and block["r_max_factor"] is not None:
        r_max_factors = []
        for raw_f in _as_list(block["r_max_factor"], "r_max_factor"):
            val_f = _parse_positive_float("r_max_factor", raw_f)
            if val_f <= 1.0:
                raise ValueError(f"r_max_factor harus > 1.0, diterima {val_f}.")
            r_max_factors.append(val_f)
    elif kind == "escape_threshold":
        raise ValueError(f"{label} dengan kind='escape_threshold' wajib menyertakan 'r_max_factor'.")
    else:
        r_max_factors = [DEFAULT_R_MAX_FACTOR]

    t_end: TimeHorizon | None = None
    t_end_factor: float | None = None
    if kind == "circular":
        if block.get("t_end_factor") is not None:
            raise ValueError(f"{label} dengan kind='circular' tidak mendukung 't_end_factor'.")
        if "t_end" not in block:
            raise ValueError(f"{label} dengan kind='circular' wajib menyertakan 't_end'.")
        t_end = _parse_t_end(block["t_end"])
        if t_end.unit == "orbits":
            raise ValueError(
                f"{label}: satuan 'orbits' tidak berlaku pada pencarian circular (k berubah)."
            )
    else:
        if block.get("t_end") is not None:
            raise ValueError(
                f"{label} dengan kind='escape_threshold' memakai 't_end_factor', bukan 't_end'."
            )
        t_end_factor = (
            1.2
            if block.get("t_end_factor") is None
            else _parse_positive_float("t_end_factor", block["t_end_factor"])
        )

    richardson_n: int | None = None
    if block.get("richardson_N") is not None:
        richardson_n = _parse_positive_int("richardson_N", block["richardson_N"])
        for n_val in n_vals:
            is_valid_pair = richardson_n == 2 * n_val or (
                n_val % 2 == 0 and richardson_n == n_val // 2
            )
            if not is_valid_pair:
                raise ValueError(
                    f"{label}: richardson_N ({richardson_n}) harus berupa 2*N atau N/2 "
                    f"terhadap N ({n_val})."
                )
            if richardson_n in n_vals:
                raise ValueError(
                    f"{label}: richardson_N ({richardson_n}) sudah ada di daftar N."
                )

    specs: list[SearchSpec] = []
    for scen in scenarios:
        for integ in integrators:
            for r_max_f in r_max_factors:
                n_entries: list[tuple[int, bool]] = [(n_val, False) for n_val in n_vals]
                if richardson_n is not None:
                    n_entries.append((richardson_n, True))

                for n_entry, is_companion in n_entries:
                    search_key = (sub_id, scen, integ, n_entry, r_max_f, is_companion)
                    if search_key in seen_search_keys:
                        raise ValueError(
                            f"Konfigurasi menghasilkan spesifikasi pencarian duplikat: {search_key!r}."
                        )
                    seen_search_keys.add(search_key)

                    run_exp_id = (
                        sub_id
                        if kind == "circular"
                        else f"{sub_id}_rmax{_format_rmax_token(r_max_f)}"
                    )
                    run_key = (run_exp_id, scen, integ, n_entry)
                    if run_key in seen_run_keys:
                        raise ValueError(
                            f"Konfigurasi pencarian menghasilkan run_id duplikat untuk {run_key!r}."
                        )
                    seen_run_keys.add(run_key)

                    specs.append(
                        SearchSpec(
                            experiment=exp_id,
                            sub_experiment=sub_id,
                            kind=kind,
                            scenario=scen,
                            integrator=integ,
                            N=n_entry,
                            k_bracket=k_bracket,
                            tol=tol,
                            r_max_factor=r_max_f,
                            t_end=t_end,
                            t_end_factor=t_end_factor,
                            is_richardson_companion=is_companion,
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

    if "runs" in root and "searches" in root:
        raise ValueError("Konfigurasi YAML tidak boleh mencampur 'runs' dan 'searches'.")

    has_searches = "searches" in root
    allowed_root = _ALLOWED_SEARCH_ROOT_KEYS if has_searches else _ALLOWED_ROOT_KEYS
    unknown_root = set(root.keys()) - allowed_root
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

    if has_searches:
        raw_searches = root["searches"]
        if not isinstance(raw_searches, list) or not raw_searches:
            raise ValueError("Field 'searches' harus berupa daftar blok pencarian yang tidak kosong.")
        defaults = {k: v for k, v in root.items() if k in _ALLOWED_SEARCH_DEFAULT_KEYS}
        seen_search_keys: set[tuple[str, str, IntegratorName, int, float, bool]] = set()
        seen_run_keys: set[tuple[str, str, IntegratorName, int]] = set()
        search_specs: list[SearchSpec] = []
        for idx, entry in enumerate(raw_searches):
            merged = _merge_search_block(defaults, entry, idx)
            search_specs.extend(
                _expand_search_block(exp_id, merged, idx, seen_search_keys, seen_run_keys)
            )
        return ExperimentConfig(
            id=exp_id,
            description=description,
            run_specs=(),
            search_specs=tuple(search_specs),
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


def _execute_search_specs(
    config: ExperimentConfig,
    *,
    data_dir: Path | str,
    git_commit: str,
    git_dirty: bool,
) -> list[RunMetadata]:
    metas: list[RunMetadata] = []
    search_records: list[SearchRecord] = []
    circ_cache: dict[tuple[object, ...], CircularSearchResult] = {}
    esc_cache: dict[tuple[object, ...], EscapeSearchResult] = {}

    for spec in config.search_specs:
        if spec.kind == "circular":
            assert spec.t_end is not None
            t_ref_val = spec.t_end.value if spec.t_end.unit == "ref_periods" else None
            t_sec_val = spec.t_end.value if spec.t_end.unit == "seconds" else None
            circ_key = (
                spec.scenario,
                spec.integrator,
                spec.N,
                spec.k_bracket,
                spec.tol,
                spec.t_end.unit,
                spec.t_end.value,
                spec.r_max_factor,
            )
            if circ_key not in circ_cache:
                circ_cache[circ_key] = search_circular_k(
                    spec.scenario,
                    N=spec.N,
                    integrator=spec.integrator,
                    k_bracket=spec.k_bracket,
                    tol=spec.tol,
                    ref_periods=t_ref_val,
                    t_end_s=t_sec_val,
                    r_max_factor=spec.r_max_factor,
                )
            circ_res = circ_cache[circ_key]
            sim_res = circ_res.simulation_result
            meta = write_run(
                spec.sub_experiment,
                sim_res,
                data_dir=data_dir,
                git_commit=git_commit,
                git_dirty=git_dirty,
            )
            metas.append(meta)
            search_records.append(
                SearchRecord(
                    sub_experiment=spec.sub_experiment,
                    kind=spec.kind,
                    scenario=meta.scenario,
                    GM=meta.GM,
                    r0=meta.r0,
                    R_central=meta.R_central,
                    integrator=meta.integrator,
                    N=meta.N,
                    dt_s=meta.dt_s,
                    r_max_factor=spec.r_max_factor,
                    r_max=meta.r_max,
                    t_end_s=meta.t_end_s,
                    t_end_factor=None,
                    ref_periods=t_ref_val,
                    k_bracket_low=spec.k_bracket[0],
                    k_bracket_high=spec.k_bracket[1],
                    tol=spec.tol,
                    k_found=circ_res.k_found,
                    k_low_final=circ_res.k_low,
                    k_high_final=circ_res.k_high,
                    bracket_width=circ_res.bracket_width,
                    objective_value=circ_res.objective_value,
                    k_found_termination=sim_res.termination_reason,
                    n_iterations=circ_res.n_iterations,
                    n_evaluations=circ_res.n_evaluations,
                    is_richardson_companion=spec.is_richardson_companion,
                    run_id=meta.run_id,
                )
            )
        else:
            assert spec.t_end_factor is not None
            esc_key = (
                spec.scenario,
                spec.integrator,
                spec.N,
                spec.r_max_factor,
                spec.k_bracket,
                spec.tol,
                spec.t_end_factor,
            )
            if esc_key not in esc_cache:
                esc_cache[esc_key] = search_escape_threshold_k(
                    spec.scenario,
                    N=spec.N,
                    r_max_factor=spec.r_max_factor,
                    integrator=spec.integrator,
                    k_bracket=spec.k_bracket,
                    tol=spec.tol,
                    t_end_factor=spec.t_end_factor,
                )
            esc_res = esc_cache[esc_key]
            sim_res = esc_res.simulation_result
            run_exp_id = f"{spec.sub_experiment}_rmax{_format_rmax_token(spec.r_max_factor)}"
            meta = write_run(
                run_exp_id,
                sim_res,
                data_dir=data_dir,
                git_commit=git_commit,
                git_dirty=git_dirty,
            )
            metas.append(meta)
            search_records.append(
                SearchRecord(
                    sub_experiment=spec.sub_experiment,
                    kind=spec.kind,
                    scenario=meta.scenario,
                    GM=meta.GM,
                    r0=meta.r0,
                    R_central=meta.R_central,
                    integrator=meta.integrator,
                    N=meta.N,
                    dt_s=meta.dt_s,
                    r_max_factor=spec.r_max_factor,
                    r_max=meta.r_max,
                    t_end_s=esc_res.t_end_s,
                    t_end_factor=esc_res.t_end_factor,
                    ref_periods=None,
                    k_bracket_low=spec.k_bracket[0],
                    k_bracket_high=spec.k_bracket[1],
                    tol=spec.tol,
                    k_found=esc_res.k_found,
                    k_low_final=esc_res.k_low,
                    k_high_final=esc_res.k_high,
                    bracket_width=esc_res.bracket_width,
                    objective_value=None,
                    k_found_termination=sim_res.termination_reason,
                    n_iterations=esc_res.n_iterations,
                    n_evaluations=esc_res.n_evaluations,
                    is_richardson_companion=spec.is_richardson_companion,
                    run_id=meta.run_id,
                )
            )

    batch = build_search_batch(
        config.id,
        config.description,
        search_records,
        git_commit=git_commit,
        git_dirty=git_dirty,
    )
    write_search_batch(batch, data_dir=data_dir)
    return metas


def run_experiment(
    config_or_path: ExperimentConfig | Path | str,
    *,
    data_dir: Path | str = Path("data"),
) -> list[RunMetadata]:
    """Jalankan seluruh run atau pencarian dalam satu konfigurasi dan tulis data mentah."""
    config = (
        config_or_path
        if isinstance(config_or_path, ExperimentConfig)
        else load_experiment_config(config_or_path)
    )

    git_commit, git_dirty = get_git_provenance()
    if config.search_specs:
        return _execute_search_specs(
            config,
            data_dir=data_dir,
            git_commit=git_commit,
            git_dirty=git_dirty,
        )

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
    "BisectionResult",
    "CircularSearchResult",
    "EscapeSearchResult",
    "ExperimentConfig",
    "GoldenSectionResult",
    "HorizonUnit",
    "RunSpec",
    "SearchSpec",
    "TimeHorizon",
    "bisection_threshold",
    "escape_search_t_end_s",
    "golden_section_minimize",
    "load_experiment_config",
    "run_experiment",
    "search_circular_k",
    "search_escape_threshold_k",
]
