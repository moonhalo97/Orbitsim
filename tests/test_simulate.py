"""Pengujian Seam 1a untuk mesin simulasi in-memory dan validasi terhadap oracle Kepler."""

from __future__ import annotations

import math

import numpy as np
import pytest

from orbitsim.constants import EARTH_LEO, SUN_EARTH
from orbitsim.initial_conditions import make_initial_condition
from orbitsim.integrators import IntegratorName
from orbitsim.kepler import analytic_state, analytic_states
from orbitsim.physics import specific_angular_momentum, specific_energy
from orbitsim.simulate import (
    DEFAULT_MAX_OUTPUT_POINTS,
    DEFAULT_R_MAX_FACTOR,
    SimulationResult,
    simulate,
)


def _observed_order(dts: list[float], errors: list[float]) -> float:
    slope = np.polyfit(np.log10(dts), np.log10(errors), 1)[0]
    return float(slope)


def test_simulate_defaults_to_verlet_and_records_initial_and_final_state() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.0)
    result = simulate(ic, N=100, ref_periods=2)

    assert isinstance(result, SimulationResult)
    assert result.integrator == "verlet"
    assert result.N == 100
    assert result.dt_s == pytest.approx(ic.T_ref / 100.0, rel=1e-15)
    assert result.r_max == pytest.approx(DEFAULT_R_MAX_FACTOR * SUN_EARTH.r0, rel=1e-15)
    assert result.termination_reason == "t_end"
    # ref_periods=2 dengan N=100 harus menghasilkan tepat 200 langkah tanpa off-by-one
    assert result.n_steps == 200
    assert result.t_stop_s == pytest.approx(2.0 * ic.T_ref, rel=1e-14)
    assert result.output_stride == 1
    assert result.t.dtype == np.float64
    assert result.t[0] == 0.0
    assert result.x[0] == ic.x0 and result.y[0] == ic.y0
    assert result.vx[0] == ic.vx0 and result.vy[0] == ic.vy0
    assert result.t[-1] == result.t_stop_s
    assert result.t[-1] == pytest.approx(result.n_steps * result.dt_s, rel=1e-15)


def test_simulate_supports_all_time_horizon_units_equivalently() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    assert ic.T_orbit is not None

    res_orbits = simulate(ic, N=200, orbits=1)
    res_sec = simulate(ic, N=200, t_end_s=ic.T_orbit)
    res_ref = simulate(ic, N=200, ref_periods=ic.T_orbit / ic.T_ref)

    assert res_orbits.n_steps == res_sec.n_steps == res_ref.n_steps
    assert res_orbits.t_stop_s == pytest.approx(res_sec.t_stop_s, rel=1e-15)
    assert np.array_equal(res_orbits.x, res_sec.x)
    assert np.array_equal(res_orbits.x, res_ref.x)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"N": 0, "ref_periods": 1.0},
        {"N": -10, "ref_periods": 1.0},
        {"N": True, "ref_periods": 1.0},
        {"N": 100, "integrator": "unknown", "ref_periods": 1.0},
        {"N": 100},
        {"N": 100, "orbits": 1.0, "ref_periods": 1.0},
        {"N": 100, "t_end_s": 0.0},
        {"N": 100, "ref_periods": -1.0},
        {"N": 100, "t_end_s": math.nan},
        {"N": 100, "orbits": 1.0, "r_max": 10.0 * SUN_EARTH.r0, "r_max_factor": 10.0},
        {"N": 100, "orbits": 1.0, "r_max": SUN_EARTH.r0},
        {"N": 100, "orbits": 1.0, "r_max_factor": 1.0},
        {"N": 100, "orbits": 1.0, "r_max_factor": math.inf},
        {"N": 100, "orbits": 1.0, "output_stride": 0},
        {"N": 100, "orbits": 1.0, "output_stride": True},
    ],
)
def test_simulate_rejects_invalid_arguments(kwargs: dict[str, object]) -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    with pytest.raises(ValueError):
        simulate(ic, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("k", [math.sqrt(2.0), 1.6])
def test_simulate_rejects_orbits_horizon_for_unbound_trajectory(k: float) -> None:
    ic = make_initial_condition(SUN_EARTH, k=k)
    with pytest.raises(ValueError):
        simulate(ic, N=100, orbits=1.0)


def test_termination_t_end_on_bound_elliptic_orbit() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    assert ic.T_orbit is not None
    result = simulate(ic, N=200, orbits=1)

    assert result.termination_reason == "t_end"
    assert result.t_stop_s >= result.t_end_s - 1e-9 * result.dt_s
    assert result.t_stop_s < result.t_end_s + result.dt_s


def test_termination_escaped_on_hyperbolic_trajectory() -> None:
    ic = make_initial_condition(SUN_EARTH, k=1.6)
    result = simulate(ic, N=200, ref_periods=20, r_max_factor=10.0, output_stride=1)

    assert result.termination_reason == "escaped"
    assert result.n_steps < 20 * 200
    r_vals = np.hypot(result.x, result.y)
    assert r_vals[-1] > result.r_max
    assert r_vals[-2] <= result.r_max


def test_termination_collision_on_earth_leo_subcircular() -> None:
    ic = make_initial_condition(EARTH_LEO, k=0.95)
    assert ic.T_orbit is not None
    result = simulate(ic, N=400, orbits=1, output_stride=1)

    assert result.termination_reason == "collision"
    r_vals = np.hypot(result.x, result.y)
    assert r_vals[-1] < EARTH_LEO.R_central
    assert r_vals[-2] >= EARTH_LEO.R_central
    assert result.t_stop_s < 0.5 * ic.T_orbit


def test_termination_apocenter_reached_supercircular_and_subcircular_and_hyperbolic() -> None:
    # k = 1.2: mulai di perisentrum, mencapai aposentrum sekitar 0.5 T_orbit
    ic_super = make_initial_condition(SUN_EARTH, k=1.2)
    assert ic_super.T_orbit is not None
    res_super = simulate(ic_super, N=200, orbits=2, stop_at_apocenter=True, output_stride=1)
    assert res_super.termination_reason == "apocenter_reached"
    assert res_super.t_stop_s == pytest.approx(0.5 * ic_super.T_orbit, rel=0.05)
    rv_final = float(res_super.x[-1] * res_super.vx[-1] + res_super.y[-1] * res_super.vy[-1])
    assert rv_final < 0.0

    # k = 0.7: mulai di aposentrum, bergerak masuk dulu, baru mencapai aposentrum lagi ~ 1.0 T_orbit
    ic_sub = make_initial_condition(SUN_EARTH, k=0.7)
    assert ic_sub.T_orbit is not None
    res_sub = simulate(ic_sub, N=200, orbits=2, stop_at_apocenter=True, output_stride=1)
    assert res_sub.termination_reason == "apocenter_reached"
    assert 0.9 * ic_sub.T_orbit < res_sub.t_stop_s < 1.1 * ic_sub.T_orbit

    # k = 1.6 (hiperbola): tidak pernah berbalik arah, tetap berakhir escaped
    ic_hyp = make_initial_condition(SUN_EARTH, k=1.6)
    res_hyp = simulate(
        ic_hyp,
        N=200,
        ref_periods=20,
        r_max_factor=10.0,
        stop_at_apocenter=True,
    )
    assert res_hyp.termination_reason == "escaped"


def test_output_stride_auto_and_forced_and_exact_final_step() -> None:
    # 1. Stride = 1 merekam seluruh langkah
    ic_ell = make_initial_condition(SUN_EARTH, k=1.2)
    res_full = simulate(ic_ell, N=100, orbits=1, output_stride=1)
    assert res_full.output_stride == 1
    assert res_full.t.size == res_full.n_steps + 1
    assert np.allclose(np.diff(res_full.t), res_full.dt_s, rtol=1e-12)

    # 2. Stride otomatis pada run panjang (12.000 langkah) membatasi baris <= 5000
    res_long = simulate(ic_ell, N=200, ref_periods=60)
    assert res_long.n_steps == 12_000
    assert res_long.output_stride == 3
    assert res_long.t.size <= DEFAULT_MAX_OUTPUT_POINTS
    assert res_long.t[0] == 0.0
    assert res_long.t[-1] == res_long.t_stop_s
    assert bool(np.all(np.diff(res_long.t) > 0.0))

    # 3. Langkah terakhir tidak habis dibagi stride pada t_end tetap tercatat tanpa duplikasi
    res_rem = simulate(ic_ell, N=200, orbits=1, output_stride=7)
    assert res_rem.n_steps % 7 != 0
    assert res_rem.t[-1] == res_rem.t_stop_s
    assert res_rem.t[-1] > res_rem.t[-2]
    res_rem_full = simulate(ic_ell, N=200, orbits=1, output_stride=1)
    assert res_rem.x[-1] == res_rem_full.x[-1]
    assert res_rem.y[-1] == res_rem_full.y[-1]

    # 4. Langkah terakhir saat berhenti dini (collision) dengan stride > 1 tetap tepat
    ic_col = make_initial_condition(EARTH_LEO, k=0.95)
    res_col_strided = simulate(ic_col, N=400, orbits=1, output_stride=7)
    assert res_col_strided.termination_reason == "collision"
    assert res_col_strided.t[-1] == res_col_strided.t_stop_s
    r_col_end = math.hypot(float(res_col_strided.x[-1]), float(res_col_strided.y[-1]))
    assert r_col_end < EARTH_LEO.R_central


@pytest.mark.parametrize(
    ("integrator", "expected_order", "n_values"),
    [
        ("euler", 1.0, (500, 650, 800)),
        ("euler_cromer", 1.0, (100, 200, 400, 800)),
        ("verlet", 2.0, (100, 200, 400, 800)),
        ("rk4", 4.0, (100, 200, 400, 800)),
    ],
)
def test_seam_1a_mini_convergence_elliptic_full_orbit_max_error(
    integrator: IntegratorName,
    expected_order: float,
    n_values: tuple[int, ...],
) -> None:
    """Uji konvergensi mini k=1.2, 1 T_orbit, N <= 800 dengan galat posisi maks sepanjang orbit."""
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    a_abs = abs(ic.a)
    dts: list[float] = []
    max_errs: list[float] = []

    for n_steps_ref in n_values:
        res = simulate(ic, N=n_steps_ref, integrator=integrator, orbits=1.0, output_stride=1)
        assert res.termination_reason == "t_end"
        xa, ya, _, _ = analytic_states(ic, res.t)
        rel_pos_err = np.hypot(res.x - xa, res.y - ya) / a_abs
        dts.append(res.dt_s)
        max_errs.append(float(np.max(rel_pos_err)))

    p = _observed_order(dts, max_errs)
    assert p == pytest.approx(expected_order, abs=0.15)


@pytest.mark.parametrize(
    ("integrator", "expected_order", "n_values", "orbits"),
    [
        ("euler", 1.0, (500, 650, 800), 1.0),
        ("verlet", 2.0, (100, 200, 400, 800), 1.0),
        ("rk4", 4.0, (100, 200, 400, 800), 1.0),
        ("euler", 1.0, (200, 400, 800), 0.5),
        ("euler_cromer", 1.0, (100, 200, 400, 800), 0.5),
        ("verlet", 2.0, (100, 200, 400, 800), 0.5),
        ("rk4", 4.0, (100, 200, 400, 800), 0.5),
    ],
)
def test_seam_1a_mini_convergence_elliptic_endpoint_global_error(
    integrator: IntegratorName,
    expected_order: float,
    n_values: tuple[int, ...],
    orbits: float,
) -> None:
    """Uji konvergensi galat global akhir |r_num(t_stop) - r_ana(t_stop)| / |a| untuk elips.

    Catatan: pada tepat 1 T_orbit dari apsis, Euler-Cromer berkonjugasi dengan Verlet
    sehingga galat akhir mengalami superkonvergensi (p ~ 2); orde global 1-nya diuji di
    0.5 T_orbit, maksimum sepanjang 1 T_orbit, dan lintasan hiperbola.
    """
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    a_abs = abs(ic.a)
    dts: list[float] = []
    end_errs: list[float] = []

    for n_steps_ref in n_values:
        res = simulate(ic, N=n_steps_ref, integrator=integrator, orbits=orbits)
        assert res.termination_reason == "t_end"
        ana = analytic_state(ic, res.t_stop_s)
        e_glob = math.hypot(float(res.x[-1]) - ana.x, float(res.y[-1]) - ana.y) / a_abs
        dts.append(res.dt_s)
        end_errs.append(e_glob)

    p = _observed_order(dts, end_errs)
    assert p == pytest.approx(expected_order, abs=0.15)


@pytest.mark.parametrize(
    ("integrator", "expected_order"),
    [
        ("euler", 1.0),
        ("euler_cromer", 1.0),
        ("verlet", 2.0),
        ("rk4", 4.0),
    ],
)
def test_seam_1a_mini_convergence_hyperbolic_endpoint_global_error(
    integrator: IntegratorName,
    expected_order: float,
) -> None:
    """Uji konvergensi galat global akhir lintasan hiperbola k=1.6 selama 2 T_acuan."""
    ic = make_initial_condition(SUN_EARTH, k=1.6)
    a_abs = abs(ic.a)
    dts: list[float] = []
    end_errs: list[float] = []

    for n_steps_ref in (100, 200, 400, 800):
        res = simulate(ic, N=n_steps_ref, integrator=integrator, ref_periods=2.0)
        assert res.termination_reason == "t_end"
        ana = analytic_state(ic, res.t_stop_s)
        e_glob = math.hypot(float(res.x[-1]) - ana.x, float(res.y[-1]) - ana.y) / a_abs
        dts.append(res.dt_s)
        end_errs.append(e_glob)

    p = _observed_order(dts, end_errs)
    assert p == pytest.approx(expected_order, abs=0.15)


def test_seam_1a_multi_orbit_conservation_and_energy_drift() -> None:
    """Verifikasi kekekalan h < 1e-12 untuk Verlet & Euler-Cromer serta drift Euler & RK4."""
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    assert ic.T_orbit is not None
    gm = SUN_EARTH.GM
    eps_abs = abs(ic.eps0)

    results = {
        name: simulate(ic, N=100, integrator=name, orbits=10.0, output_stride=1)
        for name in ("euler", "euler_cromer", "verlet", "rk4")
    }

    for res in results.values():
        assert res.termination_reason == "t_end"

    def _rel_errors(res: SimulationResult) -> tuple[np.ndarray, np.ndarray]:
        eps = specific_energy(res.x, res.y, res.vx, res.vy, gm)
        h = specific_angular_momentum(res.x, res.y, res.vx, res.vy)
        de = (eps - ic.eps0) / eps_abs
        dh = (h - ic.h0) / ic.h0
        return de, dh

    de_verlet, dh_verlet = _rel_errors(results["verlet"])
    de_ec, dh_ec = _rel_errors(results["euler_cromer"])
    de_euler, dh_euler = _rel_errors(results["euler"])
    de_rk4, dh_rk4 = _rel_errors(results["rk4"])

    # 1. Verlet dan Euler-Cromer mengekalkan momentum sudut spesifik hingga < 1e-12
    assert float(np.max(np.abs(dh_verlet))) < 1e-12
    assert float(np.max(np.abs(dh_ec))) < 1e-12

    # 2. Integrator simplektik (Verlet & Euler-Cromer) tidak menunjukkan drift energi sekuler
    t_verlet = results["verlet"].t
    first_mask = t_verlet <= 2.0 * ic.T_orbit
    last_mask = t_verlet >= 8.0 * ic.T_orbit
    assert float(np.max(np.abs(de_verlet[last_mask]))) <= 2.0 * float(
        np.max(np.abs(de_verlet[first_mask]))
    )
    t_ec = results["euler_cromer"].t
    ec_first = t_ec <= 2.0 * ic.T_orbit
    ec_last = t_ec >= 8.0 * ic.T_orbit
    assert float(np.max(np.abs(de_ec[ec_last]))) <= 2.0 * float(np.max(np.abs(de_ec[ec_first])))

    # 3. Euler eksplisit mengalami pertumbuhan energi positif masif & tidak mengekalkan h
    max_de_verlet_all = float(np.max(np.abs(de_verlet)))
    assert float(de_euler[-1]) > 0.0
    assert float(de_euler[-1]) > 10.0 * max_de_verlet_all
    assert float(np.max(np.abs(dh_euler))) > 1e-2

    # 4. RK4 menunjukkan drift energi sekuler (kemiringan |de| > 0) dan tidak mengekalkan h tepat
    t_rk4 = results["rk4"].t
    drift_slope = float(np.polyfit(t_rk4 / ic.T_orbit, np.abs(de_rk4), 1)[0])
    assert drift_slope > 0.0
    rk4_first = float(np.max(np.abs(de_rk4[t_rk4 <= 2.0 * ic.T_orbit])))
    rk4_last = float(np.max(np.abs(de_rk4[t_rk4 >= 8.0 * ic.T_orbit])))
    assert rk4_last > 2.0 * rk4_first
    assert float(np.max(np.abs(dh_rk4))) > 1e-12


@pytest.mark.parametrize("integrator", ["verlet", "euler_cromer"])
def test_seam_1a_twenty_orbit_angular_momentum_conservation(integrator: IntegratorName) -> None:
    """Pastikan kekekalan h < 1e-12 bertahan hingga 20 orbit dengan auto-stride."""
    ic = make_initial_condition(SUN_EARTH, k=1.2)
    res = simulate(ic, N=200, integrator=integrator, orbits=20.0)
    assert res.termination_reason == "t_end"
    h = specific_angular_momentum(res.x, res.y, res.vx, res.vy)
    max_dh = float(np.max(np.abs(h - ic.h0)) / ic.h0)
    assert max_dh < 1e-12
