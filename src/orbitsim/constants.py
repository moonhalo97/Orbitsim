"""Konstanta fisis SI dan definisi skenario baku simulasi orbit."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

# Parameter gravitasi (GM) dan besaran panjang acuan IAU / IERS / WGS84 dalam satuan SI
GM_SUN: float = 1.32712440018e20  # m^3 s^-2 (IAU 2015)
GM_EARTH: float = 3.986004418e14  # m^3 s^-2 (IERS / WGS84)
AU: float = 1.495978707e11  # m (IAU 2012)
R_SUN: float = 6.957e8  # m, jejari nominal Matahari (IAU 2015 B3)
R_EARTH: float = 6.3781e6  # m, jejari ekuator nominal Bumi (IAU 2015 B3)
LEO_ALTITUDE: float = 400_000.0  # m, ketinggian orbit rendah Bumi (400 km)

SECONDS_PER_MINUTE: float = 60.0
SECONDS_PER_DAY: float = 86_400.0


@dataclass(frozen=True, slots=True)
class Scenario:
    """Pasangan benda pusat dan jarak awal acuan dalam satuan SI (`float64`)."""

    name: str
    GM: float
    r0: float
    R_central: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Nama skenario tidak boleh kosong.")
        for label, value in (
            ("GM", self.GM),
            ("r0", self.r0),
            ("R_central", self.R_central),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{label} harus bernilai positif dan berhingga, diterima {value!r}.")
        if self.r0 <= self.R_central:
            raise ValueError(
                f"Jarak awal r0 ({self.r0}) harus lebih besar daripada R_central ({self.R_central})."
            )

    @property
    def v_circular(self) -> float:
        """Kecepatan lingkar pada jarak awal r0 (m/s)."""
        return math.sqrt(self.GM / self.r0)

    @property
    def v_escape(self) -> float:
        """Kecepatan lepas minimum pada jarak awal r0 (m/s)."""
        return math.sqrt(2.0) * self.v_circular

    @property
    def T_ref(self) -> float:
        """Periode acuan orbit lingkaran pada jarak awal r0 (s)."""
        return 2.0 * math.pi * math.sqrt((self.r0**3) / self.GM)


SUN_EARTH = Scenario(
    name="sun_earth",
    GM=GM_SUN,
    r0=AU,
    R_central=R_SUN,
)

EARTH_LEO = Scenario(
    name="earth_leo",
    GM=GM_EARTH,
    r0=R_EARTH + LEO_ALTITUDE,
    R_central=R_EARTH,
)

SCENARIOS: Mapping[str, Scenario] = MappingProxyType(
    {
        SUN_EARTH.name: SUN_EARTH,
        EARTH_LEO.name: EARTH_LEO,
    }
)


def get_scenario(name: str) -> Scenario:
    """Ambil skenario baku dari registri berdasarkan namanya."""
    try:
        return SCENARIOS[name]
    except KeyError as exc:
        available = ", ".join(sorted(SCENARIOS))
        raise ValueError(
            f"Nama skenario tidak dikenal: {name!r}. Pilihan tersedia: {available}."
        ) from exc


__all__ = [
    "AU",
    "EARTH_LEO",
    "GM_EARTH",
    "GM_SUN",
    "LEO_ALTITUDE",
    "R_EARTH",
    "R_SUN",
    "SCENARIOS",
    "SECONDS_PER_DAY",
    "SECONDS_PER_MINUTE",
    "SUN_EARTH",
    "Scenario",
    "get_scenario",
]
