"""Typed SI parameter dataclasses and YAML configuration loader."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import yaml

HeatTransferMode = Literal["isothermal", "adiabatic", "wall_heated"]

# Universal gas constant [J/(mol*K)], CODATA 2018 exact value.
R_GAS: float = 8.314462618
# Standard pressure for gas-phase thermochemistry [Pa].
P_STD_PA: float = 1.0e5
# STP reference conditions for GHSV conversion (0 C, 1 atm).
T_STP_K: float = 273.15
P_STP_PA: float = 101325.0


@dataclass(frozen=True)
class ReactorParams:
    """Geometry, bed voidage, and heat-transfer parameters for a tubular PBR."""

    length_m: float = 0.30  # [m] catalyst bed length [PARAMETER_ASSUMPTION]
    inner_diameter_m: float = 0.0254  # [m] tube inner diameter [PARAMETER_ASSUMPTION]
    void_fraction: float = 0.40  # [-] bed porosity
    wall_heat_coeff_w_m2k: float = 180.0  # [W/(m^2*K)] overall wall U [PARAMETER_ASSUMPTION]
    heat_transfer_mode: HeatTransferMode = "wall_heated"
    n_axial_nodes: int = 61  # [-] axial nodes for a(z, t) profile

    def __post_init__(self) -> None:
        if self.length_m <= 0.0 or self.inner_diameter_m <= 0.0:
            raise ValueError("Reactor length and inner diameter must be positive.")
        if not (0.1 < self.void_fraction < 0.9):
            raise ValueError("Bed void_fraction must lie in (0.1, 0.9).")
        if self.wall_heat_coeff_w_m2k < 0.0:
            raise ValueError("wall_heat_coeff_w_m2k must be non-negative.")
        if self.heat_transfer_mode not in ("isothermal", "adiabatic", "wall_heated"):
            raise ValueError(f"Invalid heat_transfer_mode: {self.heat_transfer_mode}")
        if self.n_axial_nodes < 5:
            raise ValueError("n_axial_nodes must be >= 5.")

    @property
    def cross_section_m2(self) -> float:
        """Tube cross-sectional area [m^2]."""
        import math

        return 0.25 * math.pi * self.inner_diameter_m**2

    @property
    def bed_volume_m3(self) -> float:
        """Packed catalyst bed volume [m^3]."""
        return self.cross_section_m2 * self.length_m


@dataclass(frozen=True)
class CatalystParams:
    """Catalyst pellet properties and reaction-network flag."""

    particle_diameter_m: float = 0.0020  # [m] pellet diameter [PARAMETER_ASSUMPTION]
    bulk_density_kg_m3: float = 1100.0  # [kg_cat/m^3_bed] [PARAMETER_ASSUMPTION]
    include_methanation: bool = True

    def __post_init__(self) -> None:
        if self.particle_diameter_m <= 0.0 or self.bulk_density_kg_m3 <= 0.0:
            raise ValueError("Particle diameter and bulk density must be positive.")


@dataclass(frozen=True)
class KineticParams:
    """Reversible power-law / water-inhibited kinetic parameters (T_ref = 923.15 K)."""

    ref_temperature_k: float = 923.15  # [K] 650 C reference temperature
    k_rwgs_ref: float = 0.036  # [mol/(kg_cat*s*bar^(alpha+beta))] [PARAMETER_ASSUMPTION]
    ea_rwgs_j_mol: float = 72000.0  # [J/mol] rWGS apparent E_a (lit. 60-85 kJ/mol)
    alpha_co2_rwgs: float = 1.0  # [-] CO2 order (H2-rich Cu/oxide redox limit)
    beta_h2_rwgs: float = 0.35  # [-] H2 order [PARAMETER_ASSUMPTION]
    k_h2o_inh_bar1: float = 0.80  # [bar^-1] water adsorption inhibition [PARAMETER_ASSUMPTION]
    k_meth_ref: float = 0.0016  # [mol/(kg_cat*s*bar^(alpha+beta))] [PARAMETER_ASSUMPTION]
    ea_meth_j_mol: float = 48000.0  # [J/mol] effective competing methanation E_a
    alpha_co2_meth: float = 0.50  # [-] CO2 order for methanation [PARAMETER_ASSUMPTION]
    beta_h2_meth: float = 0.50  # [-] H2 order for methanation [PARAMETER_ASSUMPTION]

    def __post_init__(self) -> None:
        if self.ref_temperature_k <= 0.0:
            raise ValueError("ref_temperature_k must be positive.")
        if self.k_rwgs_ref < 0.0 or self.k_meth_ref < 0.0:
            raise ValueError("Rate constants must be non-negative.")
        if self.ea_rwgs_j_mol < 0.0 or self.ea_meth_j_mol < 0.0:
            raise ValueError("Activation energies must be non-negative.")
        if self.k_h2o_inh_bar1 < 0.0:
            raise ValueError("k_h2o_inh_bar1 must be non-negative.")

    @property
    def k0_rwgs(self) -> float:
        """Arrhenius pre-exponential factor for rWGS."""
        import math

        return self.k_rwgs_ref * math.exp(self.ea_rwgs_j_mol / (R_GAS * self.ref_temperature_k))


@dataclass(frozen=True)
class DeactivationParams:
    """Power-law activity decay da/dt = -k_d(T) * a^order (order 1=sintering, 2=coking)."""

    order: float = 1.0  # [-] 1.0 = sintering-like; 2.0 = coking-like
    ref_temperature_k: float = 923.15  # [K]
    kd_ref_h1: float = 3.5e-4  # [h^-1] reference decay rate at 650 C [PARAMETER_ASSUMPTION]
    ea_deact_j_mol: float = 75000.0  # [J/mol] [PARAMETER_ASSUMPTION]
    total_tos_h: float = 1000.0  # [h]
    n_tos_steps: int = 51  # [-]

    def __post_init__(self) -> None:
        if self.order < 0.0:
            raise ValueError("Deactivation order must be non-negative.")
        if self.ref_temperature_k <= 0.0 or self.kd_ref_h1 < 0.0 or self.ea_deact_j_mol < 0.0:
            raise ValueError("Deactivation parameters must be positive/non-negative.")
        if self.total_tos_h < 0.0 or self.n_tos_steps < 2:
            raise ValueError("total_tos_h must be >= 0 and n_tos_steps >= 2.")


@dataclass(frozen=True)
class FeedParams:
    """Reactor inlet and furnace-wall boundary conditions."""

    temperature_in_c: float = 650.0  # [C]
    wall_temperature_c: float = 650.0  # [C]
    pressure_bar: float = 3.0  # [bar] absolute inlet pressure
    ghsv_h1: float = 14000.0  # [h^-1] STP gas hourly space velocity
    h2_co2_ratio: float = 2.5  # [-] molar H2/CO2 ratio
    n2_fraction: float = 0.0  # [-] inert mole fraction

    def __post_init__(self) -> None:
        if self.temperature_in_c < 100.0 or self.wall_temperature_c < 100.0:
            raise ValueError("Temperatures must be >= 100 C for gas-phase rWGS operation.")
        if self.pressure_bar <= 0.0 or self.ghsv_h1 <= 0.0 or self.h2_co2_ratio <= 0.0:
            raise ValueError("pressure_bar, ghsv_h1, and h2_co2_ratio must be positive.")
        if not (0.0 <= self.n2_fraction < 0.99):
            raise ValueError("n2_fraction must lie in [0, 0.99).")

    @property
    def temperature_in_k(self) -> float:
        """Inlet temperature [K]."""
        return self.temperature_in_c + 273.15

    @property
    def wall_temperature_k(self) -> float:
        """Furnace wall temperature [K]."""
        return self.wall_temperature_c + 273.15

    @property
    def pressure_pa(self) -> float:
        """Inlet pressure [Pa]."""
        return self.pressure_bar * 1.0e5

    def molar_feed_rates(self, bed_volume_m3: float) -> tuple[float, float]:
        """Compute total molar feed rate and CO2 inlet rate [mol/s] from STP GHSV."""
        q_stp_m3_s = (self.ghsv_h1 / 3600.0) * bed_volume_m3
        f_total = (P_STP_PA * q_stp_m3_s) / (R_GAS * T_STP_K)
        f_react = f_total * (1.0 - self.n2_fraction)
        f_co2 = f_react / (1.0 + self.h2_co2_ratio)
        return f_total, f_co2


@dataclass(frozen=True)
class SimulationConfig:
    """Complete simulation configuration bundle."""

    reactor: ReactorParams
    catalyst: CatalystParams
    kinetics: KineticParams
    deactivation: DeactivationParams
    feed: FeedParams

    def with_feed(self, **kwargs: float) -> SimulationConfig:
        """Return a copy with selected feed parameters replaced."""
        return replace(self, feed=replace(self.feed, **kwargs))


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a SimulationConfig from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")
    return SimulationConfig(
        reactor=ReactorParams(**raw.get("reactor", {})),
        catalyst=CatalystParams(**raw.get("catalyst", {})),
        kinetics=KineticParams(**raw.get("kinetics", {})),
        deactivation=DeactivationParams(**raw.get("deactivation", {})),
        feed=FeedParams(**raw.get("feed", {})),
    )
