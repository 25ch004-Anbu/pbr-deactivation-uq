"""1D non-isothermal rWGS packed-bed reactor simulator with deactivation and UQ."""

from pbr_deactivation_uq.data_loader import (
    ExperimentalDataset,
    SyntheticCampaign,
    generate_synthetic_campaign,
    load_experimental_csv,
    split_campaign,
)
from pbr_deactivation_uq.params import (
    CatalystParams,
    DeactivationParams,
    FeedParams,
    KineticParams,
    ReactorParams,
    SimulationConfig,
    load_config,
)
from pbr_deactivation_uq.pbr_solver import (
    AxialProfile,
    DeactivationResult,
    atom_balances,
    solve_deactivation_tos,
    solve_steady_state,
)
from pbr_deactivation_uq.thermo_kinetics import (
    SPECIES,
    coupled_equilibrium,
    ergun_dp_dz,
    keq_meth,
    keq_meth_xu_froment,
    keq_rwgs,
    keq_rwgs_moe,
    reaction_enthalpy,
    reaction_gibbs,
    reaction_rates,
    rwgs_equilibrium_conversion,
)
from pbr_deactivation_uq.uq_sensitivity import (
    SobolResult,
    UQCoverageResult,
    run_sobol_sensitivity,
    run_uq_coverage_analysis,
)

__all__ = [
    "SPECIES",
    "AxialProfile",
    "CatalystParams",
    "DeactivationParams",
    "DeactivationResult",
    "ExperimentalDataset",
    "FeedParams",
    "KineticParams",
    "ReactorParams",
    "SimulationConfig",
    "SobolResult",
    "SyntheticCampaign",
    "UQCoverageResult",
    "atom_balances",
    "coupled_equilibrium",
    "ergun_dp_dz",
    "generate_synthetic_campaign",
    "keq_meth",
    "keq_meth_xu_froment",
    "keq_rwgs",
    "keq_rwgs_moe",
    "load_config",
    "load_experimental_csv",
    "reaction_enthalpy",
    "reaction_gibbs",
    "reaction_rates",
    "run_sobol_sensitivity",
    "run_uq_coverage_analysis",
    "rwgs_equilibrium_conversion",
    "solve_deactivation_tos",
    "solve_steady_state",
    "split_campaign",
]
__version__ = "0.1.0"
