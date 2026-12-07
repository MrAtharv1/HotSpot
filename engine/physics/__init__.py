"""Transformer thermal physics core (IEC 60076-7 & IEEE C57.91 styles)."""

from engine.physics.ageing import AgeingSummary, cumulative_loss_of_life, relative_ageing_rate
from engine.physics.config import (
    DEFAULT_LV_LINE_VOLTAGE_V,
    DEFAULT_NORMAL_INSULATION_LIFE_HOURS,
    ONAN_DEFAULTS_PROVENANCE,
    AgeingLaw,
    ThermalParams,
    effective_load_pu,
    estimate_neutral_current_phasor,
    rated_lv_current_amps,
)
from engine.physics.thermal import (
    IEC60076ThermalModel,
    IEEEC5791ThermalModel,
    ThermalModel,
    ThermalStandard,
    ThermalState,
    ThermalTrajectory,
    make_thermal_model,
)

__all__ = [
    "AgeingLaw",
    "AgeingSummary",
    "DEFAULT_LV_LINE_VOLTAGE_V",
    "DEFAULT_NORMAL_INSULATION_LIFE_HOURS",
    "IEC60076ThermalModel",
    "IEEEC5791ThermalModel",
    "ONAN_DEFAULTS_PROVENANCE",
    "ThermalModel",
    "ThermalParams",
    "ThermalStandard",
    "ThermalState",
    "ThermalTrajectory",
    "cumulative_loss_of_life",
    "effective_load_pu",
    "estimate_neutral_current_phasor",
    "make_thermal_model",
    "rated_lv_current_amps",
    "relative_ageing_rate",
]
