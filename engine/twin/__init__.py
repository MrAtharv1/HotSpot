"""Zero-sensor thermal twin (engine.twin) — physics, residual ML, conformal intervals."""

from engine.twin.calibrator import (
    CalibrationBounds,
    PhysicsCalibrationResult,
    calibrate_thermal_params,
    fast_zoh_iec_oil_and_hotspot,
)
from engine.twin.conformal import (
    ConformalCalibration,
    RollingConformalCalibrator,
    SplitConformalInterval,
    conformal_quantile,
    evaluate_interval_metrics,
)
from engine.twin.datasets import TierADataset, load_tier_a_dataset
from engine.twin.features import (
    ImputerDefaults,
    MeterInputs,
    TimeBlockedSplit,
    build_lagged_features,
    clean_meter_inputs_causal,
    fit_causal_imputer,
    make_time_blocked_split,
)
from engine.twin.model import (
    LightGBMOnlyThermalModel,
    ResidualKind,
    TwinPrediction,
    ZeroSensorPersistenceModel,
    ZeroSensorThermalTwin,
)

__all__ = [
    "CalibrationBounds",
    "ConformalCalibration",
    "ImputerDefaults",
    "LightGBMOnlyThermalModel",
    "MeterInputs",
    "PhysicsCalibrationResult",
    "ResidualKind",
    "RollingConformalCalibrator",
    "SplitConformalInterval",
    "TierADataset",
    "TimeBlockedSplit",
    "TwinPrediction",
    "ZeroSensorPersistenceModel",
    "ZeroSensorThermalTwin",
    "build_lagged_features",
    "calibrate_thermal_params",
    "clean_meter_inputs_causal",
    "conformal_quantile",
    "evaluate_interval_metrics",
    "fast_zoh_iec_oil_and_hotspot",
    "fit_causal_imputer",
    "load_tier_a_dataset",
    "make_time_blocked_split",
]
