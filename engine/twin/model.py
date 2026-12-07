"""Zero-sensor thermal twin and ablation baselines (persistence, LightGBM, physics, hybrid).

All predictors take strictly MeterInputs at test time (oil & winding sensors masked).
NEVER imports hidden simulator ground-truth records.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np
from lightgbm import LGBMRegressor
from numpy.typing import NDArray
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from engine.physics import (
    IEC60076ThermalModel,
    ThermalParams,
    effective_load_pu,
    rated_lv_current_amps,
)
from engine.telemetry import traced
from engine.twin.calibrator import (
    PhysicsCalibrationResult,
    calibrate_thermal_params,
    fast_zoh_iec_oil_and_hotspot,
)
from engine.twin.conformal import RollingConformalCalibrator, SplitConformalInterval
from engine.twin.features import (
    ImputerDefaults,
    MeterInputs,
    build_lagged_features,
    clean_meter_inputs_causal,
    fit_causal_imputer,
)

ResidualKind = Literal["ridge", "lightgbm", "none"]


@dataclasses.dataclass(frozen=True)
class TwinPrediction:
    """Zero-sensor temperature estimates with split-conformal prediction intervals."""

    theta_o_hat_c: NDArray[np.float64]
    theta_o_lo_c: NDArray[np.float64]
    theta_o_hi_c: NDArray[np.float64]
    theta_h_hat_c: NDArray[np.float64]
    theta_h_lo_c: NDArray[np.float64]
    theta_h_hi_c: NDArray[np.float64]
    physics_theta_o_c: NDArray[np.float64]
    physics_theta_h_c: NDArray[np.float64]
    alpha: float
    hotspot_interval_source: str  # "conformal_supervised" or "propagated_physics_prior"


def _make_residual_estimator(kind: ResidualKind, seed: int):
    if kind == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    if kind == "lightgbm":
        return LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample_for_bin=50_000,
            reg_lambda=2.0,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
    raise ValueError(f"Unsupported residual estimator kind: {kind!r}")


class ZeroSensorThermalTwin:
    """Physics-grounded zero-sensor thermal twin (calibrated IEC ODE + residual + conformal).

    Supports:
        - residual_kind="ridge" (default physics+residual hybrid; safe under shift)
        - residual_kind="lightgbm" (nonlinear physics+residual hybrid)
        - residual_kind="none" (pure calibrated physics_only ablation)
    """

    def __init__(
        self,
        residual_kind: ResidualKind = "ridge",
        alpha: float = 0.10,
        seed: int = 42,
        rolling_window_size: int = 288,
        aci_step_size: float = 0.01,
    ) -> None:
        self.residual_kind: ResidualKind = residual_kind
        self.alpha = alpha
        self.seed = seed
        self.rolling_window_size = rolling_window_size
        self.aci_step_size = aci_step_size

        self.imputer_: ImputerDefaults | None = None
        self.calibration_: PhysicsCalibrationResult | None = None
        self.oil_residual_model_: object | None = None
        self.hotspot_residual_model_: object | None = None
        self.oil_conformal_: SplitConformalInterval | None = None
        self.hotspot_conformal_: SplitConformalInterval | None = None
        self.oil_rolling_conformal_: RollingConformalCalibrator | None = None
        self.hotspot_rolling_conformal_: RollingConformalCalibrator | None = None
        self.feature_names_: tuple[str, ...] = ()

    def _run_physics(
        self,
        clean_inputs: MeterInputs,
        params: ThermalParams,
        initial_oil_c: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        i_rated = float(rated_lv_current_amps(clean_inputs.rated_kva, clean_inputs.rated_v_ll))
        k_eff = effective_load_pu(
            clean_inputs.i_r_a,
            clean_inputs.i_y_a,
            clean_inputs.i_b_a,
            i_rated,
            i_neutral=clean_inputs.i_n_a,
            gamma=float(params.gamma_neutral),
        )
        return fast_zoh_iec_oil_and_hotspot(
            k_eff=k_eff,
            ambient_c=clean_inputs.ambient_c,
            dt_min=clean_inputs.dt_min,
            tau_o_min=float(params.tau_o_min),
            delta_theta_or_k=float(params.delta_theta_or_k),
            r_loss_ratio=float(params.r_loss_ratio),
            h_g_r_k=float(params.h_g_r_k),
            tau_w_min=float(params.tau_w_min),
            x_oil_exp=float(params.x_oil_exp),
            y_winding_exp=float(params.y_winding_exp),
            initial_oil_c=initial_oil_c,
        )

    @traced("twin")
    def fit(
        self,
        train_inputs: MeterInputs,
        train_oil_c: NDArray[np.float64],
        cal_inputs: MeterInputs,
        cal_oil_c: NDArray[np.float64],
        train_hotspot_c: NDArray[np.float64] | None = None,
        cal_hotspot_c: NDArray[np.float64] | None = None,
    ) -> ZeroSensorThermalTwin:
        """Fit physics + residual on train block; calibrate split conformal on cal block."""
        self.imputer_ = fit_causal_imputer(train_inputs)
        clean_tr = clean_meter_inputs_causal(train_inputs, self.imputer_)
        clean_cal = clean_meter_inputs_causal(cal_inputs, self.imputer_)

        # 1. Calibrate physical parameters on training window only
        self.calibration_ = calibrate_thermal_params(
            clean_train_inputs=clean_tr,
            train_oil_c=train_oil_c,
            train_hotspot_c=train_hotspot_c,
        )
        params = self.calibration_.params

        # Run physics sequentially across train -> cal so thermal inertia carries across boundary
        phys_oil_tr, phys_hot_tr = self._run_physics(clean_tr, params)
        phys_oil_cal, phys_hot_cal = self._run_physics(
            clean_cal, params, initial_oil_c=float(phys_oil_tr[-1])
        )

        # 2. Fit residual learner on training residuals (if enabled)
        x_tr, feat_names = build_lagged_features(
            clean_tr,
            gamma_neutral=float(params.gamma_neutral),
            physics_theta_o_c=phys_oil_tr,
            physics_theta_h_c=phys_hot_tr,
        )
        x_cal, _ = build_lagged_features(
            clean_cal,
            gamma_neutral=float(params.gamma_neutral),
            physics_theta_o_c=phys_oil_cal,
            physics_theta_h_c=phys_hot_cal,
        )
        self.feature_names_ = feat_names

        y_oil_tr = np.asarray(train_oil_c, dtype=np.float64)
        oil_mask_tr = np.isfinite(y_oil_tr)

        if self.residual_kind != "none":
            oil_est = _make_residual_estimator(self.residual_kind, seed=self.seed)
            oil_est.fit(x_tr[oil_mask_tr], y_oil_tr[oil_mask_tr] - phys_oil_tr[oil_mask_tr])
            self.oil_residual_model_ = oil_est
            pred_oil_cal = phys_oil_cal + oil_est.predict(x_cal)
        else:
            self.oil_residual_model_ = None
            pred_oil_cal = phys_oil_cal

        # 3. Calibrate split-conformal & rolling-conformal intervals on held-out calibration block
        self.oil_conformal_ = SplitConformalInterval(alpha=self.alpha).fit(cal_oil_c, pred_oil_cal)
        self.oil_rolling_conformal_ = RollingConformalCalibrator(
            alpha=self.alpha,
            window_size=self.rolling_window_size,
            aci_step_size=self.aci_step_size,
        ).initialize(cal_oil_c, pred_oil_cal)

        # 4. Optional supervised hot-spot residual + conformal when valid winding sensor exists
        has_valid_hot = (
            train_hotspot_c is not None
            and cal_hotspot_c is not None
            and int(np.sum(np.isfinite(train_hotspot_c))) >= 16
            and int(np.sum(np.isfinite(cal_hotspot_c))) >= 10
            and float(np.nanstd(train_hotspot_c)) > 0.25
        )
        if has_valid_hot and train_hotspot_c is not None and cal_hotspot_c is not None:
            y_hot_tr = np.asarray(train_hotspot_c, dtype=np.float64)
            hot_mask_tr = np.isfinite(y_hot_tr)
            if self.residual_kind != "none":
                hot_est = _make_residual_estimator(self.residual_kind, seed=self.seed + 1)
                hot_est.fit(x_tr[hot_mask_tr], y_hot_tr[hot_mask_tr] - phys_hot_tr[hot_mask_tr])
                self.hotspot_residual_model_ = hot_est
                pred_hot_cal = phys_hot_cal + hot_est.predict(x_cal)
            else:
                self.hotspot_residual_model_ = None
                pred_hot_cal = phys_hot_cal

            self.hotspot_conformal_ = SplitConformalInterval(alpha=self.alpha).fit(
                cal_hotspot_c, pred_hot_cal
            )
            self.hotspot_rolling_conformal_ = RollingConformalCalibrator(
                alpha=self.alpha,
                window_size=self.rolling_window_size,
                aci_step_size=self.aci_step_size,
            ).initialize(cal_hotspot_c, pred_hot_cal)
        else:
            self.hotspot_residual_model_ = None
            self.hotspot_conformal_ = None
            self.hotspot_rolling_conformal_ = None

        return self

    @traced("twin")
    def predict(
        self,
        inputs: MeterInputs,
        initial_oil_c: float | None = None,
    ) -> TwinPrediction:
        """Zero-sensor inference: takes MeterInputs ONLY (no oil/winding temperatures)."""
        if self.imputer_ is None or self.calibration_ is None or self.oil_conformal_ is None:
            raise RuntimeError("ZeroSensorThermalTwin must be fitted before calling predict()")

        params = self.calibration_.params
        clean = clean_meter_inputs_causal(inputs, self.imputer_)
        phys_oil, phys_hot = self._run_physics(clean, params, initial_oil_c=initial_oil_c)

        x_feat, _ = build_lagged_features(
            clean,
            gamma_neutral=float(params.gamma_neutral),
            physics_theta_o_c=phys_oil,
            physics_theta_h_c=phys_hot,
        )

        if self.oil_residual_model_ is not None:
            oil_hat = phys_oil + np.asarray(
                self.oil_residual_model_.predict(x_feat), dtype=np.float64
            )
        else:
            oil_hat = phys_oil.copy()

        oil_lo, oil_hi = self.oil_conformal_.predict_interval(oil_hat)

        if self.hotspot_conformal_ is not None:
            if self.hotspot_residual_model_ is not None:
                hot_hat = phys_hot + np.asarray(
                    self.hotspot_residual_model_.predict(x_feat), dtype=np.float64
                )
            else:
                hot_hat = phys_hot.copy()
            hot_lo, hot_hi = self.hotspot_conformal_.predict_interval(hot_hat)
            hot_source = "conformal_supervised"
        else:
            # No winding sensor in training: propagate oil residual + physics winding gradient
            phys_grad = phys_hot - phys_oil
            hot_hat = oil_hat + phys_grad
            q_oil = self.oil_conformal_.calibration.quantile
            # Combine top-oil conformal width in quadrature with 15% physics gradient prior
            half_w = np.hypot(q_oil, 0.15 * np.maximum(phys_grad, 1.0))
            hot_lo = hot_hat - half_w
            hot_hi = hot_hat + half_w
            hot_source = "propagated_physics_prior"

        return TwinPrediction(
            theta_o_hat_c=oil_hat,
            theta_o_lo_c=oil_lo,
            theta_o_hi_c=oil_hi,
            theta_h_hat_c=hot_hat,
            theta_h_lo_c=hot_lo,
            theta_h_hi_c=hot_hi,
            physics_theta_o_c=phys_oil,
            physics_theta_h_c=phys_hot,
            alpha=self.alpha,
            hotspot_interval_source=hot_source,
        )

    def predict_with_rolling_recalibration(
        self,
        inputs: MeterInputs,
        delayed_oil_audit_c: NDArray[np.float64],
        recalibration_stride: int = 1,
        initial_oil_c: float | None = None,
    ) -> TwinPrediction:
        """Predict point estimates with strictly causal rolling conformal recalibration."""
        base = self.predict(inputs, initial_oil_c=initial_oil_c)
        if self.oil_rolling_conformal_ is None:
            raise RuntimeError("Rolling conformal calibrator not initialized")

        # Clone calibrator state so calling this method does not mutate fitted state
        cal = RollingConformalCalibrator(
            alpha=self.oil_rolling_conformal_.target_alpha,
            window_size=self.oil_rolling_conformal_.window_size,
            aci_step_size=self.oil_rolling_conformal_.aci_step_size,
        )
        cal._buffer.extend(self.oil_rolling_conformal_._buffer)
        cal.alpha_t = self.oil_rolling_conformal_.alpha_t

        oil_lo, oil_hi, _qs = cal.predict_and_recalibrate_stream(
            base.theta_o_hat_c,
            delayed_oil_audit_c,
            recalibration_stride=recalibration_stride,
        )
        return dataclasses.replace(base, theta_o_lo_c=oil_lo, theta_o_hi_c=oil_hi)


class ZeroSensorPersistenceModel:
    """Zero-sensor persistence ablation: carries forward last pre-test observed temperature.

    Because test-time temperature sensors are MASKED, true 1-step sensor persistence
    is unavailable; zero-sensor persistence holds the last pre-mask reading constant
    and builds split-conformal intervals from calibration residuals.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.last_train_oil_c_: float = 55.0
        self.last_cal_oil_c_: float = 55.0
        self.oil_conformal_: SplitConformalInterval | None = None

    @traced("twin")
    def fit(
        self,
        train_oil_c: NDArray[np.float64],
        cal_oil_c: NDArray[np.float64],
    ) -> ZeroSensorPersistenceModel:
        tr_fin = train_oil_c[np.isfinite(train_oil_c)]
        cal_fin = cal_oil_c[np.isfinite(cal_oil_c)]
        self.last_train_oil_c_ = float(tr_fin[-1])
        self.last_cal_oil_c_ = float(cal_fin[-1]) if cal_fin.size > 0 else self.last_train_oil_c_
        cal_pred = np.full(len(cal_oil_c), self.last_train_oil_c_, dtype=np.float64)
        self.oil_conformal_ = SplitConformalInterval(alpha=self.alpha).fit(cal_oil_c, cal_pred)
        return self

    @traced("twin")
    def predict(self, inputs: MeterInputs) -> TwinPrediction:
        assert self.oil_conformal_ is not None
        n = len(inputs)
        oil_hat = np.full(n, self.last_cal_oil_c_, dtype=np.float64)
        lo, hi = self.oil_conformal_.predict_interval(oil_hat)
        # Nameplate IEC winding gradient added only to satisfy TwinPrediction schema
        i_rated = float(rated_lv_current_amps(inputs.rated_kva, inputs.rated_v_ll))
        clean = clean_meter_inputs_causal(inputs)
        k_eff = effective_load_pu(
            clean.i_r_a, clean.i_y_a, clean.i_b_a, i_rated, i_neutral=clean.i_n_a
        )
        grad = 23.0 * np.power(k_eff, 1.6)
        return TwinPrediction(
            theta_o_hat_c=oil_hat,
            theta_o_lo_c=lo,
            theta_o_hi_c=hi,
            theta_h_hat_c=oil_hat + grad,
            theta_h_lo_c=lo + grad,
            theta_h_hi_c=hi + grad,
            physics_theta_o_c=oil_hat,
            physics_theta_h_c=oil_hat + grad,
            alpha=self.alpha,
            hotspot_interval_source="propagated_physics_prior",
        )


class LightGBMOnlyThermalModel:
    """Pure ML ablation: LightGBM on lagged meter + weather features (NO physics prior)."""

    def __init__(self, alpha: float = 0.10, seed: int = 42) -> None:
        self.alpha = alpha
        self.seed = seed
        self.imputer_: ImputerDefaults | None = None
        self.oil_model_: LGBMRegressor | None = None
        self.hotspot_model_: LGBMRegressor | None = None
        self.oil_conformal_: SplitConformalInterval | None = None
        self.hotspot_conformal_: SplitConformalInterval | None = None

    @traced("twin")
    def fit(
        self,
        train_inputs: MeterInputs,
        train_oil_c: NDArray[np.float64],
        cal_inputs: MeterInputs,
        cal_oil_c: NDArray[np.float64],
        train_hotspot_c: NDArray[np.float64] | None = None,
        cal_hotspot_c: NDArray[np.float64] | None = None,
    ) -> LightGBMOnlyThermalModel:
        self.imputer_ = fit_causal_imputer(train_inputs)
        clean_tr = clean_meter_inputs_causal(train_inputs, self.imputer_)
        clean_cal = clean_meter_inputs_causal(cal_inputs, self.imputer_)

        x_tr, _ = build_lagged_features(clean_tr, physics_theta_o_c=None, physics_theta_h_c=None)
        x_cal, _ = build_lagged_features(clean_cal, physics_theta_o_c=None, physics_theta_h_c=None)

        y_oil_tr = np.asarray(train_oil_c, dtype=np.float64)
        mask_tr = np.isfinite(y_oil_tr)
        self.oil_model_ = _make_residual_estimator("lightgbm", seed=self.seed)
        self.oil_model_.fit(x_tr[mask_tr], y_oil_tr[mask_tr])

        pred_cal = np.asarray(self.oil_model_.predict(x_cal), dtype=np.float64)
        self.oil_conformal_ = SplitConformalInterval(alpha=self.alpha).fit(cal_oil_c, pred_cal)

        has_hot = (
            train_hotspot_c is not None
            and cal_hotspot_c is not None
            and int(np.sum(np.isfinite(train_hotspot_c))) >= 16
            and int(np.sum(np.isfinite(cal_hotspot_c))) >= 10
            and float(np.nanstd(train_hotspot_c)) > 0.25
        )
        if has_hot and train_hotspot_c is not None and cal_hotspot_c is not None:
            mh = np.isfinite(train_hotspot_c)
            self.hotspot_model_ = _make_residual_estimator("lightgbm", seed=self.seed + 1)
            self.hotspot_model_.fit(x_tr[mh], train_hotspot_c[mh])
            pred_h_cal = np.asarray(self.hotspot_model_.predict(x_cal), dtype=np.float64)
            self.hotspot_conformal_ = SplitConformalInterval(alpha=self.alpha).fit(
                cal_hotspot_c, pred_h_cal
            )
        return self

    @traced("twin")
    def predict(self, inputs: MeterInputs) -> TwinPrediction:
        assert (
            self.imputer_ is not None
            and self.oil_model_ is not None
            and self.oil_conformal_ is not None
        )
        clean = clean_meter_inputs_causal(inputs, self.imputer_)
        x_feat, _ = build_lagged_features(clean, physics_theta_o_c=None, physics_theta_h_c=None)
        oil_hat = np.asarray(self.oil_model_.predict(x_feat), dtype=np.float64)
        oil_lo, oil_hi = self.oil_conformal_.predict_interval(oil_hat)

        if self.hotspot_model_ is not None and self.hotspot_conformal_ is not None:
            hot_hat = np.asarray(self.hotspot_model_.predict(x_feat), dtype=np.float64)
            hot_lo, hot_hi = self.hotspot_conformal_.predict_interval(hot_hat)
            source = "conformal_supervised"
        else:
            # Fallback nameplate gradient only when dataset lacks winding sensor
            i_rated = float(rated_lv_current_amps(clean.rated_kva, clean.rated_v_ll))
            k_eff = effective_load_pu(
                clean.i_r_a, clean.i_y_a, clean.i_b_a, i_rated, i_neutral=clean.i_n_a
            )
            grad = 23.0 * np.power(k_eff, 1.6)
            hot_hat = oil_hat + grad
            hot_lo = oil_lo + grad
            hot_hi = oil_hi + grad
            source = "propagated_physics_prior"

        return TwinPrediction(
            theta_o_hat_c=oil_hat,
            theta_o_lo_c=oil_lo,
            theta_o_hi_c=oil_hi,
            theta_h_hat_c=hot_hat,
            theta_h_lo_c=hot_lo,
            theta_h_hi_c=hot_hi,
            physics_theta_o_c=oil_hat,
            physics_theta_h_c=hot_hat,
            alpha=self.alpha,
            hotspot_interval_source=source,
        )


def make_uncalibrated_nameplate_twin(
    inputs: MeterInputs,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convenience helper running Phase 1 default ONAN parameters without sensor calibration."""
    clean = clean_meter_inputs_causal(inputs)
    i_rated = float(rated_lv_current_amps(clean.rated_kva, clean.rated_v_ll))
    k_eff = effective_load_pu(clean.i_r_a, clean.i_y_a, clean.i_b_a, i_rated, i_neutral=clean.i_n_a)
    traj = IEC60076ThermalModel(ThermalParams(rated_kva=clean.rated_kva)).simulate(
        k_eff, clean.ambient_c, dt_min=clean.dt_min
    )
    return traj.theta_o_c, traj.theta_h_c
