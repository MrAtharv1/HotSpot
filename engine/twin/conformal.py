"""Split conformal prediction intervals with optional rolling recalibration for drift.

HONEST TIME-SERIES CAVEAT:
    Standard split conformal prediction guarantees marginal coverage >= 1 - alpha
    under exchangeability of calibration and test residuals. Transformer thermal
    time series are temporally autocorrelated (tau_o ~ 3 hours) and subject to
    seasonal/heatwave drift, so exchangeability is ONLY APPROXIMATE.

    We therefore:
      1. Calibrate strictly on a contiguous time-blocked calibration slice
         (never randomly shuffled across time).
      2. Provide RollingConformalCalibrator (sliding-window quantile + optional
         Adaptive Conformal Inference alpha update) for online recalibration
         whenever periodic field probes or audit readings arrive.
      3. Report empirical coverage and mean width on held-out test AND shift slices.
"""

from __future__ import annotations

import dataclasses
from collections import deque

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclasses.dataclass(frozen=True)
class ConformalCalibration:
    """Static split-conformal calibration summary."""

    alpha: float
    quantile: float
    n_calibration: int
    exchangeability_note: str = (
        "Exchangeability is approximate for autocorrelated thermal time series; "
        "finite-sample marginal coverage is empirical, not guaranteed under shift."
    )


def conformal_quantile(abs_residuals: ArrayLike, alpha: float = 0.10) -> float:
    """Compute finite-sample split conformal quantile ceil((n+1)*(1-alpha))/n."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1); got {alpha}")
    scores = np.asarray(abs_residuals, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    n = scores.size
    if n == 0:
        raise ValueError("Cannot calibrate conformal quantile on empty residual array")

    sorted_scores = np.sort(np.abs(scores))
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    # Higher quantile ensures conservative coverage at finite sample sizes
    return float(np.quantile(sorted_scores, level, method="higher"))


class SplitConformalInterval:
    """Symmetric split-conformal interval predictor fitted on a time-blocked cal set."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        self.alpha = alpha
        self._calibration: ConformalCalibration | None = None

    @property
    def calibration(self) -> ConformalCalibration:
        if self._calibration is None:
            raise RuntimeError("SplitConformalInterval has not been calibrated yet")
        return self._calibration

    def fit(self, y_true: ArrayLike, y_pred: ArrayLike) -> SplitConformalInterval:
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        mask = np.isfinite(yt) & np.isfinite(yp)
        abs_res = np.abs(yt[mask] - yp[mask])
        q = conformal_quantile(abs_res, alpha=self.alpha)
        self._calibration = ConformalCalibration(
            alpha=self.alpha,
            quantile=q,
            n_calibration=int(abs_res.size),
        )
        return self

    def predict_interval(
        self,
        y_pred: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        yp = np.asarray(y_pred, dtype=np.float64)
        q = self.calibration.quantile
        return yp - q, yp + q


class RollingConformalCalibrator:
    """Rolling-window + optional ACI conformal recalibrator for non-stationary drift.

    NOTE: Exchangeability is approximate for time series. When online labels/probes
    become available sequentially, this calibrator maintains a sliding buffer of recent
    absolute residuals and optionally adapts effective miscoverage alpha_t via
    Gibbs & Candes (2021) Adaptive Conformal Inference (ACI):
        alpha_{t+1} = clip(alpha_t + step_size * (alpha - err_t), 0.005, 0.5)
    """

    def __init__(
        self,
        alpha: float = 0.10,
        window_size: int = 288,  # 3 days at 15-min intervals
        aci_step_size: float = 0.01,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        if window_size < 10:
            raise ValueError("window_size must be >= 10")
        if aci_step_size < 0.0:
            raise ValueError("aci_step_size must be non-negative")

        self.target_alpha = alpha
        self.alpha_t = alpha
        self.window_size = window_size
        self.aci_step_size = aci_step_size
        self._buffer: deque[float] = deque(maxlen=window_size)

    def initialize(self, y_true: ArrayLike, y_pred: ArrayLike) -> RollingConformalCalibrator:
        """Seed rolling residual buffer from the time-blocked calibration set."""
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        mask = np.isfinite(yt) & np.isfinite(yp)
        abs_res = np.abs(yt[mask] - yp[mask])
        if abs_res.size == 0:
            raise ValueError("Cannot initialize RollingConformalCalibrator on empty residuals")
        self._buffer.clear()
        for val in abs_res[-self.window_size :]:
            self._buffer.append(float(val))
        self.alpha_t = self.target_alpha
        return self

    def current_quantile(self) -> float:
        if not self._buffer:
            raise RuntimeError("RollingConformalCalibrator has not been initialized")
        return conformal_quantile(np.fromiter(self._buffer, dtype=np.float64), alpha=self.alpha_t)

    def update(self, y_true_scalar: float, y_pred_scalar: float) -> float:
        """Observe one newly revealed reading, update ACI alpha_t and buffer, return new q."""
        if not (np.isfinite(y_true_scalar) and np.isfinite(y_pred_scalar)):
            return self.current_quantile()

        q_prev = self.current_quantile()
        abs_err = abs(float(y_true_scalar) - float(y_pred_scalar))
        missed = 1.0 if abs_err > q_prev else 0.0

        if self.aci_step_size > 0.0:
            self.alpha_t = float(
                np.clip(
                    self.alpha_t + self.aci_step_size * (self.target_alpha - missed),
                    0.005,
                    0.50,
                )
            )
        self._buffer.append(abs_err)
        return self.current_quantile()

    def predict_and_recalibrate_stream(
        self,
        y_pred: ArrayLike,
        y_true_delayed: ArrayLike,
        recalibration_stride: int = 1,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Produce strictly causal rolling intervals before observing each step's label.

        At step t:
            1. Predict interval [y_pred[t] - q_t, y_pred[t] + q_t] using ONLY past q_t.
            2. If t % recalibration_stride == 0, reveal y_true_delayed[t] and update q_{t+1}.
        """
        yp = np.asarray(y_pred, dtype=np.float64)
        yt = np.asarray(y_true_delayed, dtype=np.float64)
        n = yp.shape[0]
        lo = np.empty(n, dtype=np.float64)
        hi = np.empty(n, dtype=np.float64)
        qs = np.empty(n, dtype=np.float64)
        stride = max(1, int(recalibration_stride))

        for t in range(n):
            q_t = self.current_quantile()
            qs[t] = q_t
            lo[t] = yp[t] - q_t
            hi[t] = yp[t] + q_t
            if t % stride == 0:
                self.update(float(yt[t]), float(yp[t]))
        return lo, hi, qs


def evaluate_interval_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    lo: ArrayLike,
    hi: ArrayLike,
) -> dict[str, float]:
    """Compute RMSE, MAE, empirical coverage, and mean interval width on finite targets."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(lo_a) & np.isfinite(hi_a)
    if not np.any(mask):
        return {
            "n_eval": 0,
            "rmse_c": float("nan"),
            "mae_c": float("nan"),
            "coverage": float("nan"),
            "mean_width_c": float("nan"),
        }

    err = yp[mask] - yt[mask]
    covered = (yt[mask] >= lo_a[mask]) & (yt[mask] <= hi_a[mask])
    return {
        "n_eval": int(np.sum(mask)),
        "rmse_c": round(float(np.sqrt(np.mean(err * err))), 4),
        "mae_c": round(float(np.mean(np.abs(err))), 4),
        "coverage": round(float(np.mean(covered)), 4),
        "mean_width_c": round(float(np.mean(hi_a[mask] - lo_a[mask])), 4),
    }
