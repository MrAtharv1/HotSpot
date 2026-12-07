"""Transformer thermal models (IEC 60076-7 style and IEEE C57.91 style).

Uses exact zero-order-hold (ZOH) exponential discretisation for both the slow
top-oil lag (tau_o ~ 180 min) and the fast winding hot-spot gradient lag
(tau_w ~ 4 min) so that 15-minute smart-meter steps remain unconditionally
stable and invariant to step-size halving on piecewise-constant inputs.
"""

from __future__ import annotations

import dataclasses
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from engine.physics.ageing import AgeingSummary, cumulative_loss_of_life
from engine.physics.config import AgeingLaw, ThermalParams

ThermalStandard = Literal["iec", "ieee"]


@dataclasses.dataclass(frozen=True)
class ThermalState:
    """Instantaneous internal thermal state of one transformer or a fleet of N.

    Attributes:
        theta_o_c: Top-oil temperature [deg C] (scalar array or shape (N,)).
        delta_theta_h_k: Hot-spot-to-top-oil gradient [K].
        delta_theta_o_k: Top-oil rise over ambient [K] (used by IEEE Clause 7 state).
        delta_theta_h1_k: IEC winding gradient component 1 [K] (equals delta_theta_h_k when k21=1).
        delta_theta_h2_k: IEC winding gradient component 2 [K] (zero when k21=1).
    """

    theta_o_c: NDArray[np.float64]
    delta_theta_h_k: NDArray[np.float64]
    delta_theta_o_k: NDArray[np.float64]
    delta_theta_h1_k: NDArray[np.float64]
    delta_theta_h2_k: NDArray[np.float64]

    @property
    def theta_h_c(self) -> NDArray[np.float64]:
        """Hot-spot temperature = top-oil + winding gradient [deg C]."""
        return self.theta_o_c + self.delta_theta_h_k


@dataclasses.dataclass(frozen=True)
class ThermalTrajectory:
    """Full simulated thermal and ageing trajectory over T timesteps."""

    standard: ThermalStandard
    dt_min: float
    theta_o_c: NDArray[np.float64]  # Shape (T,) or (T, N)
    delta_theta_h_k: NDArray[np.float64]  # Shape (T,) or (T, N)
    theta_h_c: NDArray[np.float64]  # Shape (T,) or (T, N)
    ageing: AgeingSummary
    final_state: ThermalState


@runtime_checkable
class ThermalModel(Protocol):
    """Protocol shared by IEC 60076-7 and IEEE C57.91 thermal model implementations."""

    standard: ThermalStandard
    params: ThermalParams

    def steady_state(
        self,
        k_pu: ArrayLike,
        ambient_c: ArrayLike,
    ) -> ThermalState:
        """Closed-form steady-state thermal state for constant (K, ambient)."""
        ...

    def step(
        self,
        state: ThermalState,
        k_pu: ArrayLike,
        ambient_c: ArrayLike,
        dt_min: float,
    ) -> ThermalState:
        """Advance state by dt_min using exact exponential (ZOH) discretisation."""
        ...

    def simulate(
        self,
        k_pu: ArrayLike,
        ambient_c: ArrayLike,
        dt_min: float,
        initial_state: ThermalState | None = None,
    ) -> ThermalTrajectory:
        """Simulate a time series of shape (T,) or a fleet of shape (T, N)."""
        ...


def _steady_state_rises(
    k_pu: NDArray[np.float64],
    params: ThermalParams,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute steady-state top-oil rise and winding gradient rise."""
    if np.any(k_pu < 0.0):
        raise ValueError("Per-unit load k_pu must be non-negative")
    r = params.r_loss_ratio
    load_ratio = (1.0 + r * (k_pu * k_pu)) / (1.0 + r)
    delta_theta_o_ss = params.delta_theta_or_k * np.power(load_ratio, params.x_oil_exp)
    delta_theta_h_ss = params.h_g_r_k * np.power(k_pu, params.y_winding_exp)
    return (
        np.asarray(delta_theta_o_ss, dtype=np.float64),
        np.asarray(delta_theta_h_ss, dtype=np.float64),
    )


def _prepare_series(
    k_pu: ArrayLike,
    ambient_c: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    """Normalize input arrays to 2-D shape (T, N) and track whether input was 1-D."""
    k_arr = np.asarray(k_pu, dtype=np.float64)
    a_arr = np.asarray(ambient_c, dtype=np.float64)
    if k_arr.ndim not in (1, 2):
        raise ValueError(f"k_pu must be 1-D (T,) or 2-D (T, N); got shape {k_arr.shape}")
    if np.any(k_arr < 0.0):
        raise ValueError("k_pu must be non-negative")

    squeeze_1d = k_arr.ndim == 1 and a_arr.ndim <= 1
    k_2d = k_arr[:, np.newaxis] if k_arr.ndim == 1 else k_arr

    t_steps, n_units = k_2d.shape
    if a_arr.ndim == 0:
        a_2d = np.broadcast_to(a_arr, (t_steps, n_units))
    elif a_arr.ndim == 1:
        if a_arr.shape[0] != t_steps:
            raise ValueError(
                f"ambient_c length {a_arr.shape[0]} does not match k_pu length {t_steps}"
            )
        a_2d = np.broadcast_to(a_arr[:, np.newaxis], (t_steps, n_units))
    elif a_arr.ndim == 2:
        if a_arr.shape != (t_steps, n_units):
            raise ValueError(
                f"ambient_c shape {a_arr.shape} does not match k_pu shape {(t_steps, n_units)}"
            )
        a_2d = a_arr
    else:
        raise ValueError(f"ambient_c must be scalar, 1-D, or 2-D; got shape {a_arr.shape}")

    return k_2d, a_2d, squeeze_1d


def _broadcast_state_to_fleet(state: ThermalState, n_units: int) -> ThermalState:
    """Ensure state arrays have shape (N,) for fleet stepping."""

    def _bcast(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 0:
            return np.full(n_units, float(a), dtype=np.float64)
        if a.shape == (n_units,):
            return a.copy()
        raise ValueError(f"Initial state shape {a.shape} incompatible with fleet size {n_units}")

    return ThermalState(
        theta_o_c=_bcast(state.theta_o_c),
        delta_theta_h_k=_bcast(state.delta_theta_h_k),
        delta_theta_o_k=_bcast(state.delta_theta_o_k),
        delta_theta_h1_k=_bcast(state.delta_theta_h1_k),
        delta_theta_h2_k=_bcast(state.delta_theta_h2_k),
    )


class IEC60076ThermalModel:
    """IEC 60076-7 style thermal model with exact ZOH exponential integration.

    State dynamics:
        - Top-oil temperature theta_o relaxes toward theta_a + delta_theta_o_ss(K)
          with time constant k11 * tau_o. Ambient temperature changes are lagged
          by the oil thermal inertia.
        - Hot-spot gradient delta_theta_h = delta_theta_h1 - delta_theta_h2
          relaxes toward H * g_r * K^y (for k21 = 1.0, delta_theta_h2 == 0 and
          delta_theta_h is a pure first-order fast lag with constant k22 * tau_w).
    """

    standard: ThermalStandard = "iec"

    def __init__(self, params: ThermalParams | None = None) -> None:
        self.params = params or ThermalParams()

    @property
    def effective_ageing_law(self) -> AgeingLaw:
        return self.params.ageing_law or AgeingLaw.IEC_NON_UPGRADED

    def steady_state(self, k_pu: ArrayLike, ambient_c: ArrayLike) -> ThermalState:
        k_arr = np.asarray(k_pu, dtype=np.float64)
        a_arr = np.asarray(ambient_c, dtype=np.float64)
        d_oil, d_hot = _steady_state_rises(k_arr, self.params)
        theta_o = a_arr + d_oil
        h1 = self.params.k21 * d_hot
        h2 = (self.params.k21 - 1.0) * d_hot
        return ThermalState(
            theta_o_c=np.asarray(theta_o, dtype=np.float64),
            delta_theta_h_k=np.asarray(d_hot, dtype=np.float64),
            delta_theta_o_k=np.asarray(d_oil, dtype=np.float64),
            delta_theta_h1_k=np.asarray(h1, dtype=np.float64),
            delta_theta_h2_k=np.asarray(h2, dtype=np.float64),
        )

    def step(
        self,
        state: ThermalState,
        k_pu: ArrayLike,
        ambient_c: ArrayLike,
        dt_min: float,
    ) -> ThermalState:
        if dt_min <= 0.0:
            raise ValueError("dt_min must be strictly positive")

        p = self.params
        k_arr = np.asarray(k_pu, dtype=np.float64)
        a_arr = np.asarray(ambient_c, dtype=np.float64)
        d_oil_ss, d_hot_ss = _steady_state_rises(k_arr, p)
        theta_o_ss = a_arr + d_oil_ss

        alpha_o = np.exp(-dt_min / (p.k11 * p.tau_o_min))
        alpha_h1 = np.exp(-dt_min / (p.k22 * p.tau_w_min))
        alpha_h2 = np.exp(-dt_min / (p.tau_o_min / p.k22))

        theta_o_next = theta_o_ss + (state.theta_o_c - theta_o_ss) * alpha_o

        h1_ss = p.k21 * d_hot_ss
        h2_ss = (p.k21 - 1.0) * d_hot_ss
        h1_next = h1_ss + (state.delta_theta_h1_k - h1_ss) * alpha_h1
        h2_next = h2_ss + (state.delta_theta_h2_k - h2_ss) * alpha_h2
        d_hot_next = h1_next - h2_next

        return ThermalState(
            theta_o_c=np.asarray(theta_o_next, dtype=np.float64),
            delta_theta_h_k=np.asarray(d_hot_next, dtype=np.float64),
            delta_theta_o_k=np.asarray(theta_o_next - a_arr, dtype=np.float64),
            delta_theta_h1_k=np.asarray(h1_next, dtype=np.float64),
            delta_theta_h2_k=np.asarray(h2_next, dtype=np.float64),
        )

    def simulate(
        self,
        k_pu: ArrayLike,
        ambient_c: ArrayLike,
        dt_min: float,
        initial_state: ThermalState | None = None,
    ) -> ThermalTrajectory:
        if dt_min <= 0.0:
            raise ValueError("dt_min must be strictly positive")

        k_2d, a_2d, squeeze_1d = _prepare_series(k_pu, ambient_c)
        t_steps, n_units = k_2d.shape
        p = self.params

        # Precompute steady-state target arrays and ZOH decay factors once (fully vectorised)
        d_oil_ss, d_hot_ss = _steady_state_rises(k_2d, p)
        theta_o_ss = a_2d + d_oil_ss
        h1_ss = p.k21 * d_hot_ss
        h2_ss = (p.k21 - 1.0) * d_hot_ss

        alpha_o = np.exp(-dt_min / (p.k11 * p.tau_o_min))
        alpha_h1 = np.exp(-dt_min / (p.k22 * p.tau_w_min))
        alpha_h2 = np.exp(-dt_min / (p.tau_o_min / p.k22))

        if initial_state is None:
            init = self.steady_state(k_2d[0], a_2d[0])
        else:
            init = _broadcast_state_to_fleet(initial_state, n_units)

        theta_o = init.theta_o_c.copy()
        h1 = init.delta_theta_h1_k.copy()
        h2 = init.delta_theta_h2_k.copy()

        theta_o_out = np.empty((t_steps, n_units), dtype=np.float64)
        d_hot_out = np.empty((t_steps, n_units), dtype=np.float64)

        has_h2 = bool(np.any(np.asarray(p.k21) > 1.0)) or bool(np.any(h2 != 0.0))
        for t in range(t_steps):
            theta_o = theta_o_ss[t] + (theta_o - theta_o_ss[t]) * alpha_o
            h1 = h1_ss[t] + (h1 - h1_ss[t]) * alpha_h1
            if has_h2:
                h2 = h2_ss[t] + (h2 - h2_ss[t]) * alpha_h2
                d_hot = h1 - h2
            else:
                d_hot = h1
            theta_o_out[t] = theta_o
            d_hot_out[t] = d_hot

        theta_h_out = theta_o_out + d_hot_out
        final_state = ThermalState(
            theta_o_c=theta_o.squeeze() if squeeze_1d else theta_o,
            delta_theta_h_k=(h1 - h2).squeeze() if squeeze_1d else (h1 - h2),
            delta_theta_o_k=(theta_o - a_2d[-1]).squeeze() if squeeze_1d else (theta_o - a_2d[-1]),
            delta_theta_h1_k=h1.squeeze() if squeeze_1d else h1,
            delta_theta_h2_k=h2.squeeze() if squeeze_1d else h2,
        )

        if squeeze_1d:
            theta_o_out = theta_o_out[:, 0]
            d_hot_out = d_hot_out[:, 0]
            theta_h_out = theta_h_out[:, 0]

        ageing = cumulative_loss_of_life(
            theta_h_out,
            dt_min=dt_min,
            law=self.effective_ageing_law,
            normal_life_hours=p.normal_life_hours,
        )
        return ThermalTrajectory(
            standard=self.standard,
            dt_min=dt_min,
            theta_o_c=theta_o_out,
            delta_theta_h_k=d_hot_out,
            theta_h_c=theta_h_out,
            ageing=ageing,
            final_state=final_state,
        )


class IEEEC5791ThermalModel:
    """IEEE C57.91 Clause 7 style thermal model with exact ZOH exponential integration.

    Structural difference from IEC 60076-7:
        - Integrates top-oil RISE over ambient delta_theta_o toward
          delta_theta_or * ((1 + R*K^2) / (1 + R))^n with time constant tau_o,
          then forms theta_o = theta_a + delta_theta_o (so ambient swings enter
          top-oil temperature instantaneously, whereas IEC lags ambient by tau_o).
        - Integrates hot-spot gradient delta_theta_h toward H*g_r * K^(2m)
          with fast time constant tau_w.
        - Defaults to IEEE thermally upgraded paper Arrhenius ageing (110 C ref).
    """

    standard: ThermalStandard = "ieee"

    def __init__(self, params: ThermalParams | None = None) -> None:
        self.params = params or ThermalParams()

    @property
    def effective_ageing_law(self) -> AgeingLaw:
        return self.params.ageing_law or AgeingLaw.IEEE_UPGRADED

    def steady_state(self, k_pu: ArrayLike, ambient_c: ArrayLike) -> ThermalState:
        k_arr = np.asarray(k_pu, dtype=np.float64)
        a_arr = np.asarray(ambient_c, dtype=np.float64)
        d_oil, d_hot = _steady_state_rises(k_arr, self.params)
        theta_o = a_arr + d_oil
        zeros = np.zeros_like(d_hot, dtype=np.float64)
        return ThermalState(
            theta_o_c=np.asarray(theta_o, dtype=np.float64),
            delta_theta_h_k=np.asarray(d_hot, dtype=np.float64),
            delta_theta_o_k=np.asarray(d_oil, dtype=np.float64),
            delta_theta_h1_k=np.asarray(d_hot, dtype=np.float64),
            delta_theta_h2_k=zeros,
        )

    def step(
        self,
        state: ThermalState,
        k_pu: ArrayLike,
        ambient_c: ArrayLike,
        dt_min: float,
    ) -> ThermalState:
        if dt_min <= 0.0:
            raise ValueError("dt_min must be strictly positive")

        p = self.params
        k_arr = np.asarray(k_pu, dtype=np.float64)
        a_arr = np.asarray(ambient_c, dtype=np.float64)
        d_oil_ss, d_hot_ss = _steady_state_rises(k_arr, p)

        alpha_o = np.exp(-dt_min / p.tau_o_min)
        alpha_w = np.exp(-dt_min / p.tau_w_min)

        d_oil_next = d_oil_ss + (state.delta_theta_o_k - d_oil_ss) * alpha_o
        d_hot_next = d_hot_ss + (state.delta_theta_h_k - d_hot_ss) * alpha_w
        theta_o_next = a_arr + d_oil_next
        zeros = np.zeros_like(d_hot_next, dtype=np.float64)

        return ThermalState(
            theta_o_c=np.asarray(theta_o_next, dtype=np.float64),
            delta_theta_h_k=np.asarray(d_hot_next, dtype=np.float64),
            delta_theta_o_k=np.asarray(d_oil_next, dtype=np.float64),
            delta_theta_h1_k=np.asarray(d_hot_next, dtype=np.float64),
            delta_theta_h2_k=zeros,
        )

    def simulate(
        self,
        k_pu: ArrayLike,
        ambient_c: ArrayLike,
        dt_min: float,
        initial_state: ThermalState | None = None,
    ) -> ThermalTrajectory:
        if dt_min <= 0.0:
            raise ValueError("dt_min must be strictly positive")

        k_2d, a_2d, squeeze_1d = _prepare_series(k_pu, ambient_c)
        t_steps, n_units = k_2d.shape
        p = self.params

        d_oil_ss, d_hot_ss = _steady_state_rises(k_2d, p)
        alpha_o = np.exp(-dt_min / p.tau_o_min)
        alpha_w = np.exp(-dt_min / p.tau_w_min)

        if initial_state is None:
            init = self.steady_state(k_2d[0], a_2d[0])
        else:
            init = _broadcast_state_to_fleet(initial_state, n_units)

        d_oil = init.delta_theta_o_k.copy()
        d_hot = init.delta_theta_h_k.copy()

        d_oil_out = np.empty((t_steps, n_units), dtype=np.float64)
        d_hot_out = np.empty((t_steps, n_units), dtype=np.float64)

        for t in range(t_steps):
            d_oil = d_oil_ss[t] + (d_oil - d_oil_ss[t]) * alpha_o
            d_hot = d_hot_ss[t] + (d_hot - d_hot_ss[t]) * alpha_w
            d_oil_out[t] = d_oil
            d_hot_out[t] = d_hot

        theta_o_out = a_2d + d_oil_out
        theta_h_out = theta_o_out + d_hot_out
        final_theta_o = theta_o_out[-1]
        zeros = np.zeros_like(d_hot, dtype=np.float64)

        final_state = ThermalState(
            theta_o_c=final_theta_o.squeeze() if squeeze_1d else final_theta_o,
            delta_theta_h_k=d_hot.squeeze() if squeeze_1d else d_hot,
            delta_theta_o_k=d_oil.squeeze() if squeeze_1d else d_oil,
            delta_theta_h1_k=d_hot.squeeze() if squeeze_1d else d_hot,
            delta_theta_h2_k=zeros.squeeze() if squeeze_1d else zeros,
        )

        if squeeze_1d:
            theta_o_out = theta_o_out[:, 0]
            d_hot_out = d_hot_out[:, 0]
            theta_h_out = theta_h_out[:, 0]

        ageing = cumulative_loss_of_life(
            theta_h_out,
            dt_min=dt_min,
            law=self.effective_ageing_law,
            normal_life_hours=p.normal_life_hours,
        )
        return ThermalTrajectory(
            standard=self.standard,
            dt_min=dt_min,
            theta_o_c=theta_o_out,
            delta_theta_h_k=d_hot_out,
            theta_h_c=theta_h_out,
            ageing=ageing,
            final_state=final_state,
        )


def make_thermal_model(
    standard: ThermalStandard = "iec",
    params: ThermalParams | None = None,
) -> ThermalModel:
    """Factory returning an IEC 60076-7 or IEEE C57.91 ThermalModel."""
    if standard == "iec":
        return IEC60076ThermalModel(params=params)
    if standard == "ieee":
        return IEEEC5791ThermalModel(params=params)
    raise ValueError(f"Unknown thermal standard: {standard!r}")
