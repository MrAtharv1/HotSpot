"""RESTRICTED MODULE: Ground-truth hidden latents and true simulator state.

HARD BOUNDARY RULE:
    Only engine/world internals and engine/bench may import this module.
    engine/tests/test_truth_isolation.py FAILS CI if any module under
    engine/twin/, engine/causal/, engine/decide/, engine/llm/, or engine/api/
    imports engine.world.truth.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from numpy.typing import NDArray

from engine.physics import ThermalParams

SIMULATOR_ASSUMPTION_LABEL = (
    "SIMULATOR ASSUMPTION: hidden latents, failure hazard, and counterfactual "
    "outcomes are synthetic world-model assumptions, not field-proven utility measurements."
)


@dataclasses.dataclass(frozen=True)
class HiddenLatents:
    """True per-transformer hidden parameters never exposed to learners."""

    dt_id: str
    scenario_id: str  # "fleet_normal" or one of the 6 canonical scenario IDs
    rated_kva: float
    install_year: int
    rated_v_ll: float = 415.0

    # Hidden degradation & metering latents (NEVER exported via world.observe)
    moisture_pct: float = 1.0  # Paper insulation moisture [% by weight, 0.5 - 4.5]
    cooling_rise_mult: float = 1.0  # Multiplies rated top-oil rise delta_theta_or (>= 1.0)
    cooling_tau_mult: float = 1.0  # Multiplies oil time constant tau_o (>= 1.0)
    repair_history: bool = False  # Prior rewind/repair flag (adds winding/hazard penalty)
    ct_ratio_error: float = 1.0  # Metered current = ct_ratio_error * true_current
    gamma_neutral: float = 0.5  # True neutral/stray loss coefficient
    solar_gain_k: float = 0.0  # Extra midday solar heating on unshaded outdoor tank [K]

    def effective_thermal_params(
        self,
        cooling_service_reduction: float = 0.0,
    ) -> ThermalParams:
        """Build true physical ThermalParams reflecting cooling degradation & repair history.

        cooling_service_reduction in [0, 1] models restorative radiator/oil maintenance.
        """
        red = float(np.clip(cooling_service_reduction, 0.0, 1.0))
        eff_rise_mult = 1.0 + (self.cooling_rise_mult - 1.0) * (1.0 - red)
        eff_tau_mult = 1.0 + (self.cooling_tau_mult - 1.0) * (1.0 - red)
        repair_gradient_mult = 1.12 if self.repair_history else 1.0

        return ThermalParams(
            rated_kva=self.rated_kva,
            rated_v_ll=self.rated_v_ll,
            delta_theta_or_k=55.0 * eff_rise_mult,
            tau_o_min=180.0 * eff_tau_mult,
            h_g_r_k=23.0 * repair_gradient_mult,
            gamma_neutral=self.gamma_neutral,
        )


@dataclasses.dataclass(frozen=True)
class TrueTransformerRecord:
    """Complete ground-truth time series for one transformer (benchmark-only)."""

    latents: HiddenLatents
    timestamps_utc: NDArray[np.datetime64]  # Shape (T,)
    i_r_true_a: NDArray[np.float64]  # True phase-R current [A]
    i_y_true_a: NDArray[np.float64]  # True phase-Y current [A]
    i_b_true_a: NDArray[np.float64]  # True phase-B current [A]
    i_n_true_a: NDArray[np.float64]  # True neutral current [A]
    v_r_true_v: NDArray[np.float64]  # True phase-R voltage [V]
    v_y_true_v: NDArray[np.float64]  # True phase-Y voltage [V]
    v_b_true_v: NDArray[np.float64]  # True phase-B voltage [V]
    ambient_true_c: NDArray[np.float64]  # True ambient temperature [deg C]
    k_eff_true: NDArray[np.float64]  # True effective per-unit load
    theta_o_true_c: NDArray[np.float64]  # True top-oil temperature [deg C]
    theta_h_true_c: NDArray[np.float64]  # True winding hot-spot temperature [deg C]
    hazard_rate_per_yr: NDArray[np.float64]  # Instantaneous failure hazard [1/yr]
    cum_failure_prob: float  # Baseline probability of failure over simulated window
