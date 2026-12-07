"""HiddenWorld fleet generator and hard-boundary utility/counterfactual API.

Public methods:
    - world.observe(dt_id, window) -> ObservedWindow (utility-only observable data)
    - world.rollout(dt_id, action_schedule, seed) -> RolloutOutcome (SIMULATOR ASSUMPTION)

Ground truth lives in engine/world/truth.py and is NEVER exposed on ObservedWindow.
"""

from __future__ import annotations

import dataclasses
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from engine.physics import IEC60076ThermalModel, effective_load_pu, rated_lv_current_amps
from engine.world.hazard import (
    HAZARD_PROVENANCE,
    HazardCalibrationResult,
    HazardConfig,
    calibrate_base_hazard,
    evaluate_unit_hazard,
)
from engine.world.loads import (
    HouseholdLoadPool,
    complex_phasor_neutral_current,
    load_ceew_household_pool,
    synthesize_transformer_load,
)
from engine.world.observe import (
    ObservationNoiseConfig,
    ObservedWindow,
    generate_observed_series,
    slice_observed_window,
)
from engine.world.scenarios import (
    apply_scenario_load_perturbation,
    canonical_scenario_specs,
    latents_from_scenario,
)
from engine.world.truth import (
    SIMULATOR_ASSUMPTION_LABEL,
    HiddenLatents,
    TrueTransformerRecord,
)
from engine.world.weather import WeatherSeries, load_weather_series

STANDARD_KVA_RATINGS: tuple[float, ...] = (63.0, 100.0, 160.0, 250.0, 400.0)


class ActionType(StrEnum):
    """Supported reversible interventions and safe, cheap diagnostic probes."""

    NO_ACTION = "no_action"
    PHASE_REBALANCE = "phase_rebalance"
    LOAD_TRANSFER = "load_transfer"
    COOLING_SERVICE = "cooling_service"
    EMERGENCY_DERATE = "emergency_derate"
    PROBE_OIL_MOISTURE = "probe_oil_moisture"
    PROBE_CT_CLAMP = "probe_ct_clamp"
    PROBE_IR_THERMOGRAPHY = "probe_ir_thermography"


# SCENARIO assumption action economics (Indian DISCOM crew & material estimates, INR)
ACTION_ECONOMICS_INR: dict[ActionType, tuple[float, float, bool]] = {
    # ActionType: (cost_inr, crew_hours, is_reversible)
    ActionType.NO_ACTION: (0.0, 0.0, True),
    ActionType.PHASE_REBALANCE: (3_500.0, 3.0, True),
    ActionType.LOAD_TRANSFER: (6_000.0, 4.0, True),
    ActionType.COOLING_SERVICE: (8_500.0, 5.0, True),
    ActionType.EMERGENCY_DERATE: (18_000.0, 2.0, True),
    ActionType.PROBE_OIL_MOISTURE: (2_500.0, 1.5, True),
    ActionType.PROBE_CT_CLAMP: (1_200.0, 1.0, True),
    ActionType.PROBE_IR_THERMOGRAPHY: (1_500.0, 1.0, True),
}


@dataclasses.dataclass(frozen=True)
class ActionEvent:
    """One scheduled intervention or diagnostic probe starting at start_step."""

    action: ActionType
    start_step: int = 0
    duration_steps: int | None = None  # None -> persists to end of rollout
    magnitude: float = 1.0  # Fractional strength in (0, 1]


@dataclasses.dataclass(frozen=True)
class ActionSchedule:
    """Ordered sequence of actions applied during world.rollout()."""

    events: tuple[ActionEvent, ...] = ()


@dataclasses.dataclass(frozen=True)
class ProbeReading:
    """Diagnostic measurement returned when a safe, cheap field probe is scheduled."""

    probe_type: ActionType
    step: int
    metric_name: str
    measured_value: float
    unit: str
    interpretation: str


@dataclasses.dataclass(frozen=True)
class RolloutOutcome:
    """True counterfactual outcome under an ActionSchedule (SIMULATOR ASSUMPTION)."""

    dt_id: str
    seed: int
    peak_hotspot_c: float
    baseline_peak_hotspot_c: float
    failure_probability: float
    baseline_failure_probability: float
    failure_risk_reduction: float
    failed_in_rollout: bool
    cost_inr: float
    crew_hours: float
    probe_readings: tuple[ProbeReading, ...]
    provenance: str = HAZARD_PROVENANCE
    assumption_notice: str = SIMULATOR_ASSUMPTION_LABEL


@dataclasses.dataclass(frozen=True)
class FleetConfig:
    """Configuration for generating the hidden-world transformer fleet."""

    n_transformers: int = 200
    n_days: int = 120
    dt_min: float = 15.0
    seed: int = 42
    data_dir: Path = Path("data")
    allow_network_weather: bool = False
    hazard: HazardConfig = dataclasses.field(default_factory=HazardConfig)
    obs_noise: ObservationNoiseConfig = dataclasses.field(default_factory=ObservationNoiseConfig)


def _solar_effective_ambient(
    ambient_c: NDArray[np.float64],
    solar_gain_k: float,
    dt_min: float,
) -> NDArray[np.float64]:
    """Add midday solar irradiance rise on unshaded outdoor transformer tanks."""
    if solar_gain_k <= 0.0:
        return ambient_c
    hours = (np.arange(len(ambient_c), dtype=np.float64) * (dt_min / 60.0)) % 24.0
    solar_profile = np.maximum(0.0, np.sin((hours - 6.0) * np.pi / 12.0))
    return ambient_c + solar_gain_k * solar_profile


def _sample_fleet_latents(idx: int, rng: np.random.Generator) -> HiddenLatents:
    """Sample realistic heterogeneous hidden latents for non-scenario fleet units."""
    rated_kva = float(rng.choice(STANDARD_KVA_RATINGS, p=[0.20, 0.35, 0.22, 0.15, 0.08]))
    install_year = int(rng.integers(2002, 2024))
    age_years = max(0, 2026 - install_year)

    # Older transformers carry slightly higher moisture & cooling degradation priors
    moisture = float(np.clip(rng.lognormal(mean=-0.05 + 0.025 * age_years, sigma=0.38), 0.5, 4.4))
    degraded = bool(rng.random() < (0.12 + 0.008 * age_years))
    cooling_rise_mult = (
        float(rng.uniform(1.15, 1.45)) if degraded else float(rng.uniform(0.96, 1.08))
    )
    cooling_tau_mult = (
        float(rng.uniform(1.08, 1.30)) if degraded else float(rng.uniform(0.95, 1.06))
    )
    repair_history = bool(rng.random() < (0.08 + 0.007 * age_years))
    has_ct_err = bool(rng.random() < 0.08)
    ct_ratio_error = float(rng.choice([0.74, 0.82, 1.18, 1.28])) if has_ct_err else 1.0
    solar_gain = float(rng.uniform(0.0, 3.0))

    return HiddenLatents(
        dt_id=f"DT-{idx + 1:04d}",
        scenario_id="fleet_normal",
        rated_kva=rated_kva,
        install_year=install_year,
        moisture_pct=round(moisture, 3),
        cooling_rise_mult=round(cooling_rise_mult, 3),
        cooling_tau_mult=round(cooling_tau_mult, 3),
        repair_history=repair_history,
        ct_ratio_error=ct_ratio_error,
        gamma_neutral=float(round(rng.uniform(0.4, 0.65), 3)),
        solar_gain_k=round(solar_gain, 2),
    )


class HiddenWorld:
    """Simulated distribution transformer fleet with a hard observation/truth boundary."""

    def __init__(
        self,
        config: FleetConfig,
        load_pool: HouseholdLoadPool,
        weather: WeatherSeries,
        truth_records: dict[str, TrueTransformerRecord],
        observed_cache: dict[str, ObservedWindow],
        calibration: HazardCalibrationResult,
    ) -> None:
        self.config = config
        self.load_pool_provenance = load_pool.source_provenance
        self.weather_provenance = weather.source_provenance
        self.calibration = calibration
        self._truth: dict[str, TrueTransformerRecord] = truth_records
        self._observed: dict[str, ObservedWindow] = observed_cache
        self._scenario_to_dt: dict[str, str] = {
            rec.latents.scenario_id: dt_id
            for dt_id, rec in truth_records.items()
            if rec.latents.scenario_id != "fleet_normal"
        }

    @classmethod
    def build(cls, config: FleetConfig | None = None) -> HiddenWorld:
        """Build a deterministic fleet, calibrate failure hazard, and synthesize observations."""
        cfg = config or FleetConfig()
        rng = np.random.default_rng(cfg.seed)
        n_steps = cfg.n_days * int(round(24 * 60 / cfg.dt_min))

        pool = load_ceew_household_pool(data_dir=cfg.data_dir, seed=cfg.seed)
        weather = load_weather_series(
            n_days=cfg.n_days,
            cache_dir=cfg.data_dir,
            allow_network=cfg.allow_network_weather,
            seed=cfg.seed + 1,
        )

        specs = canonical_scenario_specs()
        if cfg.n_transformers < len(specs):
            raise ValueError(f"n_transformers must be >= {len(specs)} to include all scenarios")

        latents_list: list[HiddenLatents] = []
        loads_list = []
        ambients_list: list[NDArray[np.float64]] = []

        # 1. Embed all 6 canonical scenarios first
        for spec in specs:
            lat = latents_from_scenario(spec)
            load = synthesize_transformer_load(
                pool=pool,
                n_steps=n_steps,
                rated_kva=spec.rated_kva,
                target_peak_pu=spec.target_peak_pu,
                phase_shares=spec.phase_shares,
                rng=rng,
            )
            load, unit_amb = apply_scenario_load_perturbation(spec, load, weather.ambient_c)
            latents_list.append(lat)
            loads_list.append(load)
            ambients_list.append(unit_amb)

        # 2. Populate remaining fleet units across 40-120% target peak loadings
        n_extra = cfg.n_transformers - len(specs)
        for i in range(n_extra):
            lat = _sample_fleet_latents(i, rng)
            target_pu = float(rng.uniform(0.40, 1.20))
            # Deliberately asymmetric phase partitions via Dirichlet
            raw_shares = rng.dirichlet(alpha=[5.0, 4.0, 3.2])
            shares = (float(raw_shares[0]), float(raw_shares[1]), float(raw_shares[2]))
            load = synthesize_transformer_load(
                pool=pool,
                n_steps=n_steps,
                rated_kva=lat.rated_kva,
                target_peak_pu=target_pu,
                phase_shares=shares,
                rng=rng,
            )
            # Small microclimate offset per feeder (+-1.5 C)
            unit_amb = weather.ambient_c + float(rng.uniform(-1.5, 1.5))
            latents_list.append(lat)
            loads_list.append(load)
            ambients_list.append(unit_amb)

        # 3. Vectorised true thermal simulation across all N units
        n_units = len(latents_list)
        k_fleet = np.empty((n_steps, n_units), dtype=np.float64)
        amb_eff_fleet = np.empty((n_steps, n_units), dtype=np.float64)
        delta_or = np.empty(n_units, dtype=np.float64)
        tau_o = np.empty(n_units, dtype=np.float64)
        h_g_r = np.empty(n_units, dtype=np.float64)
        moisture_arr = np.empty(n_units, dtype=np.float64)
        repair_arr = np.empty(n_units, dtype=bool)

        for j, (lat, load, amb) in enumerate(
            zip(latents_list, loads_list, ambients_list, strict=True)
        ):
            i_rated = float(rated_lv_current_amps(lat.rated_kva, lat.rated_v_ll))
            k_fleet[:, j] = effective_load_pu(
                load.i_r_a,
                load.i_y_a,
                load.i_b_a,
                i_rated,
                i_neutral=load.i_n_a,
                gamma=lat.gamma_neutral,
            )
            amb_eff_fleet[:, j] = _solar_effective_ambient(amb, lat.solar_gain_k, cfg.dt_min)
            tp = lat.effective_thermal_params()
            delta_or[j] = float(tp.delta_theta_or_k)
            tau_o[j] = float(tp.tau_o_min)
            h_g_r[j] = float(tp.h_g_r_k)
            moisture_arr[j] = lat.moisture_pct
            repair_arr[j] = lat.repair_history

        from engine.physics import ThermalParams

        fleet_params = ThermalParams(delta_theta_or_k=delta_or, tau_o_min=tau_o, h_g_r_k=h_g_r)
        traj = IEC60076ThermalModel(fleet_params).simulate(
            k_fleet, amb_eff_fleet, dt_min=cfg.dt_min
        )

        # 4. Calibrate SIMULATOR ASSUMPTION failure hazard to configured annual rate
        calibration = calibrate_base_hazard(
            theta_h_fleet=traj.theta_h_c,
            moisture_fleet=moisture_arr,
            repair_fleet=repair_arr,
            dt_min=cfg.dt_min,
            cfg=cfg.hazard,
        )

        # 5. Materialize restricted truth records and utility-only observed windows
        truth_records: dict[str, TrueTransformerRecord] = {}
        observed_cache: dict[str, ObservedWindow] = {}
        obs_rng = np.random.default_rng(cfg.seed + 1000)

        for j, (lat, load, amb) in enumerate(
            zip(latents_list, loads_list, ambients_list, strict=True)
        ):
            lam, fail_prob = evaluate_unit_hazard(
                theta_h_c=traj.theta_h_c[:, j],
                moisture_pct=lat.moisture_pct,
                repair_history=lat.repair_history,
                base_per_yr=calibration.calibrated_base_per_yr,
                dt_min=cfg.dt_min,
                cfg=cfg.hazard,
            )
            rec = TrueTransformerRecord(
                latents=lat,
                timestamps_utc=weather.timestamps_utc,
                i_r_true_a=load.i_r_a,
                i_y_true_a=load.i_y_a,
                i_b_true_a=load.i_b_a,
                i_n_true_a=load.i_n_a,
                v_r_true_v=load.v_r_v,
                v_y_true_v=load.v_y_v,
                v_b_true_v=load.v_b_v,
                ambient_true_c=amb,
                k_eff_true=k_fleet[:, j],
                theta_o_true_c=traj.theta_o_c[:, j],
                theta_h_true_c=traj.theta_h_c[:, j],
                hazard_rate_per_yr=lam,
                cum_failure_prob=fail_prob,
            )
            truth_records[lat.dt_id] = rec
            observed_cache[lat.dt_id] = generate_observed_series(
                rec, dt_min=cfg.dt_min, cfg=cfg.obs_noise, rng=obs_rng
            )

        return cls(
            config=cfg,
            load_pool=pool,
            weather=weather,
            truth_records=truth_records,
            observed_cache=observed_cache,
            calibration=calibration,
        )

    @property
    def dt_ids(self) -> tuple[str, ...]:
        return tuple(self._observed.keys())

    @property
    def scenario_dt_ids(self) -> dict[str, str]:
        return dict(self._scenario_to_dt)

    @property
    def n_steps(self) -> int:
        first = next(iter(self._observed.values()))
        return len(first.timestamps_utc)

    def observe(self, dt_id: str, window: tuple[int, int] | None = None) -> ObservedWindow:
        """Return strictly utility-observable data for dt_id over [start, end) step window."""
        if dt_id not in self._observed:
            raise KeyError(f"Unknown dt_id: {dt_id!r}")
        obs = self._observed[dt_id]
        if window is None:
            return slice_observed_window(obs, 0, len(obs.timestamps_utc))
        start, end = window
        if start < 0 or end > len(obs.timestamps_utc) or start >= end:
            raise ValueError(f"Invalid window {window} for length {len(obs.timestamps_utc)}")
        return slice_observed_window(obs, start, end)

    def rollout(
        self,
        dt_id: str,
        action_schedule: ActionSchedule,
        seed: int = 42,
    ) -> RolloutOutcome:
        """Evaluate true counterfactual outcome under action_schedule (SIMULATOR ASSUMPTION)."""
        if dt_id not in self._truth:
            raise KeyError(f"Unknown dt_id: {dt_id!r}")
        rec = self._truth[dt_id]
        lat = rec.latents
        rng = np.random.default_rng(seed)

        i_r = rec.i_r_true_a.copy()
        i_y = rec.i_y_true_a.copy()
        i_b = rec.i_b_true_a.copy()
        n_steps = len(i_r)
        cooling_reduction = 0.0
        total_cost = 0.0
        total_hours = 0.0
        probes: list[ProbeReading] = []

        for ev in action_schedule.events:
            cost_inr, crew_hrs, _rev = ACTION_ECONOMICS_INR[ev.action]
            total_cost += cost_inr
            total_hours += crew_hrs

            s0 = int(np.clip(ev.start_step, 0, n_steps - 1))
            s1 = n_steps if ev.duration_steps is None else min(n_steps, s0 + ev.duration_steps)
            mag = float(np.clip(ev.magnitude, 0.0, 1.0))

            if ev.action is ActionType.PHASE_REBALANCE:
                # Shift single-phase feeders toward balanced 3-phase mean (85% achievable)
                eff = 0.85 * mag
                mean_i = (i_r[s0:s1] + i_y[s0:s1] + i_b[s0:s1]) / 3.0
                i_r[s0:s1] = i_r[s0:s1] * (1.0 - eff) + mean_i * eff
                i_y[s0:s1] = i_y[s0:s1] * (1.0 - eff) + mean_i * eff
                i_b[s0:s1] = i_b[s0:s1] * (1.0 - eff) + mean_i * eff
            elif ev.action is ActionType.LOAD_TRANSFER:
                factor = 1.0 - 0.22 * mag
                i_r[s0:s1] *= factor
                i_y[s0:s1] *= factor
                i_b[s0:s1] *= factor
            elif ev.action is ActionType.EMERGENCY_DERATE:
                hours = (np.arange(s0, s1, dtype=np.float64) * (self.config.dt_min / 60.0)) % 24.0
                peak_mask = (hours >= 13.0) & (hours <= 23.0)
                factor = np.where(peak_mask, 1.0 - 0.30 * mag, 1.0)
                i_r[s0:s1] *= factor
                i_y[s0:s1] *= factor
                i_b[s0:s1] *= factor
            elif ev.action is ActionType.COOLING_SERVICE:
                cooling_reduction = max(cooling_reduction, 0.85 * mag)
            elif ev.action is ActionType.PROBE_OIL_MOISTURE:
                meas = float(np.clip(lat.moisture_pct + rng.normal(0.0, 0.15), 0.2, 6.0))
                interp = "elevated_moisture_risk" if meas >= 2.2 else "normal_dry_paper"
                probes.append(
                    ProbeReading(
                        probe_type=ev.action,
                        step=s0,
                        metric_name="paper_moisture_pct",
                        measured_value=round(meas, 2),
                        unit="%",
                        interpretation=interp,
                    )
                )
            elif ev.action is ActionType.PROBE_CT_CLAMP:
                meas_ratio = float(np.clip(lat.ct_ratio_error + rng.normal(0.0, 0.02), 0.4, 1.8))
                interp = (
                    "ct_miscalibration_detected" if abs(meas_ratio - 1.0) > 0.08 else "ct_ratio_ok"
                )
                probes.append(
                    ProbeReading(
                        probe_type=ev.action,
                        step=s0,
                        metric_name="meter_to_clamp_current_ratio",
                        measured_value=round(meas_ratio, 3),
                        unit="ratio",
                        interpretation=interp,
                    )
                )
            elif ev.action is ActionType.PROBE_IR_THERMOGRAPHY:
                meas_oil = float(rec.theta_o_true_c[s0] + rng.normal(0.0, 1.2))
                interp = (
                    "cooling_degradation_confirmed"
                    if lat.cooling_rise_mult > 1.15
                    else "radiator_cooling_nominal"
                )
                probes.append(
                    ProbeReading(
                        probe_type=ev.action,
                        step=s0,
                        metric_name="ir_top_oil_temp_c",
                        measured_value=round(meas_oil, 1),
                        unit="degC",
                        interpretation=interp,
                    )
                )

        i_n = complex_phasor_neutral_current(i_r, i_y, i_b)
        i_rated = float(rated_lv_current_amps(lat.rated_kva, lat.rated_v_ll))
        k_eff = effective_load_pu(i_r, i_y, i_b, i_rated, i_neutral=i_n, gamma=lat.gamma_neutral)
        amb_eff = _solar_effective_ambient(rec.ambient_true_c, lat.solar_gain_k, self.config.dt_min)

        tp = lat.effective_thermal_params(cooling_service_reduction=cooling_reduction)
        traj = IEC60076ThermalModel(tp).simulate(k_eff, amb_eff, dt_min=self.config.dt_min)

        _lam, fail_prob = evaluate_unit_hazard(
            theta_h_c=traj.theta_h_c,
            moisture_pct=lat.moisture_pct,
            repair_history=lat.repair_history,
            base_per_yr=self.calibration.calibrated_base_per_yr,
            dt_min=self.config.dt_min,
            cfg=self.config.hazard,
        )
        failed = bool(rng.random() < fail_prob)

        return RolloutOutcome(
            dt_id=dt_id,
            seed=seed,
            peak_hotspot_c=round(float(traj.theta_h_c.max()), 3),
            baseline_peak_hotspot_c=round(float(rec.theta_h_true_c.max()), 3),
            failure_probability=round(fail_prob, 6),
            baseline_failure_probability=round(rec.cum_failure_prob, 6),
            failure_risk_reduction=round(rec.cum_failure_prob - fail_prob, 6),
            failed_in_rollout=failed,
            cost_inr=round(total_cost, 2),
            crew_hours=round(total_hours, 2),
            probe_readings=tuple(probes),
        )

    def benchmark_truth_record(self, dt_id: str) -> TrueTransformerRecord:
        """Benchmark-only accessor; callers must be inside engine/bench."""
        return self._truth[dt_id]
