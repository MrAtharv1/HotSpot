# HOTSPOT (`CausalTwin`) — Pre-Registered Benchmark Protocol (Phase 6)

> **Pre-Registration Rule:** This protocol is committed BEFORE executing `make bench`.
> Metrics, policies, seeds, budgets, feature-to-lever mappings, and win/loss criteria
> MUST NOT be altered post-hoc after inspecting results. Any deviation requires a
> logged entry in `docs/DEVIATIONS.md`.
>
> **Provenance & Simulator Notice (Truth Rule 6):** All failure counts, risk
> reductions, crew costs, and counterfactual rollouts are `MEASURED` outputs on a
> `SIMULATOR ASSUMPTION` world (`engine/world`). No field-proven utility deployment
> is claimed.

## 1. Experimental Design & Seeds

- **Primary Seeds (`n = 30`):** Integer seeds `100, 101, ..., 129` (paired across all policies).
- **Verifier Independent Re-Run Check:** Seeds `100, 101, 102, 103, 104` (5 seeds); outputs must match bit-for-bit on a clean checkout.
- **Fleet per Seed:** `40` distribution transformers × `30` days (`15`-min intervals = `2,880` steps/unit), comprising all `6` canonical scenarios (`benign_spike`, `shap_trap`, `heatwave_cluster`, `cooling_degraded`, `moisture_silent`, `ct_error`) plus `34` heterogeneous fleet units across `40–120%` target peak loadings (`1,200` paired transformer evaluations total across 30 seeds).
  - *Laptop CPU Feasibility Note:* Default `40 × 30d × 30 seeds` runs in under 2 minutes on a laptop CPU; CLI supports `--n-transformers 200 --n-days 120` for full-scale batch runs.
- **Time-Blocked Evaluation Split:**
  - **Observation Window:** Days `0–14` (`steps [0, 1344)`). Every policy `P0–P4` sees ONLY `world.observe(dt_id, window=(0, 1344))`.
  - **Action Execution & Scoring Horizon:** Actions take effect at `start_step = 1344` (Day 14) and are scored by `world.rollout(dt_id, schedule, seed)` over the full horizon (`baseline_failure_probability - acted_failure_probability` isolates exact post-action survival gain).
- **Shared Crew-Hour Budget:** `24.0` crew-hours per fleet per seed (identical across `P1–P5` and all `P4` ablations).
- **Shared Action Set & `SCENARIO` Economics:** Every policy maps decisions onto the identical `DecisionConfig` action ladder (`no_action`, `partial_curtailment`, `feeder_load_transfer`, `phase_rebalance`, `termination_fuse_fix`, `oil_filtration_drying`, `transformer_swap`, plus safe diagnostic probes for `P4` where probe crew-hours and costs are deducted from the same budget).
- **Failure-Rate Sensitivity Sweep:** Run across `5%`, `10%` (primary), and `15%` calibrated annual fleet failure rates (`n = 10` paired seeds `[100..109]` per sensitivity level for `5%` and `15%`, full `30` seeds for primary `10%`).

## 2. Policies (Identical Data, Action Set, and Crew Budget)

| ID | Name | Information Access | Decision Rule |
|---|---|---|---|
| **P0** | `do_nothing` | None | Takes `no_action` on all units (baseline zero-cost reference). |
| **P1** | `threshold_80pct` | `world.observe` | Flags units with 99th-percentile observed phase loading greater than `0.80 pu`; dispatches `feeder_load_transfer` (if balanced) or `phase_rebalance` (if imbalance ratio greater than `1.15`) in descending order of peak loading until the `24.0` crew-hour budget is spent. |
| **P2** | `lgbm_treeshap` | `world.observe` + historical training fleet (disjoint seed `seed + 10_000`) | Trains `LGBMRegressor` on observable meter/weather summary features predicting historical failure risk, computes `shap.TreeExplainer` attributions per test unit, maps the highest positive-SHAP feature to its **best reasonable physical lever** (table below), and allocates the `24.0` crew-hour budget by highest predicted risk per crew-hour. |
| **P3** | `unconstrained_l1_cf` | Same trained `LGBMRegressor` as `P2` + `world.observe` | Finds the minimal-L1 perturbation in standardized feature space (with NO physics and NO actionability constraints) that lowers predicted risk below threshold. Maps resulting perturbation to the nearest available lever (when the minimal L1 move modifies an unactionable weather/age feature, falls back to blunt curtailment/service). Allocates within the `24.0` crew-hour budget. |
| **P4** | `hotspot_causaltwin` | `world.observe` (+ paid probe readings within budget) | Runs IEC physics thermal twin (`engine/twin`), hypothesis posterior (`engine/causal`), `B=30` bootstrap action evaluation (`engine/decide`), VOI probe planner (deducting probe cost & crew-hours before acting), and greedy value-per-crew-hour fleet allocation within the `24.0` crew-hour budget. |
| **P5** | `oracle` | `world.benchmark_truth_record` + `world.rollout` | Evaluates true rollout failure-risk reduction of every candidate action on every unit and allocates the `24.0` crew-hour budget to maximize true failures prevented (unreachable upper bound). |

### P2 (`LightGBM + TreeSHAP`) Best Reasonable Feature-to-Lever Mapping

To prevent any strawman accusation, `P2` receives the strongest defensible domain mapping from top positive TreeSHAP feature to real physical lever:

| Top Positive TreeSHAP Feature | Mapped Real Lever | Rationale |
|---|---|---|
| `imbalance_ratio`, `neutral_pu_p95` | `phase_rebalance` | Directly relieves asymmetric single-phase & neutral loading. |
| `peak_pu_p99`, `mean_pu`, `load_x_ambient` | `feeder_load_transfer` | Best general-purpose load reduction without customer curtailment penalty. |
| `ambient_p95`, `night_ambient_p90` | `partial_curtailment` | Ambient weather cannot be intervened on directly; peak afternoon/evening curtailment is the nearest thermal relief lever. |
| `voltage_sag_slope`, `install_year` | `termination_fuse_fix` | Closest maintenance lever for aged units or apparent feeder/contact impedance anomalies. |

## 3. Pre-Registered `P4` Ablations

1. **`P4_no_physics_prior`**: Replaces the IEC thermal ODE inside decision evaluation with an empirical load/ambient linear thermal proxy (no oil thermal inertia `tau_o` or nonlinear `K^2` / `K^y` heating).
2. **`P4_no_ensemble`**: Uses `B = 1` point estimate instead of the `B = 30` block-bootstrap ensemble (removes 90% UCB uncertainty conservatism).
3. **`P4_no_probe_planner`**: Disables the VOI probe planner (never runs diagnostic probes even on `CANNOT_TELL` units).

## 4. Primary & Secondary Metrics (Paired 95% Bootstrap CIs, 2,000 Resamples)

1. **Failures prevented at fixed crew budget (`24.0` crew-h)** — primary headline metric (`P4 - P2` paired difference + 95% CI).
2. **Cost per failure prevented (INR / prevented failure)** and **failures prevented per ₹1 lakh** / **per 100 crew-hours**.
3. **False-alarm truck rolls** — count of `truck_roll=True` dispatches on low-risk units whose true baseline failure probability is less than `0.015` AND true risk reduction is less than `0.003`.
4. **Regret vs Oracle (`P5`)** — both failure-prevention gap (`P5 - policy`) and economic loss regret (`E[loss(policy)] - E[loss(P5)]`, INR).
5. **Causal Graph F1 & SHD** — evaluated via `engine/bench/causal_eval.py` across simulator residual-driver setups.
6. **Thermal Twin 90% Interval Coverage & Mean Width** — empirical coverage of `P4`'s inferred peak hot-spot 90% interval against true simulated peak hot-spot across all `1,200` fleet units.

## 5. Win Criteria & Mandatory "Where We Lose" Reporting

- **Headline Win Criterion:** `P4` (`Hotspot / CausalTwin`) achieves strictly higher mean failures prevented than `P1` (`threshold_80pct`), `P2` (`lgbm_treeshap`), and `P3` (`unconstrained_l1_cf`) at the fixed `24.0` crew-hour budget, with the paired 95% bootstrap CI of `(P4 - P2)` strictly above `0`, AND lower or equal false-alarm truck rolls than `P1` and `P2`.
- **Mandatory Loss Table (`where_we_lose`):** Any canonical scenario, sensitivity regime, or metric where `P4` is beaten by any non-oracle policy (`P0–P3`) or ablation — or captures less than `35%` of `P5` oracle preventable risk — is automatically recorded in `results/benchmark.json["where_we_lose"]` and `results/benchmark_contract.json["losses_and_failure_modes"]`.