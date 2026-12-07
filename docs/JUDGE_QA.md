# HOTSPOT (`CausalTwin`) — Adversarial Judge Q&A & Provenance Defense

> Every numeric claim below is tied to its provenance class (`MEASURED`, `SOURCED`, `SCENARIO`, or `VISION`) in [`claims.yaml`](../claims.yaml) and generated results in `results/*.json`. Failure hazards and counterfactual outcomes are explicitly labelled **SIMULATOR ASSUMPTION**.

---

## 1. How can a digital twin infer internal winding temperature without oil or winding sensors?
- **Answer (`MEASURED` mechanics + `SIMULATOR ASSUMPTION` fleet coverage):**
  - `engine/twin` combines calibrated IEC 60076-7 / IEEE C57.91 zero-order-hold (ZOH) thermal differential equations (`tau_o`, `delta_theta_or`, `r_loss_ratio`, `gamma_neutral`) with a residual learner (`ridge` default or `lightgbm`) and split/rolling conformal intervals (`RollingConformalCalibrator` with ACI).
  - Test-time prediction accepts strictly `MeterInputs` (`i_r_a`, `i_y_a`, `i_b_a`, `i_n_a`, `ambient_c`); `oil_temp_c` and `hotspot_temp_c` are structurally absent from the prediction signature (`test_truth_isolation.py`).
  - **Vectorised CPU speed:** `7.58 ms` to score 1,000 transformers over 24 hours on CPU (`results/physics_sanity.json`).
  - **Simulated coverage (`CEEW_REAL` 30-seed fleet):** `82.8%` empirical 90% interval coverage (`21.32 °C` mean width) across 1,200 simulated transformer evaluations (`results/benchmark.json`).

## 2. How did the Thermal Twin perform on real Kaggle Indian transformer telemetry?
- **Answer (`MEASURED` in `results/twin_validation.json` & `docs/DATA_REPORT.md`):**
  - With the real Kaggle Indian IoT CSVs active (`data/kaggle_iot/CurrentVoltage.csv` + `Overview.csv`, `19,376` aligned steps at `dt = 15 min`), `WTI` is a degenerate binary `0/1` flag while `OTI` (top oil), `ATI` (ambient), `IL1–IL3`, and `INUT` carry real physical units. We therefore score held-out `OTI` directly (`3,875` contiguous test steps) and propagate the winding gradient prior.
  - **Overall Oil RMSE:** `3.30 °C` (`MAE = 2.59 °C`, `93.0%` coverage) for `physics_plus_residual` vs `5.46 °C` (`lightgbm_only`), `5.50 °C` (`physics_only`), and `7.08 °C` (`persistence`).
  - **Hot-Afternoon Heatwave Shift (`ambient >= 35.00 °C`, `534` steps):** `physics_only` (`5.04 °C`, `93.1%` coverage) and `physics_plus_residual` (`5.07 °C`) cut error roughly in half relative to `lightgbm_only` (`9.43 °C`, `58.6%` coverage) and `persistence` (`10.70 °C`, `49.6%` coverage). Note: `physics_plus_residual` slightly trails `physics_only` on the hot-shift slice (`5.07 vs 5.04 °C`), logged in `ablations_where_physics_does_not_win`.

## 3. Why is the causal graph non-circular if physics equations are already baked in?
- **Answer (`engine/causal/discovery.py` + `results/causal_validation.json`):**
  - Known heat-transfer mechanisms (`load -> temp`, `ambient -> temp`) are declared `PHYSICS_FIXED` (`build_link_assumptions`) rather than "rediscovered" as benchmark trophies.
  - `tigramite.LPCMCI` + `causal-learn` `CDNOD` (with Chow structural-break F-test) operate **strictly on physics residuals** with seam-masked block bootstraps (`row_mask` across splice boundaries) to detect unmodelled regime shifts, diurnal unbalance drivers, or sensor bias.

## 4. What happens when two physical faults look identical in smart-meter data (wet paper insulation, bad rewinding, theft)?
- **Answer (`Truth Rule 7` & `results/causal_validation.json`):**
  - Meter currents and ambient weather carry zero direct observability of paper moisture (`H_moisture`), poor local rewinding, or upstream theft.
  - In `engine/causal/hypotheses.py`, hypotheses sharing equivalent likelihood on available channels trigger **`status = CANNOT_TELL`** rather than guessing.
  - On `DT-SCEN-MOISTURE` (`3.8%` thermally silent moisture), meter-only data outputs `CANNOT_TELL` (`P(H_moisture) = 0.303` pre-probe) and proposes `probe_oil_moisture` (`₹2,500` `SCENARIO` cost). After the oil BDV reading (`3.85%`), posterior collapses to **`P(H_moisture) = 1.00`** and `IDENTIFIED`.

## 5. Why is your raw 30-day failure delta vs `LightGBM + TreeSHAP` (`P2`) near parity (`-0.0010`), and why do you claim a win anyway?
- **Answer (`MEASURED` on `SIMULATOR ASSUMPTION` + `CEEW_REAL` in `results/benchmark.json`, `30` seeds):**
  - Under a fixed 24 crew-hour budget driven by real Mathura smart-meter loads (`CEEW_REAL`, `12/38` summer meters retained), `P4_causaltwin` (`0.1300` failures prevented) and `P2_lgbm_treeshap` (`0.1310`; paired delta `-0.0010`, `95% CI [-0.0203, +0.0186]`) achieve indistinguishable raw 30-day failure prevention counts.
  - Crucially, under Protocol v1.1 (`net_value_per_hour` allocation), Hotspot refuses negative-ROI truck rolls—stopping at **`21.27` crew-hours (`₹34,733` spend)** whereas `P2` spends **`23.30` crew-hours (`₹67,817` spend)** (`P3` spends `₹67,117`):
    - **Failures prevented / ₹1 lakh:** `0.3853` (`P4`) vs `0.1981` (`P2`) — **+94.5%** more failures prevented per rupee.
    - **Failures prevented / 100 crew-h:** `0.6156` (`P4`) vs `0.5637` (`P2`) — **+9.2%** more failures prevented per crew-hour.
    - **Cost per failure prevented:** **`₹3.33 lakh`** (`P4`) vs **`₹6.15 lakh`** (`P2`) and **`₹15.02 lakh`** (`P3`).
    - Because `P5_oracle` retains `failures_per_hour`, `P4` exhibits negative `regret_loss_inr_vs_oracle` (`₹-18,190`), documented in [`docs/DEVIATIONS.md`](DEVIATIONS.md).

## 6. Where does Hotspot explicitly lose?
- **Answer (`results/benchmark.json::where_we_lose`):**
  1. **Scenario slices (`moisture_silent`, `ct_error`, `heatwave_cluster`, `cooling_degraded`, `shap_trap`):** `P2`/`P3` capture tiny non-zero raw risk (`0.00017–0.00256`) where `P4` abstains or routes via probes, giving `P4` slightly negative mean net value (`₹-92` to `₹-1,200`) vs `P0_do_nothing` (`₹0`), and `P4_no_probe_planner` slightly edges `shap_trap` (`0.00988 vs 0.00972`).
  2. **`fleet_primary_10pct`:** `P4_no_physics_prior` achieves higher raw `failures_prevented` (`0.1435` vs `0.1300`), and `P4_no_probe_planner` achieves higher `failures_prevented_per_lakh_inr` (`0.4357` vs `0.3853`) and fewer false-alarm truck rolls (`1.57` vs `3.17`).
  3. **Sensitivity slices:** `P2_lgbm_treeshap` leads raw failures at `5%` (`0.06125` vs `0.05505`), and `P3_unconstrained_l1_cf` leads raw failures at `10%` (`0.13174` vs `0.1300`).

## 7. Can the LLM fabricate amp targets, costs, or Hindi safety limits?
- **Answer (`engine/llm/guard.py` + `engine/tests/test_llm.py`):**
  - **No causal authority:** `LLMClient` never chooses actions, thresholds, or probes; it formats verified decision JSON into 3-line English/Hindi lineman instructions and 2-sentence explanations.
  - **Deterministic Number Guard:** `verify_numbers_against_source` validates all extracted numbers, percentages, temperatures, Indian-comma currency values, time ranges, and DT IDs against source JSON. Offline fallback records `tokens_in = 0, tokens_out = 0` (`live LLM NOT MEASURED`), stamps Hindi with `PENDING_NATIVE_SPEAKER_REVIEW`, and specifies completion **before 13:00 peak (13:00–23:00 stress window)**.

## 8. Is any utility pilot, customer deployment, or field-proven ROI claimed?
- **Answer (`Truth Rule 6`):**
  - **No.** Zero utility customers, pilots, or deployments exist or are implied. National 1.3M annual DT failure volume cites Nov 2025 CEA Standardisation Cell coverage (`scale_india_dt_failures_annual`), while 24-second cadence (`scale_india_dt_failures_cadence`), `₹21,450 crore` failure cost, hazard curves, and counterfactual outcomes are explicitly labelled **`SCENARIO`** or **`SIMULATOR ASSUMPTION`**.
