# HOTSPOT (`CausalTwin`) — Adversarial Judge Q&A & Provenance Defense

> Every numeric claim below is tied to its provenance class (`MEASURED`, `SOURCED`, `SCENARIO`, or `VISION`) in [`claims.yaml`](../claims.yaml) and generated results in `results/*.json`. Failure hazards and counterfactual outcomes are explicitly labelled **SIMULATOR ASSUMPTION**.

---

## 1. How can a digital twin infer internal winding temperature without oil or winding sensors?
- **Answer (`MEASURED` mechanics + `SCENARIO`/`SIMULATOR ASSUMPTION` fleet results):**
  - `engine/twin` combines calibrated IEC 60076-7 / IEEE C57.91 zero-order-hold (ZOH) thermal differential equations (`tau_o`, `delta_theta_or`, `r_loss_ratio`, `gamma_neutral`) with a residual learner (`ridge` default or `lightgbm`) and split/rolling conformal intervals (`RollingConformalCalibrator` with ACI).
  - Test-time prediction accepts strictly `MeterInputs` (`i_r_a`, `i_y_a`, `i_b_a`, `i_n_a`, `ambient_c`); `oil_temp_c` and `hotspot_temp_c` are structurally absent from the prediction signature (`test_truth_isolation.py`).
  - **Vectorised CPU speed:** `7.58 ms` to score 1,000 transformers over 24 hours on CPU (`results/physics_sanity.json`).
  - **Simulated coverage:** `83.9%` empirical 90% interval coverage (`21.4 °C` mean width) across 1,200 simulated transformer evaluations (`results/benchmark.json`).

## 2. Why did `physics_plus_residual` lose to `persistence` on the real `ETTm1.csv` benchmark?
- **Answer (`MEASURED` in `results/twin_validation.json` & `docs/DEVIATIONS.md`):**
  - The Kaggle Indian single-transformer IoT dataset (`OTI`, `WTI`, `ATI`, `IL1-IL3`, `INUT`) is not present without Kaggle credentials, so Tier-A fallback selected `ETTm1.csv` (`69,680` rows, `15`-min).
  - `ETTm1.csv` has **no ambient temperature (`ATI`)**, **no 3-phase current imbalance**, and **no winding hot-spot (`WTI`)**. Our adapter maps apparent loads onto a 100 kVA proxy scale with a **fixed 20 °C ambient baseline**, so seasonal winter ambient drops down to `-4.2 °C` enter directly into the model residual (`12.51 °C` oil RMSE for `physics_plus_residual` vs `4.91 °C` for zero-sensor `persistence`).
  - We report this failure explicitly instead of tuning thresholds or fabricating an instrumented Indian feeder dataset.

## 3. Why is the causal graph non-circular if physics equations are already baked in?
- **Answer (`engine/causal/discovery.py` + `results/causal_validation.json`):**
  - Known heat-transfer mechanisms (`load -> temp`, `ambient -> temp`) are declared `PHYSICS_FIXED` (`build_link_assumptions`) rather than "rediscovered" as benchmark trophies.
  - `tigramite.LPCMCI` + `causal-learn` `CDNOD` (with Chow structural-break F-test) operate **strictly on physics residuals** with seam-masked block bootstraps (`row_mask` across splice boundaries) to detect unmodelled regime shifts, diurnal unbalance drivers, or sensor bias.

## 4. What happens when two physical faults look identical in smart-meter data (wet paper insulation, bad rewinding, theft)?
- **Answer (`Truth Rule 7` & `results/causal_validation.json`):**
  - Meter currents and ambient weather carry zero direct observability of paper moisture (`H_moisture`), poor local rewinding, or upstream theft.
  - In `engine/causal/hypotheses.py`, hypotheses sharing equivalent likelihood on available channels trigger **`status = CANNOT_TELL`** rather than guessing.
  - On `DT-SCEN-MOISTURE` (`3.8%` thermally silent moisture), meter-only data outputs `CANNOT_TELL` (`P(H_moisture) = 0.303` pre-probe) and proposes `probe_oil_moisture` (`₹2,500` `SCENARIO` cost). After the oil BDV reading (`3.85%`), posterior collapses to **`P(H_moisture) = 1.00`** and `IDENTIFIED`, allowing safe downstream decisions.

## 5. Why is the raw 30-day failure delta vs `LightGBM + TreeSHAP` (`P2`) small (`+0.0036`), and why do you claim a win anyway?
- **Answer (`MEASURED` on `SIMULATOR ASSUMPTION` in `results/benchmark.json`, `git 200e64b`, 30 seeds):**
  - Under a fixed 24 crew-hour budget, both `P4_causaltwin` (`0.1573` failures prevented) and `P2_lgbm_treeshap` (`0.1538` failures prevented; paired delta `+0.0036`, `95% CI [-0.0052, +0.0141]`) capture high-risk units.
  - However, under Protocol v1.1 (`net_value_per_hour` allocation), Hotspot refuses negative-ROI truck rolls, stopping at **`20.93` crew-hours (`₹35,567` spend)** whereas `P2` spends **`23.45` crew-hours (`₹66,883` spend)**:
    - **Failures prevented / ₹1 lakh:** `0.4689` (`P4`) vs `0.2371` (`P2`) — **+97.8%** more failures prevented per rupee.
    - **Failures prevented / 100 crew-h:** `0.7674` (`P4`) vs `0.6566` (`P2`) — **+16.9%** more failures prevented per crew-hour.
    - **Cost per failure prevented:** **`₹2.26 lakh`** (`P4`) vs **`₹4.45 lakh`** (`P2`).
  - Both raw failures and efficiency metrics are exposed cleanly on `/benchmark`.

## 6. Where does Hotspot explicitly lose?
- **Answer (`results/benchmark.json::where_we_lose`):**
  1. **`moisture_silent`:** `P2` achieves slightly higher raw risk reduction (`0.00020` vs `0.00000`), and `P0_do_nothing` has better net economic value (`₹0` vs `₹-200`) due to probe spend + UCB conservatism.
  2. **`ct_error`:** `P3_unconstrained_l1_cf` (`0.00262` vs `0.00063`) and `P0` (`₹0` vs `₹-135.22`) beat `P4` on raw/economic slices.
  3. **`fleet_primary_10pct` ablations:** `P4_no_physics_prior` edges raw `failures_prevented` (`0.1637` vs `0.1573`), `P4_no_ensemble` edges `failures_prevented_per_lakh_inr` (`0.5129` vs `0.4689`) at the cost of lower conformal coverage (`78.5%` vs `83.9%`), and `P4_no_probe_planner` incurs fewer false-alarm truck rolls (`1.067` vs `1.967`).
  4. **`sensitivity_5pct`:** `P1_threshold_80pct` achieves `0.07998` vs `0.07680` at low (5%/yr) baseline hazard.

## 7. Can the LLM fabricate amp targets, costs, or Hindi safety limits?
- **Answer (`engine/llm/guard.py` + `engine/tests/test_llm.py`):**
  - **No causal authority:** `LLMClient` never chooses actions, thresholds, or probes; it formats pre-computed decision JSON into 3-line English/Hindi lineman instructions and 2-sentence explanations.
  - **Deterministic Number Guard:** `verify_numbers_against_source` extracts all numeric literals, temperatures, percentages, Indian-comma rupee amounts, and time ranges, falling back to verified templates if any ungrounded number appears.
  - **Honest offline metering & timing:** Without a live LLM provider (`offline-template-v1`), `tokens_in = 0, tokens_out = 0` is recorded (disclosed as `live LLM NOT MEASURED`). Hindi text is stamped `PENDING_NATIVE_SPEAKER_REVIEW`, and `phase_rebalance` specifies completion **before the 13:00 peak (13:00–23:00 stress window)**.

## 8. Is any utility pilot, customer deployment, or field-proven ROI claimed?
- **Answer (`Truth Rule 6`):**
  - **No.** Zero utility customers, pilots, or live deployments exist or are implied. All failure hazards, action costs (`₹3,500` phase rebalance vs `₹3.20 lakh` replacement), and India-wide failure cadence figures (`24 s`, `₹21,450 crore/yr` in `claims.yaml`) are explicitly tagged **`SIMULATOR ASSUMPTION`** or **`SCENARIO`**.
