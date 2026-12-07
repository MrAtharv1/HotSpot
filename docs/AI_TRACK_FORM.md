# HOTSPOT (`CausalTwin`) — AI Track Technical Disclosure Form

- **Generated UTC:** `2026-12-07T16:50:37.746823+00:00`
- **Platform:** `Windows-10-10.0.26300-SP0` (`Python 3.11.7`)
- **Telemetry Source:** `results\telemetry.jsonl` (`96` recorded span(s))

## 1. Models & Provider

- **LLM (Text-Only Word Layer):** `offline-template-v1` (configured `LLM_PROVIDER=none`; zero causal authority, strictly gated by `engine/llm/guard.py` Number Guard)
- **Causal Discovery:** `tigramite.LPCMCI` (`tigramite==5.2.10.1`) + CD-NOD (`causal-learn==0.1.4.8`) + Chow structural-break F-test
- **Physics Twin & ML Baselines:** IEC 60076-7 / IEEE C57.91 ZOH physics core + `scikit-learn==1.9.1` + `lightgbm==4.7.0`

## 2. Datasets

- **Data Report:** Present ([DATA_REPORT.md](docs/DATA_REPORT.md))
- **Profiled CSVs (`results/preflight_report.json`):**
  - `data\ceew_mathura_SYNTHETIC.csv` [SYNTHETIC_STANDIN]: 960 rows x 6 cols, mode sampling interval `180.0 s`
  - `data\ETTm1.csv` [REAL_CSV]: 69680 rows x 8 cols, mode sampling interval `900.0 s`
  - `data\kaggle_iot_SYNTHETIC.csv` [SYNTHETIC_STANDIN]: 672 rows x 15 cols, mode sampling interval `900.0 s`

## 3. Fine-Tuning

- none

## 4. Training & Calibration Times

- **Calibrated Physics Summary (`twin_validation.json`):** `tau_o=480.0 min, delta_theta_or=20.0 K, train_oil_rmse=4.887 C`
  - `engine.twin.model.ZeroSensorThermalTwin.fit` (1 run(s)): mean `105.521 ms`, max `105.521 ms`
  - Causal discovery (`discovery` stage, 4 run(s)): mean `5482.055 ms`, max `7979.350 ms`

## 5. Token Usage (3 Representative Scenarios)

| Scenario | Function | Samples | Mean Tokens In | Mean Tokens Out | Model ID | p50 Latency (ms) |
|---|---|---:|---:|---:|---|---:|
| Explain an alert | `explain_recommendation` | 2 | 0 (offline template; live LLM NOT MEASURED) | 0 (offline template; live LLM NOT MEASURED) | `offline-template-v1` | 0.312 |
| English work order | `generate_work_order_en` | 2 | 0 (offline template; live LLM NOT MEASURED) | 0 (offline template; live LLM NOT MEASURED) | `offline-template-v1` | 0.236 |
| Hindi work order | `generate_work_order_hi` | 2 | 0 (offline template; live LLM NOT MEASURED) | 0 (offline template; live LLM NOT MEASURED) | `offline-template-v1` | 0.690 |

## 6. End-to-End Latency Split by Stage

| Stage | Samples | p50 Latency (ms) | p95 Latency (ms) | Max Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| `load` | 1 | 53.719 | 53.719 | 259.32 |
| `twin` | 2 | 65.696 | 101.538 | 259.32 |
| `discovery` | 4 | 5404.998 | 7608.270 | 259.77 |
| `ladder` | 48 | 247.664 | 270.321 | 275.47 |
| `probe` | 24 | 0.118 | 0.181 | 275.48 |
| `llm` | 6 | 0.333 | 0.787 | 275.93 |
| `api` | 11 | 4.241 | 6652.260 | 275.93 |

## 7. Hardware / GPU

- none; CPU: 12th Gen Intel(R) Core(TM) i5-12400F, RAM: 15.84 GB

## 8. Embedding / Vector DB

- not used

## 9. Pipeline Description

1. **Zero-Sensor Thermal Twin (`engine/twin`):** Infers top-oil and winding hot-spot temperatures strictly from observable 3-phase smart-meter currents, neutral current, and ambient temperature using ZOH IEC 60076-7 thermal dynamics plus time-blocked split-conformal uncertainty intervals (test-time oil/winding sensors masked).
2. **Non-Circular Causal & Epistemic Layer (`engine/causal`):** Fixes known physics edges (`load -> temp`, `ambient -> temp`) and runs block-bootstrapped Tigramite `LPCMCI` + `CD-NOD` on physics residuals. Enforces Truth Rule 7 via Bayesian identifiability: unidentifiable latent defects (`moisture`, bad rewinding) return `CANNOT_TELL` and propose the cheapest separating field probe.
3. **Decision & Crew Allocator (`engine/decide`):** Evaluates a 7-action Tier 0/1/2 intervention ladder over `B=30` block-bootstrap x hypothesis-posterior draws, gates diagnostic probes by VOI vs lifecycle loss and hot-spot safety, and allocates fleet crew-hours greedily under `net_value_per_hour` (skipping negative net-value actions).
4. **Words-Only LLM Layer (`engine/llm`):** Translates validated recommendations into bilingual English/Hindi field work orders and 2-sentence explanations gated by a strict regex Number Guard that falls back deterministically on unmatched numbers.
5. **Contracts & API (`engine/api`):** FastAPI service validating all responses against frozen `/contracts/schemas/` (`v1.0.0`) with live & `DEMO_OFFLINE=1` parity.
