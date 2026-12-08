# HOTSPOT (`CausalTwin`) — AI Track Technical Disclosure Form

- **Generated UTC:** `2026-12-08T07:12:39.998256+00:00`
- **Platform:** `Windows-10-10.0.26300-SP0` (`Python 3.11.7`)
- **Telemetry Source:** `results\telemetry.jsonl` (`10946` recorded span(s))

## 1. Models & Provider

- **LLM (Text-Only Word Layer):** `offline-template-v1, qwen/qwen3.8-27b` (configured `LLM_PROVIDER=none`; zero causal authority, strictly gated by `engine/llm/guard.py` Number Guard)
- **Causal Discovery:** `tigramite.LPCMCI` (`tigramite==5.2.10.1`) + CD-NOD (`causal-learn==0.1.4.8`) + Chow structural-break F-test
- **Physics Twin & ML Baselines:** IEC 60076-7 / IEEE C57.91 ZOH physics core + `scikit-learn==1.9.1` + `lightgbm==4.7.0`

## 2. Datasets

- **Data Report:** Present ([DATA_REPORT.md](docs/DATA_REPORT.md))
- **Profiled CSVs (`results/preflight_report.json`):**
  - `data\ceew_mathura_SYNTHETIC.csv` [SYNTHETIC_STANDIN]: 960 rows x 6 cols, mode sampling interval `180.0 s`
  - `data\ceew_smart_meter\CEEW - Smart meter data Mathura 2020.csv` [REAL_CSV]: 3759360 rows x 6 cols, mode sampling interval `180.0 s`
  - `data\ETTm1.csv` [REAL_CSV]: 69680 rows x 8 cols, mode sampling interval `900.0 s`
  - `data\kaggle_iot\CurrentVoltage.csv` [REAL_CSV]: 19352 rows x 11 cols, mode sampling interval `900.0 s`
  - `data\kaggle_iot\Overview.csv` [REAL_CSV]: 20316 rows x 8 cols, mode sampling interval `900.0 s`
  - `data\kaggle_iot\Power.csv` [REAL_CSV]: 19309 rows x 10 cols, mode sampling interval `900.0 s`
  - `data\kaggle_iot\PowerFactor.csv` [REAL_CSV]: 19308 rows x 16 cols, mode sampling interval `900.0 s`
  - `data\kaggle_iot\TotalPower.csv` [REAL_CSV]: 19248 rows x 9 cols, mode sampling interval `900.0 s`
  - `data\kaggle_iot_SYNTHETIC.csv` [SYNTHETIC_STANDIN]: 672 rows x 15 cols, mode sampling interval `900.0 s`

## 3. Fine-Tuning

- none

## 4. Training & Calibration Times

- **Calibrated Physics Summary (`twin_validation.json`):** `tau_o=30.0 min, delta_theta_or=20.0 K, train_oil_rmse=14.6972 C`
  - `engine.twin.model.LightGBMOnlyThermalModel.fit` (2 run(s)): mean `209.970 ms`, max `214.729 ms`
  - `engine.twin.model.ZeroSensorPersistenceModel.fit` (2 run(s)): mean `0.998 ms`, max `1.830 ms`
  - `engine.twin.model.ZeroSensorThermalTwin.fit` (5 run(s)): mean `107.601 ms`, max `113.184 ms`
  - Causal discovery (`discovery` stage, 8 run(s)): mean `4459.796 ms`, max `7979.350 ms`

## 5. Token Usage (3 Representative Scenarios)

| Scenario | Function | Samples | Mean Tokens In | Mean Tokens Out | Model ID | p50 Latency (ms) |
|---|---|---:|---:|---:|---|---:|
| Explain an alert | `explain_recommendation` | 1 | 800.0 | 55.0 | `qwen/qwen3.8-27b` | 549.230 |
| English work order | `generate_work_order_en` | 1 | 824.0 | 112.0 | `qwen/qwen3.8-27b` | 634.666 |
| Hindi work order | `generate_work_order_hi` | 1 | 822.0 | 174.0 | `qwen/qwen3.8-27b` | 747.238 |

- **Offline Fallback Baseline:** `offline-template-v1` recorded `0` tokens across 6 run(s) (`p50 = 0.333 ms`), kept separate from live provider token averages above.

## 6. End-to-End Latency Split by Stage

| Stage | Samples | p50 Latency (ms) | p95 Latency (ms) | Max Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| `load` | 3 | 53.719 | 64.135 | 259.32 |
| `twin` | 24 | 17.134 | 191.406 | 259.32 |
| `discovery` | 8 | 4221.694 | 7113.496 | 356.84 |
| `ladder` | 6224 | 60.438 | 114.552 | 356.84 |
| `probe` | 4666 | 0.128 | 0.234 | 356.84 |
| `llm` | 9 | 0.495 | 702.209 | 275.93 |
| `agent` | 1 | 1753.763 | 1753.763 | 194.23 |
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
5. **Bounded Dispatch Agent (`engine/agent`):** Dispatcher (`max_steps=5`, `15.0s` timeout) using 9 schema-validated tools with HITL work-order approval, untrusted note delimiters, retry-once Number Guard, and offline fallback.
6. **Contracts & API (`engine/api`):** FastAPI service validating responses against `/contracts/schemas/` (`v1.0.0` frozen + `AgentTurn v1.1.0`), with live and `DEMO_OFFLINE=1` parity.
