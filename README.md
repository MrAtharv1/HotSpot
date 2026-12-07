# HOTSPOT (`CausalTwin`)

Physics-grounded causal digital twin for Indian distribution transformers: from 15-minute smart-meter currents and weather, infer internal winding hot-spot temperature with calibrated uncertainty, rank the cheapest reversible intervention per crew-hour, and propose a targeted physical probe instead of guessing when meter data cannot separate latent faults.

> **Disclosure:** Zero utility pilot or live deployment is claimed. All failure hazards, counterfactual outcomes, and action costs are labelled **SIMULATOR ASSUMPTION** or **SCENARIO** in code, JSON contracts, docs, and UI.

---

## Quick Start (3 Commands)

```bash
make setup    # Create Python 3.11 .venv via uv and install deps
make demo     # Launch FastAPI (port 8000) + built Web UI (port 5173); supports DEMO_OFFLINE=1 make demo
make verify   # Run ruff lint/format, full pytest suite, claim/number UI guard, 5-seed hash reproducibility check, and AI_TRACK_FORM
```

Docker single-port build (`API + static UI` on port `8000`):

```bash
docker build -t hotspot-causal .
docker run --rm -p 8000:8000 -e DEMO_OFFLINE=1 hotspot-causal
```

---

## Architecture

```
Smart Meter (I_R, I_Y, I_B, I_n) + Weather (T_amb)
        |
        v
[1] engine/physics   IEC 60076-7 / IEEE C57.91 ZOH ODEs (1,000 units in 7.58 ms CPU)
        |
        v
[2] engine/twin      Time-blocked calibration + Ridge/LGBM residuals + Conformal CI
        |
        v
[3] engine/causal    Fixed-physics graph + LPCMCI / CD-NOD on residuals + CANNOT_TELL engine
        |
        v
[4] engine/decide    B=30 risk UCB ladder + VOI probes + net-value-per-crew-hour allocator
        |
        +---> [5] engine/llm   EN/HI work orders gated by regex Number Guard (0 causal authority)
        +---> [6] engine/api   FastAPI v1.0.0 schema-validated REST + SSE/SPA endpoints
        +---> [7] web/         React 18 + Canvas/SVG interactive workspace & landing
```

---

## What Is Real vs Simulated vs Assumed

| Layer / Artifact | Provenance | Source & Measured Facts |
|---|---|---|
| Real Tier-A Thermal Validation | `MEASURED` (Real sensor CSV) | `data/kaggle_iot/` (`19,376` aligned steps, `15`-min): `3.30 °C` overall top-oil `OTI` RMSE (`93.0%` cov) vs `5.46 °C` `lightgbm_only`; `5.04–5.07 °C` on `ambient >= 35.0 °C` heatwaves vs `9.43 °C` `lightgbm_only` (`results/twin_validation.json`). |
| Real Household Load Shapes | `SOURCED` / `CEEW_REAL` | Mathura 3-min smart meters (`3,759,360` rows, `12/38` summer meters retained, `data/ceew_smart_meter/`). Fallback synthetic generator activates only if CSVs are absent. |
| National DT Failure Volume | `SOURCED` | ~1.3M failures/yr cited from Nov 2025 CEA Standardisation Cell coverage (`claims.yaml::scale_india_dt_failures_annual`). |
| National Cadence & Spend | `SCENARIO` | Derived arithmetic (`24 s`, `₹21,450 crore/yr`) and modelled intervention tariffs (`₹3,500` rebalance vs `₹2,500` BDV probe vs `₹3.20L` swap). |
| Thermal Hazard & Counterfactuals | `SIMULATOR ASSUMPTION` | `HiddenWorld` (`engine/world`) 30-seed benchmark (`P4`: `+94.5%` failures/₹1L & `+9.2%` failures/100 crew-h vs `P2`, `₹3.33L` vs `₹6.15L`/failure, `82.8%` twin coverage, `results/benchmark.json`). |
| Adjacent Machine Roadmap | `VISION` | Future roadmap beyond oil-immersed distribution transformers (`claims.yaml::vision_adjacent_assets`). |

---

## Explicit Limits

1. **No Field Trial:** No utility pilot, SCADA integration, or live field deployment exists.
2. **Single-Transformer Sensor Scope:** Real-sensor thermal validation covers one Indian Kaggle IoT unit (`WTI` column is a degenerate `0/1` flag, so hot-spot bounds propagate calibrated oil uncertainty + physics gradient). No fleet-wide real temperature generalisation is claimed.
3. **Unidentifiable Meter Faults (`Truth Rule 7`):** Meter data alone cannot separate wet paper insulation (`moisture`), poor prior rewinding, or theft. The engine explicitly outputs `cannot_tell` and proposes a probe (`₹2,500` oil moisture check, `₹800` curtailment-step / `₹1,200` CT clamp check, or IR thermography).
4. **Counterfactual & Structural Assumptions:** Intervention responses and hazard slopes are bounded by IEC 60076-7 thermal dynamics, conformal exchangeability approximations, and logged simulator assumptions in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).
5. **Known Losses:** Hotspot losses across scenarios and ablations are logged automatically in `results/benchmark.json["where_we_lose"]` and displayed in `/app/proof`.
