# HOTSPOT (`CausalTwin`)

**See inside distribution transformers using smart-meter data alone. Pick the cheapest fix, and admit when you're blind.**

> Built for **SNH-AI-01** (*CausalTwin: AI That Discovers Why a System Is Failing*).  
> **Honesty up front:** No live utility pilot is claimed. Real-sensor validation covers one Indian transformer (`data/kaggle_iot`); fleet failure hazards, counterfactual rollouts, and rupee tariffs are explicitly tagged **`SIMULATOR ASSUMPTION`** or **`SCENARIO`** across code, JSON contracts, and UI.

![HOTSPOT walkthrough: Tonight Heat Vision, Thermal X-Ray Phase R rebalancing, CANNOT_TELL oil probe, Cmd+K dispatch agent, and Proof](docs/assets/hotspot-demo.gif)

---

## Why This Exists

Across India, roughly **1.3 million distribution transformers fail every year**—about **10%** of the fleet (Nov 2025 CEA Standardisation Cell reports). In plain numbers, that is roughly **one failure every 24 seconds** and on the order of **₹21,450 crore/year** in direct replacement spend at an assumed ₹1.65 lakh/unit (`SCENARIO`).

Indian utilities already collect 15-minute smart-meter currents and voltages under RDSS, and public weather is free. What they **do not** have on millions of street transformers is an internal oil or winding thermometer.

So today, grid teams get stuck between two bad tools:
1. **Static thresholds (`load > 80%`)** that roll trucks on harmless evening spikes while missing units quietly baking through a heatwave.
2. **Black-box ML (`LightGBM + TreeSHAP`)**, which falls straight into the **SHAP Trap**: during a 45 °C May afternoon, the model blames ambient heat. That correlation is true—and completely useless, because no lineman can turn down the sun.

**Hotspot does something simpler and harder:** it runs real IEC 60076-7 thermal physics on existing 3-phase meter currents, separates what *explains* heat from what a crew can *change*, ranks the cheapest reversible fix per crew-hour, and outputs **`Not sure yet` (`CANNOT_TELL`)** whenever meter data physically cannot see an internal fault like wet paper insulation.

| What a normal model says | What Hotspot outputs |
|---|---|
| *"Ambient 45 °C and peak load indicate high failure risk."* | *"Phase R is carrying the overload. Shift **20 A** off Phase R before the 13:00 peak (**₹3,500**, 3 crew-h) instead of swapping the unit (**₹3.20 lakh**, 24 crew-h)."* |
| *"Predicted fault: insulation failure (78% confidence)."* | *"**Cannot tell** from meter data alone—wet paper leaves no steady electrical signature. Run a **₹2,500** oil moisture test before sending a repair crew."* |

---

## Quick Start (3 Commands)

Requires **Python 3.11+**, **Node 20+**, and **[uv](https://docs.astral.sh/uv/)**. Runs entirely on CPU—no GPU or API key required.

```bash
make setup    # Create .venv via uv and install engine + dev dependencies
make demo     # Start FastAPI (:8000) + React UI (:5173); works offline via DEMO_OFFLINE=1 make demo
make verify   # Run ruff, 124 pytest checks (incl. truth-leak AST ban), UI claim guard, and 5-seed hash check
```

**Single-container Docker run (API + built UI on port `8000`):**

```bash
docker build -t hotspot-causal .
docker run --rm -p 8000:8000 -e DEMO_OFFLINE=1 hotspot-causal
```

---

## What the Numbers Actually Show

Every figure below is bound directly to a committed JSON artifact in `/results/` and checked at build time by `web/scripts/check-claims.mjs`. Nothing in the UI is hardcoded.

### 1. Real Indian Transformer — Zero-Sensor Thermal Validation (`MEASURED`)

Tested on **19,376 aligned 15-minute steps** (`11,626` train / `3,875` cal / `3,875` test) from a real Indian IoT transformer (`data/kaggle_iot`, contiguous 60/20/20 time-blocked split). Oil temperature (`OTI`) is masked at test time; only currents, voltages, and ambient temperature go in. *(Single unit only; `WTI` in the CSV is a binary `0/1` flag, so hot-spot bounds propagate calibrated oil error plus IEC gradient.)*

| Model | Overall Oil RMSE | Overall 90% Cov | Hot-Afternoon Shift (`≥ 35 °C`, `n=534`) | Shift 90% Cov |
| --- | --- | --- | --- | --- |
| Persistence baseline | `7.08 °C` | `81.2%` | `10.70 °C` | `49.6%` |
| `LightGBM`-only | `5.46 °C` | `86.7%` | `9.43 °C` | `58.6%` |
| IEC Physics-only | `5.50 °C` | `92.7%` | **`5.04 °C`** | **`93.1%`** |
| **Physics + Ridge Residual** | **`3.30 °C`** | **`93.0%`** | **`5.07 °C`** | `75.1%` |

Notice the honest tradeoff: on `≥ 35 °C` afternoon shifts, physics cuts error nearly in half compared to `LightGBM`, while the tighter hybrid conformal band drops from `93.0%` to `75.1%` coverage under drift—a real reminder that time-series exchangeability is approximate.

### 2. Pre-Registered 30-Seed Fleet Benchmark (`SIMULATOR ASSUMPTION`)

40 transformers × 30 summer days driven by real **CEEW Mathura 2020** 3-minute household smart meters (`3,759,360` rows, `CEEW_REAL`), 24 crew-hour cap, 10%/yr baseline failure rate (`results/benchmark.json`, `git 029d8f0`):

| Policy | Failures / ₹1 Lakh | Failures / 100 Crew-h | Cost / Failure Prevented | Total Spend (30d) | Crew-h Used |
| --- | --- | --- | --- | --- | --- |
| `P0` Do nothing | `0.000` | `0.000` | — | `₹0` | `0.0 h` |
| `P1` 80% load threshold | `0.406` | `0.497` | `₹3.08L` | `₹29.4k` | `23.9 h` |
| `P2` `LightGBM + TreeSHAP` | `0.198` | `0.564` | `₹6.15L` | `₹67.8k` | `23.3 h` |
| `P3` Unconstrained L1 What-If | `0.200` | `0.557` | `₹15.02L` | `₹67.1k` | `23.7 h` |
| **`P4` Hotspot (full)** | **`0.385`** *(+94.5% vs P2)* | **`0.616`** *(+9.2% vs P2)* | **`₹3.33L`** *(−45.9% vs P2)* | **`₹34.7k`** | **`21.3 h`** |
| `P4` *(no probes — pre-registered ablation)* | `0.436` | `0.664` | `₹2.93L` | `₹31.3k` | `20.3 h` |

### 3. Where We Lose (Disclosed Openly)

We auto-generate `where_we_lose` in `results/benchmark.json` and render it directly on `/app/proof`:

* **Raw 30-day failure count vs `P2`:** `0.1300` vs `0.1310` (paired delta `-0.0010`, 95% CI `[-0.0203, +0.0186]`). Hotspot stops dispatching at `21.3` crew-hours once marginal ROI turns negative—cutting rupee spend by `48.8%` rather than burning the full budget on low-yield jobs.
* **Paid probes vs `P1` threshold on raw ₹/failure:** Charging `₹2,500` diagnostic probes to `P4`'s budget lets `P1` edge out full `P4` slightly (`0.406` vs `0.385` failures/₹1L) and raises `P4` false-alarm truck rolls to `3.17` (vs `1.57` without probes). We keep probes on because on thermally silent moisture (`3.8%`), meter data alone is blind—and a single oil probe lifts `H_moisture` identification from `CANNOT_TELL` to `p = 1.00`.

---

## How It Works

```text
Smart Meter (I_R, I_Y, I_B, I_n, V) + Ambient Weather + Comms/Event Logs
                                  │
      ┌───────────────────────────┴───────────────────────────┐
      ▼                                                       ▼
[1] Zero-Sensor Physics Twin                      [2] Non-Circular Causal Layer
IEC 60076-7 / IEEE C57.91 ZOH ODE                 Fixed physics edges + LPCMCI / CD-NOD
(1,000 units in 7.58 ms CPU)                      strictly on unexplained residuals
+ Ridge residual + Split/Rolling CI               + Bayesian CANNOT_TELL engine
      │                                                       │
      └───────────────────────────┬───────────────────────────┘
                                  ▼
                [3] Uncertainty-Aware Decision Engine
           B=30 Risk-UCB 7-Action Ladder (discrete 10 A drops)
           + VOI-Gated Field Probes + Net-Value Crew Allocator
                                  │
      ┌───────────────────────────┴───────────────────────────┐
      ▼                                                       ▼
[4] Words LLM & Bounded Cmd+K Agent               [5] FastAPI + 7-Screen Workspace
EN / HI work orders + 9-tool copilot              Tonight Canvas │ X-Ray (<16 ms)
(Regex Number Guard, HITL approval,               Ladder │ Not Sure │ Duel │ Proof │ Lab
 untrusted-note fencing, 0 truth access)          Live + DEMO_OFFLINE=1 contract parity
```

### Engineering Choices That Matter

1. **Non-circular causality:** Known physics (`current + ambient → heat`) is locked as `PHYSICS_FIXED` instead of being "rediscovered" from synthetic data. `tigramite.LPCMCI` (`5.2.10.1`) and `causal-learn` `CD-NOD` (`0.1.4.8`) run on the **unexplained thermal residual** with arrows into weather forbidden.
2. **Hard AST truth isolation:** `engine/tests/test_truth_isolation.py` parses the AST of every learner, decision, LLM, agent, and API module and fails CI if anything imports `engine.world.truth`.
3. **LLM restricted strictly to prose & Number Guarded:** The LLM never sets temperatures, risks, or rankings. A regex **Number Guard** (`engine/llm/guard.py`) parses Western numbers, Indian commas (`1,65,000`), percentages, shorthand (`3.5k`, `lakh`), time windows, and Devanagari numerals—rejecting any draft with unmatched digits and falling back to a verified template.
4. **Bounded `Cmd+K` dispatch agent (`engine/agent`):** A tool-calling operational copilot (`max_steps=5`, `15.0s` timeout) wired to `9` strict Pydantic-validated tools (`extra="forbid"`), `<<<UNTRUSTED_FIELD_NOTE>>>` isolation for lineman notes, retry-once Number Guard, mandatory `PENDING_APPROVAL` human confirmation (`POST /agent/approve`) before work-order dispatch, and deterministic offline routing (`100.0%` pass rate across `43` pre-registered scripted eval/injection/refusal cases in `results/agent_eval.json` — *small scripted eval, not a production benchmark*).
5. **Sub-16 ms interactive what-ifs:** Dragging consumer drops off an overloaded phase in **X-Ray** interpolates precomputed IEC physics grids client-side with zero network round-trips; live full-model refits in **Lab** (`POST /perturb`) run in `~111 ms` on CPU with automatic timeout fallback.
6. **CPU-only footprint:** Runs on a standard `Intel Core i5-12400F` (`356.8 MiB` peak RSS, `0` GPU, `7.58 ms` for 1,000 units over 24 hours).

---

## Product Tour (7 Screens + Lab)

| Route | Screen | What You Do Here |
| --- | --- | --- |
| `/` | **Landing** | Live miniature Heat Vision hero + 5 provenance-tagged scroll beats. |
| `/app` | **Tonight** | 200-transformer feeder canvas (color = hot-spot, ring thickness = uncertainty). Hold **`Shift`** for Heat Vision; click **Fix tonight** for the ranked crew queue, or press **`Cmd/Ctrl+K`** to filter units, constrain crew plans, and review agent-drafted work orders. |
| `/app/transformer/:id` | **X-Ray & Ladder** | Drag discrete consumer drops off an overloaded phase (`< 16 ms` live update), dial safety threshold `τ`, inspect the causal drawer, or press **`Space`** on `DT-SCEN-MOISTURE` to collapse `CANNOT_TELL` with an oil probe. |
| `/app/duel` | **The Duel** | Pick your own fix on `SHAP Trap`, `Benign Spike`, or `Cooling Degraded`, then press **`R`** for a 6-second 30-day replay comparing **You vs SHAP vs Hotspot**. |
| `/app/proof` | **Proof** | 30-seed confidence-whisker benchmark across `P0–P5` sitting directly above the live **Where We Lose** table. |
| `/workorder/:id` | **Lineman Order** | Mobile-first `390 px` pole card with phase targets, EN/Hindi toggle, and Number-Guarded 3-line instructions. |
| `/app/lab` | **Break-It Lab** | Crank `+0..+10 °C` heatwaves, phase skew, and cooling fouling live (`POST /perturb`), or verify real refit latency and timeout fallback. |

*Keyboard shortcuts everywhere: `Cmd/Ctrl+K` palette & dispatch agent · `Shift` (hold) Heat Vision · `J/K` navigate queue · `1–4` ladder rungs · `Space` run probe · `R` reveal · `?` shortcuts.*

---

## Real vs. Simulated vs. Assumed

| Layer | Provenance | Source |
| --- | --- | --- |
| Single-transformer thermal accuracy (`3.30 °C` overall / `5.04–5.07 °C` heatwave) | `MEASURED` | Real Indian IoT CSVs (`data/kaggle_iot/`, `19,376` steps) → `results/twin_validation.json` |
| Summer household load shapes (`CEEW_REAL`) | `SOURCED` | CEEW Mathura 2020 smart meters (`3.76M` rows, CC0) → `data/ceew_smart_meter/` |
| National DTR failure volume (~`1.3M`/yr, ~`10%`) | `SOURCED` | Nov 2025 CEA Standardisation Cell coverage → `claims.yaml` |
| National cadence (`24 s`), annual spend, & DISCOM tariffs | `SCENARIO` | Derived arithmetic + modelled `DecisionConfig` costs (`engine/decide/actions.py`) |
| Failure hazards, counterfactual rollouts & 30-seed fleet benchmark | `SIMULATOR ASSUMPTION` | `HiddenWorld` (`engine/world/`) → `results/benchmark.json` |
| Solar inverters, EV hubs, telecom rectifiers, cold chains | `VISION` | Roadmap only; only oil-immersed DTRs are modelled here |

---

## Repo Layout & Verification Artifacts

```text
engine/
  physics/      # Exact ZOH IEC 60076-7 & IEEE C57.91 thermal ODEs
  world/        # HiddenWorld simulator + 6 stress scenarios (truth isolated by AST test)
  twin/         # Time-blocked physics calibration, Ridge/LGBM residuals, split/rolling conformal CI
  causal/       # Residual LPCMCI + CD-NOD + Chow F-test + Bayesian CANNOT_TELL engine
  decide/       # B=30 risk-UCB 7-action ladder, VOI probe planner, net-value fleet allocator
  llm/          # Provider-agnostic EN/HI formatter + strict Regex Number Guard
  agent/        # Bounded Cmd+K tool-calling dispatcher (9 validated tools, HITL, Number Guard)
  api/          # FastAPI server enforcing v1.0.0 frozen + AgentTurn v1.1.0 contracts (live + DEMO_OFFLINE=1)
  bench/        # Pre-registered 30-seed benchmark runner & SVG plotters
web/            # React 18 + TypeScript + Canvas/D3 UI + build-time check-claims.mjs guard
contracts/      # Frozen v1.0.0 Draft 2020-12 schemas, AgentTurn v1.1.0 schema, offline fixtures
results/        # Committed MEASURED JSON/SVG artifacts, agent_eval.json, telemetry.jsonl, ui_audit.json
docs/
  AUDIT.md               # Adversarial verifier audit (every weak spot & findings A1–A5 + Phase 13)
  AI_TRACK_FORM.md       # Auto-generated latency, hardware, dataset & token disclosure
  AGENT_EVAL_PROTOCOL.md # Pre-registered 43-case dispatch agent eval & safety specification
  BENCH_PROTOCOL.md      # Pre-registered 30-seed benchmark specification
  DEVIATIONS.md          # Logged protocol refinements & dataset fallbacks
```

**Verification snapshot:** `124/124` pytest passing · `76/76` Python files `ruff`-clean · `29` UI files & `19` claims verified by `check-claims.mjs` · dual 5-seed runs SHA-256 identical · Lighthouse `100` Accessibility / `100` Best Practices on `/` and `/app` (`100` / `88` Performance) · zero raw datasets tracked in git (`data/*` ignored).

---

## Explicit Limits

1. **No utility field pilot:** This is a verified research/engineering prototype, not a deployed SCADA integration.
2. **Single-transformer real sensor scope:** Real temperature validation covers one instrumented Indian unit (`WTI` degenerate); no fleet-wide real sensor generalisation is claimed.
3. **What meter data cannot see:** Smart-meter currents and weather cannot identify internal oil/paper moisture, bad local rewinding, or non-technical theft. Hotspot surfaces `CANNOT_TELL` and recommends a physical check (`₹2,500` oil moisture test, `₹1,200` CT clamp check, `₹800` curtailment step, or `₹1,500` IR scan).
4. **Modelled survival & cost assumptions:** Failure hazard slopes and counterfactual outcomes are bounded by IEC 60076-7 thermal dynamics, approximate conformal exchangeability, and logged simulator assumptions (`docs/DEVIATIONS.md`, `docs/AUDIT.md`).
