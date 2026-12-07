# HOTSPOT (`CausalTwin`) — Copy Registers & Brand Check

## 1. Eight-Word Layman Line
See inside transformers with meter data. Fix cheaply.

## 2. 30-Second Utility-Buyer Pitch
Indian DISCOMs already roll out smart meters on feeders and distribution transformers, yet crews still learn a transformer overheated only when it trips or burns. Hotspot uses existing 15-minute meter currents and public weather to run IEC 60076-7 thermal physics inside every transformer—no new oil sensors required. Instead of dumping 80%-load alarms on linemen, it ranks the cheapest reversible fix per crew-hour, such as shifting a few single-phase drops off an overloaded R-phase. And when meter data cannot see an internal fault like wet paper insulation, it says "cannot tell" and recommends a ₹2,500 oil test instead of guessing.

## 3. 3-Minute Judge Pitch & Live Demo Script
- **0:00–0:30 | The Problem (Landing Hero -> Tonight):**
  Show the Heat Vision hero, then enter Tonight. "Across Indian grids, rough back-of-the-envelope numbers put transformer burnouts on the order of one every 24 seconds (SCENARIO arithmetic). Utilities have smart meters, not oil sensors—so alerts fire on raw current thresholds or black-box ML."
- **0:30–1:15 | X-Ray & The SHAP Trap (Screen 2 -> Screen 3):**
  Click `DT-SCEN-SHAP`. Hold `Shift` for Heat Vision. "A TreeSHAP model blames 45 °C ambient heat—something no lineman can change. X-Ray shows why it actually cooks: Phase R carries 54% of the load. Dragging two discrete consumer drops off Phase R updates the hot-spot curve and risk UCB in under 16 ms from precomputed physics grids—turning a ₹4,500 transfer or ₹3.2 lakh swap into a ₹3,500 reversible rebalance."
- **1:15–1:55 | Knowing What You Don't Know (Screen 4 — Not Sure):**
  Open `DT-SCEN-MOISTURE`. "Meter data cannot see wet paper insulation, bad rewinding, or theft. Notice the overlapping hypothesis curves and `CANNOT_TELL` badge. Press the ₹2,500 oil BDV probe—the curves collapse, uncertainty shrinks, and only then does the ladder re-rank."
- **1:55–2:35 | The Duel & Honest Proof (Screen 5 -> Screen 6 -> Screen 7):**
  Run `The Duel` on `shap_trap`—6 seconds of 30-day hidden-world rollout comparing You vs SHAP-advice vs Hotspot. Jump to `Proof`: "On 30 paired simulator seeds at a fixed 24-crew-hour budget, Hotspot prevents **+97.8% more failures per ₹1 lakh** and **+16.9% more per 100 crew-hours** than LightGBM+TreeSHAP—cutting cost per prevented failure from ₹4.45 lakh to ₹2.26 lakh. Right underneath is our auto-generated **Where We Lose** table." Flash the mobile Hindi/English Lineman Work Order (Screen 7) gated by a strict regex Number Guard.
- **2:35–3:00 | Live Break-It Lab & Limits (Lab):**
  Dial +6 °C heatwave + phase skew in the Lab, show real refit latency, and state limits directly: "No utility field trial yet; single-transformer real sensor validation; hazard curves are simulator assumptions."

## 4. One-Page PDF-Ready Executive Summary
**HOTSPOT (`CausalTwin`) — Zero-Sensor Causal Digital Twin for Indian Distribution Transformers**
- **Mission:** Infer hidden winding hot-spot temperature from smart-meter currents and weather using IEC 60076-7 / IEEE C57.91 physics, recommend the cheapest reversible intervention with calibrated uncertainty, and abstain with a safe diagnostic test when meter data cannot separate competing causes.
- **Technical Architecture:** (1) Exact zero-order-hold (ZOH) thermal ODEs vectorised across 1,000 units in `7.58 ms` CPU (`engine/physics`); (2) time-blocked physics calibration + Ridge/LightGBM residuals + split/rolling conformal intervals (`engine/twin`); (3) non-circular residual causal discovery (`tigramite.LPCMCI` + `causal-learn` CD-NOD + Chow F-test, fixing known physics edges rather than rediscovering them) paired with a Bayesian hypothesis identifiability engine (`engine/causal`); (4) `B=30` bootstrap-ensemble risk UCB selector, VOI probe planner, and net-value-per-crew-hour fleet allocator (`engine/decide`); (5) words-only bilingual EN/HI work-order LLM layer with strict regex Number Guard (`engine/llm`).
- **Pre-Registered Benchmark Evidence (`MEASURED` on `SIMULATOR ASSUMPTION`, 30 seeds, 24 crew-h cap, `results/benchmark.json`, `git 200e64b`):**
  - **Failures prevented / ₹1 lakh:** `0.469` (Hotspot) vs `0.237` (LightGBM+TreeSHAP, **+97.8%**) vs `0.467` (80% threshold).
  - **Failures prevented / 100 crew-h:** `0.767` (Hotspot) vs `0.657` (LightGBM+TreeSHAP, **+16.9%**) vs `0.620` (80% threshold).
  - **Cost / failure prevented:** ₹2.26 lakh (Hotspot) vs ₹4.45 lakh (LightGBM+TreeSHAP, **−49.2%**).
  - **Honest losses disclosed:** Hotspot loses to `P1`/`P2` on raw failure count in `moisture_silent` (thermally invisible), `cooling_degraded`, and `5%` low-failure sensitivity, and lags `P4_no_ensemble` on raw efficiency because 90% UCB conservatism buys higher interval coverage (`83.9%` vs `78.5%`).
- **Scope & Limits:** No field deployment or utility pilot. Real-sensor validation covers a single transformer (`ETTm1.csv` fallback, which lacks ambient temperature and drops to `-4.2 °C`, causing physics-with-fixed-20 °C-ambient to lose to persistence—explicitly logged in `results/twin_validation.json`). Failure hazards and action costs are labelled `SIMULATOR ASSUMPTION` and `SCENARIO`.

## 5. Brand Name Check ("Hotspot")
- **Recommendation:** Keep **Hotspot** (stored exclusively in `web/src/brand.ts` for trivial rename). It names the exact physical quantity (IEC winding hot-spot temperature $\theta_h$) in two syllables.
- **Namespace / Trademark Flag (Basic Check Only — Not Legal Clearance):** "Hotspot" is heavily overloaded in consumer networking (Wi-Fi hotspots) and existing SaaS/developer brands (e.g., HubSpot phonetic proximity, Hotspot Shield VPN). If commercializing beyond a hackathon/prototype, consider qualifying the name (e.g., *Hotspot Grid* or *CausalTwin*) and running a formal Indian Class 9/42 IP India trademark search.