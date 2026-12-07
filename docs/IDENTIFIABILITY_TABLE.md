# HOTSPOT (`CausalTwin`) — Hypothesis Identifiability Table

- **Provenance:** Analytical physics derivation + `MEASURED` simulation verification (`git=uncommitted`, `seed=42`)
- **Rule (Truth Rule 7):** Meter data cannot identify internal moisture, bad rewinding, or theft. Whenever two active hypotheses share identical likelihood on available channels, `engine/causal/hypotheses.py` returns `status = CANNOT_TELL` and proposes the cheapest separating field probe.

## 1. Analytical Separability Matrix

| Hypothesis Pair | Meter Only (V, I, I_n, Ambient) | With Oil Temp / Thermal Residual | Cheapest Separating Probe | Probe Cost (SCENARIO INR) | Physical Reason |
|---|---|---|---|---|---|
| `H_none` vs `H_moisture` | **NO** | **NO** | `probe_oil_moisture` | Rs 2,500 | Moisture does not alter electrical current, voltage sag, or steady-state oil temperature. Identical likelihood on all non-invasive channels; requires direct oil/paper moisture sampling. |
| `H_none` vs `H_cooling` | **NO** | **YES** | `probe_ir_thermography` | Rs 1,500 | Fouled radiator fins/low oil leave meter currents untouched (electrically silent) but raise top-oil temperature above the physics baseline proportional to K^2. |
| `H_none` vs `H_ct` | **PARTIAL_NOISY** | **YES** | `probe_ct_clamp` | Rs 1,200 | CT scaling c != 1 distorts the apparent feeder impedance slope dV/dI_obs by 1/c (noisy across unknown feeder lengths) and creates a signed thermal residual; a 1-hour clamp meter comparison measures c directly to +-0.02. |
| `H_cooling` vs `H_ct` | **PARTIAL_NOISY** | **PARTIAL_CONFOUNDED** | `probe_ct_clamp` | Rs 1,200 | Under-reporting CT error (c < 1) and cooling degradation BOTH produce a positive thermal residual (observed oil hotter than physics predicts from I_obs). Clamp probe (Rs 1,200) cleanly rules H_ct in or out before radiator service. |
| `H_cooling` vs `H_moisture` | **NO** | **YES** | `probe_ir_thermography` | Rs 1,500 | H_cooling produces a measurable top-oil elevation visible via IR thermography; H_moisture remains thermally silent (co-occurrence still requires oil test). |
| `H_ct` vs `H_moisture` | **PARTIAL_NOISY** | **YES** | `probe_ct_clamp` | Rs 1,200 | Clamp probe resolves CT scaling directly; if CT is verified accurate and oil temperature is normal on an aged unit, moisture needs an oil test. |

## 2. Simulation Verification on Phase 2 Canonical Scenarios

| Scenario | True Hypothesis | Meter-Only Status | Meter-Only P(True) | Proposed Probe | Probe Executed | Post-Probe P(True) | Post-Probe MAP |
|---|---|---|---|---|---|---|---|
| `moisture_silent` | `H_moisture` | `CANNOT_TELL` | 0.303 | `probe_oil_moisture` | `probe_oil_moisture` | 1.000 | `H_moisture` |
| `ct_error` | `H_ct` | `CANNOT_TELL` | 0.982 | `probe_ct_clamp` | `probe_ct_clamp` | 1.000 | `H_ct` |
| `cooling_degraded` | `H_cooling` | `CANNOT_TELL` | 0.214 | `probe_oil_moisture` | `probe_ir_thermography` | 0.977 | `H_cooling` |
| `benign_spike` | `H_none` | `IDENTIFIED` | 0.679 | `None` | - | - | - |
