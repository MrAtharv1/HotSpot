# HOTSPOT (`CausalTwin`) Data Contracts — Version 1.0.0 (FROZEN)

All schemas in `/contracts/schemas/` are frozen at `1.0.0` at the end of Phase 2.
Any breaking change requires a semantic version bump in `contracts/VERSION`, updating
`contract_version` across all schemas, regenerating `/contracts/fixtures/`, and Verifier sign-off.

- UI and Marketing agents MUST consume only `/results/*.json` and `/contracts/fixtures/*.json`.
- Every numeric claim must carry a Truth Rule 1 provenance class (`MEASURED`, `SOURCED`, `SCENARIO`, `VISION`).
- All hazard probabilities and counterfactual outcomes carry `simulator_assumption: true`.