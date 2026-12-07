"""Value-of-Information (VOI) diagnostic probe planner with hot-spot safety gating."""

from __future__ import annotations

import dataclasses

from engine.causal import Hypothesis
from engine.decide.actions import DecideActionId, DecisionConfig, ProbeSpec
from engine.decide.selector import HYPOTHESIS_ORDER, ActionRecommendation
from engine.telemetry import traced

# Likelihood tables P(outcome | true_hypothesis) grounded in Phase 4 IDENTIFIABILITY_TABLE.md
PROBE_LIKELIHOODS: dict[str, dict[str, dict[Hypothesis, float]]] = {
    "probe_curtailment_step": {
        "ct_ratio_nominal": {
            Hypothesis.H_NONE: 0.94,
            Hypothesis.H_COOLING: 0.92,
            Hypothesis.H_CT: 0.08,
            Hypothesis.H_MOISTURE: 0.94,
        },
        "ct_ratio_miscalibrated": {
            Hypothesis.H_NONE: 0.06,
            Hypothesis.H_COOLING: 0.08,
            Hypothesis.H_CT: 0.92,
            Hypothesis.H_MOISTURE: 0.06,
        },
    },
    "probe_ir_scan": {
        "tank_temp_nominal": {
            Hypothesis.H_NONE: 0.92,
            Hypothesis.H_COOLING: 0.08,
            Hypothesis.H_CT: 0.45,  # Under-reporting CT looks hot; over-reporting looks cool
            Hypothesis.H_MOISTURE: 0.92,
        },
        "tank_temp_elevated": {
            Hypothesis.H_NONE: 0.08,
            Hypothesis.H_COOLING: 0.92,
            Hypothesis.H_CT: 0.55,
            Hypothesis.H_MOISTURE: 0.08,
        },
    },
    "probe_oil_bdv": {
        "oil_dry_normal": {
            Hypothesis.H_NONE: 0.95,
            Hypothesis.H_COOLING: 0.93,
            Hypothesis.H_CT: 0.95,
            Hypothesis.H_MOISTURE: 0.07,
        },
        "oil_wet_elevated": {
            Hypothesis.H_NONE: 0.05,
            Hypothesis.H_COOLING: 0.07,
            Hypothesis.H_CT: 0.05,
            Hypothesis.H_MOISTURE: 0.93,
        },
    },
}


@dataclasses.dataclass(frozen=True)
class ProbeOutcomeBranch:
    """Conditional policy change for one discrete probe outcome."""

    outcome: str
    outcome_probability: float
    posterior_after: dict[Hypothesis, float]
    recommended_action_after: DecideActionId
    expected_loss_after_inr: float


@dataclasses.dataclass(frozen=True)
class ProbeCandidateEvaluation:
    """Full VOI + safety audit for one candidate probe."""

    spec: ProbeSpec
    voi_inr: float
    net_voi_inr: float
    peak_hotspot_ucb_during_probe_c: float
    safety_passed: bool
    actions_differ_across_outcomes: bool
    eligible: bool
    rejection_reason: str | None
    branches: tuple[ProbeOutcomeBranch, ...]


@dataclasses.dataclass(frozen=True)
class ProbePlan:
    """Output of the probe planner: either a justified probe or explicit no-probe rationale."""

    dt_id: str
    propose_probe: bool
    selected_probe: ProbeCandidateEvaluation | None
    best_action_by_plausible_hypothesis: dict[Hypothesis, DecideActionId]
    plausible_actions_diverge: bool
    candidates: tuple[ProbeCandidateEvaluation, ...]
    summary_reason: str


def _best_action_for_weights(
    rec: ActionRecommendation,
    weights: dict[Hypothesis, float],
) -> tuple[DecideActionId, float]:
    """Return argmin_a sum_h w(h) * L(a, h) and its expected loss (tie-break by crew_hours)."""
    best_act = DecideActionId.NO_ACTION
    best_loss = float("inf")
    best_hrs = float("inf")
    for ev in rec.evaluations:
        exp_loss = sum(weights[h] * ev.expected_loss_by_hypothesis_inr[h] for h in HYPOTHESIS_ORDER)
        if (exp_loss < best_loss - 1e-6) or (
            abs(exp_loss - best_loss) <= 1e-6 and ev.spec.crew_hours < best_hrs
        ):
            best_loss = exp_loss
            best_act = ev.spec.action_id
            best_hrs = ev.spec.crew_hours
    return best_act, best_loss


@traced("probe")
def plan_diagnostic_probe(
    rec: ActionRecommendation,
    cfg: DecisionConfig | None = None,
) -> ProbePlan:
    """Compute VOI across discrete probes and propose one ONLY if all 3 gates pass.

    Gates:
        1. Best action DIFFERS across plausible hypotheses (P(h) >= plausible_hypothesis_min_prob).
        2. Expected regret reduction VOI > probe_cost_inr (positive net VOI).
        3. Predicted hot-spot 90% UCB during the probe <= max_probe_hotspot_ucb_c.
    """
    dcfg = cfg or DecisionConfig()
    prior = {h: float(rec.posterior.posterior.get(h, 0.0)) for h in HYPOTHESIS_ORDER}
    p_sum = sum(prior.values())
    prior = {h: v / max(p_sum, 1e-12) for h, v in prior.items()}

    # Gate 1: check best action per plausible hypothesis
    plausible_hyps = [h for h in HYPOTHESIS_ORDER if prior[h] >= dcfg.plausible_hypothesis_min_prob]
    best_by_h: dict[Hypothesis, DecideActionId] = {}
    for h in plausible_hyps:
        one_hot = {k: (1.0 if k is h else 0.0) for k in HYPOTHESIS_ORDER}
        act_h, _ = _best_action_for_weights(rec, one_hot)
        best_by_h[h] = act_h

    plausible_diverge = len(set(best_by_h.values())) >= 2

    # Prior expected minimum loss V_prior = min_a E_h[L(a, h)]
    _prior_act, v_prior = _best_action_for_weights(rec, prior)

    # Hot-spot 90% UCB during probe execution:
    # - curtailment step lowers load (~15 min), so hot-spot UCB <= partial_curtailment / no_action
    # - IR scan and oil BDV sample run under current operating trajectory (no_action hot-spot UCB)
    no_act_ev = next(e for e in rec.evaluations if e.spec.action_id is DecideActionId.NO_ACTION)
    curt_ev = next(
        (e for e in rec.evaluations if e.spec.action_id is DecideActionId.PARTIAL_CURTAILMENT),
        no_act_ev,
    )

    cand_evals: list[ProbeCandidateEvaluation] = []
    for probe in dcfg.probe_candidates():
        lik_table = PROBE_LIKELIHOODS[probe.probe_id]
        branches: list[ProbeOutcomeBranch] = []
        v_post = 0.0

        for outcome in probe.outcomes:
            p_o = sum(prior[h] * lik_table[outcome][h] for h in HYPOTHESIS_ORDER)
            if p_o <= 1e-12:
                continue
            post_o = {
                h: round((prior[h] * lik_table[outcome][h]) / p_o, 4) for h in HYPOTHESIS_ORDER
            }
            act_o, loss_o = _best_action_for_weights(rec, post_o)
            v_post += p_o * loss_o
            branches.append(
                ProbeOutcomeBranch(
                    outcome=outcome,
                    outcome_probability=round(p_o, 4),
                    posterior_after=post_o,
                    recommended_action_after=act_o,
                    expected_loss_after_inr=round(loss_o, 2),
                )
            )

        voi = max(0.0, v_prior - v_post)
        net_voi = voi - probe.cost_inr
        probe_ucb = (
            min(no_act_ev.peak_hotspot_ucb90_c, curt_ev.peak_hotspot_ucb90_c)
            if probe.probe_id == "probe_curtailment_step"
            else no_act_ev.peak_hotspot_ucb90_c
        )
        safety_ok = bool(probe_ucb <= dcfg.max_probe_hotspot_ucb_c)
        outcome_actions_differ = len({b.recommended_action_after for b in branches}) >= 2

        rejection: str | None = None
        if not plausible_diverge:
            rejection = (
                "Best action is identical across all plausible hypotheses; "
                "probe adds no decision value."
            )
        elif not safety_ok:
            rejection = (
                f"Unsafe during probe: predicted hot-spot 90% UCB ({probe_ucb:.1f} C) exceeds "
                f"safety limit ({dcfg.max_probe_hotspot_ucb_c:.1f} C); "
                "act immediately instead of testing."
            )
        elif not outcome_actions_differ:
            rejection = "Post-probe optimal action does not change across outcomes of this probe."
        elif net_voi <= 0.0:
            rejection = (
                f"VOI (Rs {voi:,.0f}) does not exceed SCENARIO probe cost "
                f"(Rs {probe.cost_inr:,.0f})."
            )

        cand_evals.append(
            ProbeCandidateEvaluation(
                spec=probe,
                voi_inr=round(voi, 2),
                net_voi_inr=round(net_voi, 2),
                peak_hotspot_ucb_during_probe_c=round(probe_ucb, 2),
                safety_passed=safety_ok,
                actions_differ_across_outcomes=outcome_actions_differ,
                eligible=(rejection is None),
                rejection_reason=rejection,
                branches=tuple(branches),
            )
        )

    eligible = [c for c in cand_evals if c.eligible]
    if eligible:
        eligible.sort(key=lambda c: (-c.net_voi_inr, c.spec.cost_inr))
        chosen = eligible[0]
        branch_summary = "; ".join(
            f"if {b.outcome} -> {b.recommended_action_after.value}" for b in chosen.branches
        )
        return ProbePlan(
            dt_id=rec.dt_id,
            propose_probe=True,
            selected_probe=chosen,
            best_action_by_plausible_hypothesis=best_by_h,
            plausible_actions_diverge=plausible_diverge,
            candidates=tuple(cand_evals),
            summary_reason=(
                f"Propose {chosen.spec.probe_id} (cost Rs {chosen.spec.cost_inr:,.0f}, "
                f"VOI Rs {chosen.voi_inr:,.0f}, net +Rs {chosen.net_voi_inr:,.0f}): "
                f"separates {list(chosen.spec.separates)}. Decision rule: {branch_summary}."
            ),
        )

    return ProbePlan(
        dt_id=rec.dt_id,
        propose_probe=False,
        selected_probe=None,
        best_action_by_plausible_hypothesis=best_by_h,
        plausible_actions_diverge=plausible_diverge,
        candidates=tuple(cand_evals),
        summary_reason=(
            "No probe proposed: either best action is invariant across plausible hypotheses, "
            "VOI <= probe cost, or hot-spot UCB exceeds probe safety ceiling."
        ),
    )
