"""Fleet-wide crew-hour budget allocation (greedy value/crew-hour + brute-force verifier)."""

from __future__ import annotations

import dataclasses
import itertools
from typing import Literal

from engine.decide.actions import DecideActionId
from engine.decide.selector import ActionEvaluation, ActionRecommendation

AllocationObjective = Literal["failures_per_hour", "net_value_per_hour"]


@dataclasses.dataclass(frozen=True)
class AllocatedUnitAction:
    """Assigned action for one transformer under a crew-hour budget."""

    dt_id: str
    action_id: DecideActionId
    crew_hours: float
    cost_inr: float
    expected_failures_prevented: float
    value_per_crew_hour: float


@dataclasses.dataclass(frozen=True)
class FleetAllocationResult:
    """Fleet dispatch plan under a crew-hour cap."""

    method: str  # "greedy_value_per_crew_hour" | "brute_force_exact"
    crew_hour_budget: float
    crew_hours_used: float
    total_cost_inr: float
    expected_failures_prevented: float
    assignments: tuple[AllocatedUnitAction, ...]


def _objective_value(
    ev: ActionEvaluation,
    objective: AllocationObjective,
    failure_cost_inr: float,
) -> float:
    """Return objective value of an ActionEvaluation relative to NO_ACTION."""
    if objective == "failures_per_hour":
        return ev.risk_reduction_mean
    if objective == "net_value_per_hour":
        return failure_cost_inr * ev.risk_reduction_mean - ev.spec.cost_inr
    raise ValueError(f"Unsupported allocation objective: {objective!r}")


def _unit_candidate_frontier(
    rec: ActionRecommendation,
    objective: AllocationObjective = "net_value_per_hour",
    failure_cost_inr: float = 450_000.0,
) -> list[ActionEvaluation]:
    """Build upper Pareto-efficient frontier of (crew_hours, objective_value) per unit."""
    no_act = next(e for e in rec.evaluations if e.spec.action_id is DecideActionId.NO_ACTION)
    positive = [
        e
        for e in rec.evaluations
        if e.risk_reduction_mean > 1e-6 and _objective_value(e, objective, failure_cost_inr) > 0.0
    ]
    positive.sort(
        key=lambda e: (
            e.spec.crew_hours,
            -_objective_value(e, objective, failure_cost_inr),
            -e.risk_reduction_mean,
            e.spec.cost_inr,
        )
    )

    frontier: list[ActionEvaluation] = [no_act]
    best_obj = 0.0
    for cand in positive:
        obj_v = _objective_value(cand, objective, failure_cost_inr)
        if obj_v > best_obj + 1e-9:
            frontier.append(cand)
            best_obj = obj_v
    return frontier


def allocate_fleet_greedy(
    recommendations: list[ActionRecommendation],
    crew_hour_budget: float,
    objective: AllocationObjective = "net_value_per_hour",
    failure_cost_inr: float = 450_000.0,
) -> FleetAllocationResult:
    """Maximize fleet objective under crew_hour_budget via greedy marginal value/crew-hour.

    Under `objective="net_value_per_hour"`, actions with non-positive expected net value
    (`failure_cost_inr * delta_risk - cost_inr <= 0`) are skipped instead of spending
    crew-hours or rupees on unremunerative units.
    """
    if crew_hour_budget < 0.0:
        raise ValueError("crew_hour_budget must be non-negative")
    if objective not in ("failures_per_hour", "net_value_per_hour"):
        raise ValueError(f"Unsupported allocation objective: {objective!r}")

    frontiers = {
        rec.dt_id: _unit_candidate_frontier(
            rec, objective=objective, failure_cost_inr=failure_cost_inr
        )
        for rec in recommendations
    }
    current_idx = {rec.dt_id: 0 for rec in recommendations}
    used_hours = 0.0

    while True:
        best_choice: tuple[float, float, str, int] | None = None
        for dt_id, front in frontiers.items():
            cur = front[current_idx[dt_id]]
            cur_obj = _objective_value(cur, objective, failure_cost_inr)
            for next_i in range(current_idx[dt_id] + 1, len(front)):
                nxt = front[next_i]
                delta_h = nxt.spec.crew_hours - cur.spec.crew_hours
                delta_obj = _objective_value(nxt, objective, failure_cost_inr) - cur_obj
                if delta_obj <= 1e-9:
                    continue
                if used_hours + delta_h > crew_hour_budget + 1e-9:
                    continue
                ratio = float("inf") if delta_h <= 1e-9 else delta_obj / delta_h
                cand_key = (ratio, delta_obj, dt_id, next_i)
                if best_choice is None or (cand_key[0], cand_key[1]) > (
                    best_choice[0],
                    best_choice[1],
                ):
                    best_choice = cand_key

        if best_choice is None:
            break
        _ratio, _dobj, chosen_dt, chosen_idx = best_choice
        old_h = frontiers[chosen_dt][current_idx[chosen_dt]].spec.crew_hours
        new_h = frontiers[chosen_dt][chosen_idx].spec.crew_hours
        used_hours += new_h - old_h
        current_idx[chosen_dt] = chosen_idx

    assignments: list[AllocatedUnitAction] = []
    tot_cost = 0.0
    tot_prev = 0.0
    for rec in recommendations:
        ev = frontiers[rec.dt_id][current_idx[rec.dt_id]]
        if ev.spec.action_id is DecideActionId.NO_ACTION:
            continue
        hrs = ev.spec.crew_hours
        val = ev.risk_reduction_mean
        obj_v = _objective_value(ev, objective, failure_cost_inr)
        tot_cost += ev.spec.cost_inr
        tot_prev += val
        assignments.append(
            AllocatedUnitAction(
                dt_id=rec.dt_id,
                action_id=ev.spec.action_id,
                crew_hours=hrs,
                cost_inr=ev.spec.cost_inr,
                expected_failures_prevented=round(val, 6),
                value_per_crew_hour=round(obj_v / max(hrs, 1e-6), 6),
            )
        )

    assignments.sort(key=lambda a: -a.value_per_crew_hour)
    method_name = (
        "greedy_net_value_per_hour"
        if objective == "net_value_per_hour"
        else "greedy_value_per_crew_hour"
    )
    return FleetAllocationResult(
        method=method_name,
        crew_hour_budget=round(crew_hour_budget, 2),
        crew_hours_used=round(used_hours, 2),
        total_cost_inr=round(tot_cost, 2),
        expected_failures_prevented=round(tot_prev, 6),
        assignments=tuple(assignments),
    )


def allocate_fleet_brute_force(
    recommendations: list[ActionRecommendation],
    crew_hour_budget: float,
    max_units: int = 8,
    objective: AllocationObjective = "net_value_per_hour",
    failure_cost_inr: float = 450_000.0,
) -> FleetAllocationResult:
    """Exact brute-force solver for small instances (N <= max_units) to verify greedy optimality."""
    if len(recommendations) > max_units:
        raise ValueError(
            f"Brute-force allocator capped at {max_units} units; got {len(recommendations)}"
        )
    if objective not in ("failures_per_hour", "net_value_per_hour"):
        raise ValueError(f"Unsupported allocation objective: {objective!r}")

    frontiers = [
        _unit_candidate_frontier(rec, objective=objective, failure_cost_inr=failure_cost_inr)
        for rec in recommendations
    ]
    best_gain = -1.0
    best_cost = float("inf")
    best_combo: tuple[ActionEvaluation, ...] = tuple(f[0] for f in frontiers)

    for combo in itertools.product(*frontiers):
        hrs = sum(ev.spec.crew_hours for ev in combo)
        if hrs > crew_hour_budget + 1e-9:
            continue
        gain = sum(_objective_value(ev, objective, failure_cost_inr) for ev in combo)
        cost = sum(ev.spec.cost_inr for ev in combo)
        if (gain > best_gain + 1e-12) or (abs(gain - best_gain) <= 1e-12 and cost < best_cost):
            best_gain = gain
            best_cost = cost
            best_combo = combo

    assignments: list[AllocatedUnitAction] = []
    used_hrs = 0.0
    tot_cost = 0.0
    tot_prev = 0.0
    for rec, ev in zip(recommendations, best_combo, strict=True):
        if ev.spec.action_id is DecideActionId.NO_ACTION:
            continue
        obj_v = _objective_value(ev, objective, failure_cost_inr)
        used_hrs += ev.spec.crew_hours
        tot_cost += ev.spec.cost_inr
        tot_prev += ev.risk_reduction_mean
        assignments.append(
            AllocatedUnitAction(
                dt_id=rec.dt_id,
                action_id=ev.spec.action_id,
                crew_hours=ev.spec.crew_hours,
                cost_inr=ev.spec.cost_inr,
                expected_failures_prevented=round(ev.risk_reduction_mean, 6),
                value_per_crew_hour=round(obj_v / max(ev.spec.crew_hours, 1e-6), 6),
            )
        )

    return FleetAllocationResult(
        method="brute_force_exact",
        crew_hour_budget=round(crew_hour_budget, 2),
        crew_hours_used=round(used_hrs, 2),
        total_cost_inr=round(tot_cost, 2),
        expected_failures_prevented=round(tot_prev, 6),
        assignments=tuple(assignments),
    )
