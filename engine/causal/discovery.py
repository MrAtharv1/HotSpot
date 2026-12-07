"""Residual causal discovery: LPCMCI (with PCMCI+ fallback), CD-NOD, Chow F-test, block bootstrap.

DESIGN RULE (non-circularity):
    current -> heat and ambient -> heat are KNOWN PHYSICS (PHYSICS_FIXED).
    Discovery runs ONLY on physics residuals + unmodelled candidate drivers.
    Incoming arrows into ambient_c, hour_of_day, and regime_index are FORBIDDEN.
"""

from __future__ import annotations

import dataclasses
import inspect
import subprocess
from collections import defaultdict
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from engine.causal.schema import (
    CAUSAL_GRAPH_SCHEMA_VERSION,
    CausalEdge,
    CausalGraph,
    CausalNode,
    EdgeStatus,
    RegimeInvarianceResult,
)
from engine.causal.variables import EXOGENOUS_VARS, CausalDataset
from engine.telemetry import traced


def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
            or "uncommitted"
        )
    except Exception:
        return "uncommitted"


@dataclasses.dataclass(frozen=True)
class DiscoveryConfig:
    """Configuration for block-bootstrapped residual causal discovery."""

    tau_max: int = 2
    pc_alpha: float = 0.05
    n_bootstrap: int = 20
    block_hours: float = 5.0  # 4-6 hour contiguous blocks (20 steps at 15 min)
    retention_threshold: float = 0.70  # Keep edge only if present in >= 70% of resamples
    prefer_lpcmci: bool = True
    seed: int = 42


def build_link_assumptions(
    var_names: tuple[str, ...],
    tau_max: int,
    allow_contemporaneous: bool = True,
) -> dict[int, dict[tuple[int, int], str]]:
    """Build Tigramite link_assumptions dict forbidding arrows INTO exogenous weather/time nodes.

    Follows Tigramite convention:
        link_assumptions[target_j][(source_i, -lag)] = edge_str
        - For lagged links (lag >= 1): '-->' (may exist directed into target_j)
        - For contemporaneous links (lag == 0): 'o?o' (unoriented; valid for LPCMCI & PCMCI+)
        - For exogenous targets (ambient_c, hour_of_day, regime_index): omit all incoming links
          from endogenous/meter variables (only allow self-autocorrelation lag >= 1).
    """
    assumptions: dict[int, dict[tuple[int, int], str]] = {}

    for j, target_name in enumerate(var_names):
        links_j: dict[tuple[int, int], str] = {}
        is_exo_target = target_name in EXOGENOUS_VARS

        for i, source_name in enumerate(var_names):
            # Lagged links: lag in 1..tau_max ('-?>' marks optional links for LPCMCI/PCMCI+)
            for lag in range(1, tau_max + 1):
                if is_exo_target:
                    # Forbid all arrows from non-exogenous variables into ambient/hour/regime;
                    # permit exogenous self-persistence (e.g. ambient(t-1) -> ambient(t))
                    if i == j:
                        links_j[(i, -lag)] = "-?>"
                else:
                    links_j[(i, -lag)] = "-?>"

            # Contemporaneous links (lag == 0): symmetric 'o?o' among endogenous nodes only
            # so LPCMCI lag-0 symmetry holds and exogenous targets have zero incoming links.
            if (
                allow_contemporaneous
                and i != j
                and not is_exo_target
                and source_name not in EXOGENOUS_VARS
            ):
                links_j[(i, 0)] = "o?o"

        assumptions[j] = links_j
    return assumptions


def _block_bootstrap_indices(
    n_rows: int,
    block_steps: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Sample contiguous blocks of length block_steps with replacement to length n_rows."""
    b_len = max(2, min(block_steps, n_rows))
    max_start = max(1, n_rows - b_len + 1)
    n_blocks = int(np.ceil(n_rows / b_len))
    starts = rng.integers(0, max_start, size=n_blocks)
    chunks = [np.arange(s, s + b_len, dtype=np.int64) for s in starts]
    return np.concatenate(chunks)[:n_rows]


def _drop_near_constant_cols(
    data: NDArray[np.float64],
    var_names: tuple[str, ...],
    min_std: float = 1e-8,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Drop degenerate zero-variance columns so Fisher-Z / ParCorr does not divide by zero."""
    stds = np.std(data, axis=0)
    keep = [i for i, s in enumerate(stds) if np.isfinite(s) and s > min_std]
    return data[:, keep], tuple(var_names[i] for i in keep)


def _run_tigramite_once(
    data: NDArray[np.float64],
    var_names: tuple[str, ...],
    tau_max: int,
    pc_alpha: float,
    prefer_lpcmci: bool,
    row_mask: NDArray[np.bool_] | None = None,
) -> tuple[str, bool, str | None, list[tuple[str, str, int, str, float]]]:
    """Execute one LPCMCI (or PCMCI+ fallback) discovery pass using runtime-inspected signatures.

    Returns:
        (method_used, fallback_triggered, fallback_reason,
         list of (source, target, lag, edge_mark, val_effect))
    """
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr

    active_data, active_names = _drop_near_constant_cols(data, var_names)
    if len(active_names) < 2 or "residual" not in active_names:
        return ("skipped_degenerate", True, "Residual or driver columns are constant", [])

    # Standardize columns for numerical stability in ParCorr
    z_data = (active_data - active_data.mean(axis=0)) / np.maximum(active_data.std(axis=0), 1e-8)
    mask_mat = (
        np.broadcast_to(row_mask[:, np.newaxis], z_data.shape).copy()
        if row_mask is not None
        else None
    )
    dataframe = pp.DataFrame(z_data, var_names=list(active_names), mask=mask_mat)
    assumptions = build_link_assumptions(active_names, tau_max=tau_max)
    cond_test = ParCorr(mask_type="y") if mask_mat is not None else ParCorr()

    method_used = "tigramite.LPCMCI"
    fallback_triggered = False
    fallback_reason: str | None = None
    result: dict[str, Any] | None = None

    if prefer_lpcmci:
        try:
            from tigramite.lpcmci import LPCMCI

            init_params = inspect.signature(LPCMCI.__init__).parameters
            run_params = inspect.signature(LPCMCI.run_lpcmci).parameters

            init_kwargs: dict[str, Any] = {
                "dataframe": dataframe,
                "cond_ind_test": cond_test,
                "verbosity": 0,
            }
            run_kwargs: dict[str, Any] = {
                "tau_max": tau_max,
                "pc_alpha": pc_alpha,
            }
            # Truth Rule 3: place link_assumptions strictly where installed signature accepts it
            if "link_assumptions" in run_params:
                run_kwargs["link_assumptions"] = assumptions
            elif "link_assumptions" in init_params:
                init_kwargs["link_assumptions"] = assumptions

            lp = LPCMCI(**init_kwargs)
            result = lp.run_lpcmci(**run_kwargs)
        except Exception as exc:  # noqa: BLE001
            fallback_triggered = True
            fallback_reason = f"LPCMCI failed ({type(exc).__name__}: {exc}); fell back to PCMCI+"

    if result is None:
        from tigramite.pcmci import PCMCI

        method_used = "tigramite.PCMCI+"
        pcmci_test = ParCorr(mask_type="y") if mask_mat is not None else ParCorr()
        pcmci = PCMCI(dataframe=dataframe, cond_ind_test=pcmci_test, verbosity=0)
        run_params = inspect.signature(PCMCI.run_pcmciplus).parameters
        pcmci_kwargs: dict[str, Any] = {"tau_max": tau_max, "pc_alpha": pc_alpha}
        if "link_assumptions" in run_params:
            pcmci_kwargs["link_assumptions"] = assumptions
        result = pcmci.run_pcmciplus(**pcmci_kwargs)

    graph = result["graph"]
    val_matrix = result["val_matrix"]

    extracted: list[tuple[str, str, int, str, float]] = []
    n_v = len(active_names)
    for i in range(n_v):
        for j in range(n_v):
            target_name = active_names[j]
            source_name = active_names[i]
            # Hard guard: never accept an arrow pointing INTO exogenous weather/time/regime
            if target_name in EXOGENOUS_VARS and source_name != target_name:
                continue
            for lag in range(0, tau_max + 1):
                if i == j and lag == 0:
                    continue
                mark = str(graph[i, j, lag]).strip()
                if not mark:
                    continue
                # Extract edges directed into target_j (--> or o->) or latent-confounded (<-> / o-o)
                if mark in ("-->", "o->", "<->", "o-o", "x-x"):
                    # Avoid double-counting symmetric lag-0 undirected/bidirected pairs
                    if lag == 0 and mark in ("<->", "o-o", "x-x") and i > j:
                        continue
                    extracted.append(
                        (source_name, target_name, lag, mark, float(val_matrix[i, j, lag]))
                    )

    return method_used, fallback_triggered, fallback_reason, extracted


def run_chow_regime_invariance_test(
    dataset: CausalDataset,
    target_var: str = "residual",
    alpha: float = 0.05,
) -> tuple[float | None, float | None, int, int, bool]:
    """Lightweight Chow / F-test checking whether residual ~ drivers is invariant across regimes.

    Tests H0: linear driver coefficients beta_g are identical across all populated regimes g.
    """
    y = dataset.col(target_var)
    driver_cols = [
        dataset.col(name) for name in dataset.var_names if name not in (target_var, "regime_index")
    ]
    x_raw = np.column_stack(driver_cols)
    # Drop constant columns before OLS
    keep = np.std(x_raw, axis=0) > 1e-8
    x_use = x_raw[:, keep]
    x_design = np.column_stack([np.ones(len(y), dtype=np.float64), x_use])
    n_samples, k_params = x_design.shape

    regimes = dataset.regime_index
    unique_regimes = [
        int(g) for g in np.unique(regimes) if int(np.sum(regimes == g)) > k_params + 2
    ]
    if len(unique_regimes) < 2:
        return None, None, 0, 0, False

    # Filter to rows belonging to sufficiently populated regimes
    valid_mask = np.isin(regimes, unique_regimes)
    y_v = y[valid_mask]
    x_v = x_design[valid_mask]
    r_v = regimes[valid_mask]

    n_valid = len(y_v)
    g_count = len(unique_regimes)
    df1 = (g_count - 1) * k_params
    df2 = n_valid - g_count * k_params
    if df1 <= 0 or df2 <= 2:
        return None, None, 0, 0, False

    # Pooled OLS
    beta_p, *_ = np.linalg.lstsq(x_v, y_v, rcond=None)
    rss_pooled = float(np.sum((y_v - x_v @ beta_p) ** 2))

    # Unrestricted per-regime OLS
    rss_unrestricted = 0.0
    for g in unique_regimes:
        mg = r_v == g
        beta_g, *_ = np.linalg.lstsq(x_v[mg], y_v[mg], rcond=None)
        rss_unrestricted += float(np.sum((y_v[mg] - x_v[mg] @ beta_g) ** 2))

    if rss_unrestricted <= 1e-12:
        return None, None, df1, df2, False

    num = max(0.0, rss_pooled - rss_unrestricted) / float(df1)
    den = rss_unrestricted / float(df2)
    f_stat = num / den
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return round(float(f_stat), 4), round(p_val, 6), int(df1), int(df2), bool(p_val < alpha)


def run_cdnod_regime_check(
    dataset: CausalDataset,
    alpha: float = 0.05,
) -> tuple[bool, tuple[str, ...], str | None]:
    """Run causal-learn CD-NOD with regime_index to detect non-stationary mechanisms."""
    try:
        from causallearn.search.ConstraintBased.CDNOD import cdnod

        non_reg_names = [n for n in dataset.var_names if n != "regime_index"]
        raw = np.column_stack([dataset.col(n) for n in non_reg_names])
        active_data, active_names = _drop_near_constant_cols(raw, tuple(non_reg_names))
        if len(active_names) < 2:
            return False, (), "Too few non-constant variables for CD-NOD"

        z_data = (active_data - active_data.mean(axis=0)) / np.maximum(
            active_data.std(axis=0), 1e-8
        )
        c_indx = dataset.regime_index.astype(np.float64).reshape(-1, 1)
        if float(np.std(c_indx)) < 1e-8:
            return False, (), "regime_index is constant"

        sig_params = inspect.signature(cdnod).parameters
        kwargs: dict[str, Any] = {"alpha": alpha, "indep_test": "fisherz"}
        if "show_progress" in sig_params:
            kwargs["show_progress"] = False

        cg = cdnod(z_data, c_indx, **kwargs)
        adj = cg.G.graph
        # Last column/row in CD-NOD graph corresponds to the context/regime index C
        c_col = adj.shape[0] - 1
        linked: list[str] = []
        for idx, name in enumerate(active_names):
            if adj[c_col, idx] != 0 or adj[idx, c_col] != 0:
                linked.append(name)
        return True, tuple(sorted(linked)), None
    except Exception as exc:  # noqa: BLE001
        return False, (), f"{type(exc).__name__}: {exc}"


def fixed_physics_edges() -> tuple[CausalEdge, ...]:
    """Known transformer thermal physics edges — NEVER rediscovered by statistical search."""
    return (
        CausalEdge(
            source="load_current_k_eff",
            target="physics_theta_o_c",
            lag=1,
            edge_mark="-->",
            status=EdgeStatus.PHYSICS_FIXED,
            bootstrap_freq=1.0,
            mean_effect=None,
            rationale="Known IEC 60076-7 / IEEE C57.91 I^2*R oil heating mechanism (fixed).",
        ),
        CausalEdge(
            source="ambient_c",
            target="physics_theta_o_c",
            lag=0,
            edge_mark="-->",
            status=EdgeStatus.PHYSICS_FIXED,
            bootstrap_freq=1.0,
            mean_effect=None,
            rationale=(
                "Known thermal boundary condition: ambient temperature sets baseline oil temp "
                "(fixed)."
            ),
        ),
        CausalEdge(
            source="load_current_k_eff",
            target="physics_theta_h_c",
            lag=0,
            edge_mark="-->",
            status=EdgeStatus.PHYSICS_FIXED,
            bootstrap_freq=1.0,
            mean_effect=None,
            rationale="Known fast winding hot-spot gradient H*g_r*K^y (fixed).",
        ),
        CausalEdge(
            source="physics_theta_o_c",
            target="physics_theta_h_c",
            lag=0,
            edge_mark="-->",
            status=EdgeStatus.PHYSICS_FIXED,
            bootstrap_freq=1.0,
            mean_effect=None,
            rationale="Known definition theta_h = theta_o + delta_theta_h (fixed).",
        ),
    )


def unverified_prior_edges() -> tuple[CausalEdge, ...]:
    """Explicitly tagged domain priors that meter-only discovery cannot verify."""
    return (
        CausalEdge(
            source="latent_moisture",
            target="failure_hazard",
            lag=0,
            edge_mark="-->",
            status=EdgeStatus.UNVERIFIED_PRIOR,
            bootstrap_freq=0.0,
            mean_effect=None,
            rationale=(
                "Domain prior (unverified by meter data): internal paper moisture accelerates "
                "ageing and depresses bubble onset without creating a thermal residual."
            ),
        ),
    )


@traced("discovery")
def discover_residual_causal_graph(
    dataset: CausalDataset,
    config: DiscoveryConfig | None = None,
    provenance: str = "MEASURED",
) -> CausalGraph:
    """Run block-bootstrapped LPCMCI/PCMCI+ + CD-NOD + Chow invariance on physics residuals."""
    cfg = config or DiscoveryConfig()
    rng = np.random.default_rng(cfg.seed)
    n_rows = dataset.data.shape[0]
    block_steps = max(4, int(round((cfg.block_hours * 60.0) / dataset.dt_min)))

    # Aggregate edges across block-bootstrap resamples keyed by (source, target, lag)
    edge_hits: dict[tuple[str, str, int], int] = defaultdict(int)
    edge_marks: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    edge_vals: dict[tuple[str, str, int], list[float]] = defaultdict(list)

    method_used = "tigramite.LPCMCI"
    fallback_triggered = False
    fallback_reason: str | None = None

    for b in range(cfg.n_bootstrap):
        # Sample 0 uses full chronological series; subsequent draws use 4-6h block bootstrap
        if b == 0 and cfg.n_bootstrap == 1:
            boot_data = dataset.data
            row_mask = None
        else:
            idx = _block_bootstrap_indices(n_rows, block_steps=block_steps, rng=rng)
            boot_data = dataset.data[idx]
            # Mask cross-block seam rows so lagged transitions never span discontinuous blocks
            row_mask = np.zeros(len(idx), dtype=bool)
            for seam in range(block_steps, len(idx), block_steps):
                row_mask[seam : min(len(idx), seam + cfg.tau_max)] = True

        m_used, fb, fb_reason, found = _run_tigramite_once(
            data=boot_data,
            var_names=dataset.var_names,
            tau_max=cfg.tau_max,
            pc_alpha=cfg.pc_alpha,
            prefer_lpcmci=cfg.prefer_lpcmci,
            row_mask=row_mask,
        )
        method_used = m_used
        if fb:
            fallback_triggered = True
            fallback_reason = fb_reason

        seen_this_draw: set[tuple[str, str, int]] = set()
        for src, tgt, lag, mark, val in found:
            key = (src, tgt, lag)
            if key in seen_this_draw:
                continue
            seen_this_draw.add(key)
            edge_hits[key] += 1
            edge_marks[key].append(mark)
            edge_vals[key].append(val)

    # Regime-invariance cross-check: CD-NOD + Chow F-test
    cdnod_ok, cdnod_linked, cdnod_err = run_cdnod_regime_check(dataset, alpha=cfg.pc_alpha)
    chow_f, chow_p, df1, df2, chow_shift = run_chow_regime_invariance_test(
        dataset, target_var="residual", alpha=cfg.pc_alpha
    )
    regime_inv = RegimeInvarianceResult(
        cdnod_ran=cdnod_ok,
        cdnod_regime_linked_vars=cdnod_linked,
        chow_f_stat=chow_f,
        chow_p_value=chow_p,
        chow_df1=df1,
        chow_df2=df2,
        regime_shift_detected=bool(chow_shift or ("residual" in cdnod_linked)),
        cdnod_error=cdnod_err,
    )

    # Assemble nodes (fixed physics nodes + residual discovery nodes + unobserved moisture prior)
    nodes: list[CausalNode] = [
        CausalNode(id="load_current_k_eff", role="physics_driver", exogenous=False),
        CausalNode(id="physics_theta_o_c", role="physics_state", exogenous=False),
        CausalNode(id="physics_theta_h_c", role="physics_state", exogenous=False),
        CausalNode(id="latent_moisture", role="latent_unobserved", exogenous=True),
        CausalNode(id="failure_hazard", role="physics_state", exogenous=False),
    ]
    for name in dataset.var_names:
        if name == "residual":
            role = "residual_target"
        elif name in EXOGENOUS_VARS:
            role = "exogenous_time_weather"
        else:
            role = "candidate_driver"
        nodes.append(CausalNode(id=name, role=role, exogenous=(name in EXOGENOUS_VARS)))

    edges: list[CausalEdge] = list(fixed_physics_edges())
    edges.extend(unverified_prior_edges())

    # Retain only edges appearing in >= retention_threshold (default 70%) of bootstrap resamples
    for (src, tgt, lag), count in sorted(edge_hits.items()):
        freq = count / float(cfg.n_bootstrap)
        if freq < cfg.retention_threshold:
            continue
        # Skip trivial self-autocorrelation edges from final summary graph (keep cross-links)
        if src == tgt:
            continue
        marks = edge_marks[(src, tgt, lag)]
        # Majority edge mark across draws
        dominant_mark = max(set(marks), key=marks.count)
        mean_eff = float(np.mean(edge_vals[(src, tgt, lag)]))

        if dominant_mark in ("<->", "o-o", "x-x"):
            status = EdgeStatus.FLAGGED_LATENT
            rationale = (
                f"Ambiguous/confounded link ({dominant_mark}) retained in {freq * 100:.0f}% "
                f"of {cfg.block_hours:.0f}h block bootstraps; indicates unmeasured common cause."
            )
        else:
            status = EdgeStatus.DISCOVERED
            rationale = (
                f"Residual-layer edge retained in {freq * 100:.0f}% of {cfg.block_hours:.0f}h "
                f"block bootstraps via {method_used} (mean partial corr {mean_eff:+.3f})."
            )
        edges.append(
            CausalEdge(
                source=src,
                target=tgt,
                lag=lag,
                edge_mark=dominant_mark,
                status=status,
                bootstrap_freq=freq,
                mean_effect=mean_eff,
                rationale=rationale,
            )
        )

    return CausalGraph(
        schema_version=CAUSAL_GRAPH_SCHEMA_VERSION,
        provenance=provenance,
        git_hash=_git_hash(),
        seed=cfg.seed,
        method_used=method_used,
        fallback_triggered=fallback_triggered,
        fallback_reason=fallback_reason,
        bootstrap_config={
            "n_resamples": cfg.n_bootstrap,
            "block_hours": cfg.block_hours,
            "block_steps": block_steps,
            "retention_threshold": cfg.retention_threshold,
        },
        regime_invariance=regime_inv,
        nodes=tuple(nodes),
        edges=tuple(edges),
    )
