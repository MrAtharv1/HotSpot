import * as Tooltip from "@radix-ui/react-tooltip";
import { scaleLinear } from "d3-scale";
import { useCallback, useEffect, useState } from "react";
import { Claim } from "@/components/Claim";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
import { getBenchmark } from "@/lib/api";
import { HEAT_AMBER, HEAT_VERMILION, SAFE_TEAL } from "@/lib/heatColor";
import {
  formatLossMetric,
  formatLossScope,
  formatPolicyLabel,
  POLICY_LABELS,
} from "@/lib/labels";
import type { BenchmarkResponse, DataSourceMode } from "@/types/api";

interface ProofScreenProps {
  onModeUpdate: (mode: DataSourceMode) => void;
}

type MetricToggle = "per_lakh" | "per_crew" | "false_alarms";

const POLICY_ORDER = [
  "P4_causaltwin",
  "P1_threshold_80pct",
  "P3_unconstrained_l1_cf",
  "P2_lgbm_treeshap",
  "P0_do_nothing",
  "P5_oracle",
];

function ProvenanceBadge({
  chip,
  detail,
}: {
  chip: "M" | "S" | "SC" | "V";
  detail: string;
}) {
  return (
    <Tooltip.Provider delayDuration={150}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary cursor-help">
            {chip}
          </span>
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            sideOffset={6}
            className="z-50 max-w-[280px] rounded-sm6 bg-bg2 hairline p-2 text-12 text-ink-primary"
          >
            {detail}
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

export function ProofScreen({ onModeUpdate }: ProofScreenProps) {
  const [bench, setBench] = useState<BenchmarkResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [metric, setMetric] = useState<MetricToggle>("per_lakh");

  const load = useCallback(async () => {
    setLoading(true);
    setErr(null);
    try {
      const { data, mode } = await getBenchmark();
      setBench(data);
      onModeUpdate(mode);
      setLoading(false);
    } catch {
      setErr("Could not load benchmark");
      setLoading(false);
    }
  }, [onModeUpdate]);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) return <RouteSkeleton label="Loading 30-seed benchmark" />;
  if (err || !bench) return <ErrorState message={err ?? "No benchmark data"} onRetry={load} />;

  const policiesMap = bench.benchmark.policies ?? {};
  const gitHash = bench.benchmark.git_hash ?? bench.contract.git_hash;
  const nSeeds = bench.benchmark.config?.n_seeds ?? bench.contract.seed_count;
  const sourceDetail = `${bench.result_file} · git ${gitHash} · ${nSeeds} paired seeds · SIMULATOR ASSUMPTION`;

  const rows = POLICY_ORDER.map((pid) => {
    const raw = policiesMap[pid];
    if (!raw) return null;
    const stat =
      metric === "per_lakh"
        ? raw.failures_prevented_per_lakh_inr
        : metric === "per_crew"
          ? raw.failures_prevented_per_100_crew_hours
          : raw.false_alarm_truck_rolls;
    return {
      pid,
      label: POLICY_LABELS[pid] ?? pid,
      mean: stat.mean,
      ciLow: stat.ci_low,
      ciHigh: stat.ci_high,
    };
  }).filter((r): r is NonNullable<typeof r> => r !== null);

  const maxVal = Math.max(0.5, ...rows.map((r) => r.ciHigh)) * 1.1;
  const svgW = 720;
  const svgH = 240;
  const padL = 128;
  const padR = 72;
  const padT = 18;
  const padB = 26;
  const xScale = scaleLinear().domain([0, maxVal]).range([padL, svgW - padR]);
  const rowStep = (svgH - padT - padB) / Math.max(1, rows.length);

  const losses = bench.benchmark.where_we_lose ?? [];

  return (
    <div className="max-w-[1040px] mx-auto p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-20 font-medium text-ink-primary">Benchmark proof</div>
          <div className="text-12 text-ink-tertiary">{`${nSeeds}-trial safety & cost comparison`}</div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <ProvenanceBadge chip="M" detail={sourceDetail} />
          <div className="inline-flex flex-wrap rounded-sm6 bg-bg1 hairline p-1 gap-1">
            {(
              [
                { id: "per_lakh", label: "Per ₹1L" },
                { id: "per_crew", label: "Per 100 crew-h" },
                { id: "false_alarms", label: "False alarms" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setMetric(tab.id)}
                className={`h-7 px-2.5 rounded-sm6 text-12 whitespace-nowrap transition-colors ${
                  metric === tab.id
                    ? "bg-bg2 border border-ink-primary text-ink-primary"
                    : "text-ink-secondary hover:text-ink-primary"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Headline Verified Claims Row */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-12 text-ink-secondary">Efficiency per lakh ₹</span>
            <ProvenanceBadge chip="M" detail={sourceDetail} />
          </div>
          <div className="mono-num text-32 font-medium text-safe-teal">
            <Claim id="bench_p4_per_lakh_inr" decimals={3} />
          </div>
        </div>
        <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-12 text-ink-secondary">Hotspot / crew-h</span>
            <ProvenanceBadge chip="M" detail={sourceDetail} />
          </div>
          <div className="mono-num text-32 font-medium text-ink-primary">
            <Claim id="bench_p4_per_100_crew_hours" decimals={3} />
          </div>
        </div>
        <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-1">
          <div className="flex items-center justify-between">
            <span className="text-12 text-ink-secondary">Real oil RMSE</span>
            <ProvenanceBadge chip="M" detail="results/twin_validation.json" />
          </div>
          <div className="mono-num text-32 font-medium text-ink-primary">
            <Claim id="twin_kaggle_oil_rmse" decimals={2} suffix=" °C" />
          </div>
        </div>
      </div>

      {/* Hand-Built SVG 95% CI Whisker Plot */}
      <div className="rounded-lg10 bg-bg1 hairline p-4">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} className="w-full h-auto">
          {xScale.ticks(5).map((t) => (
            <g key={t}>
              <line
                x1={xScale(t)}
                x2={xScale(t)}
                y1={padT}
                y2={svgH - padB}
                stroke="var(--border)"
                strokeWidth={1}
              />
              <text
                x={xScale(t)}
                y={svgH - 8}
                textAnchor="middle"
                fill="var(--text-tertiary)"
                fontSize="10"
                fontFamily="'Geist Mono Variable', monospace"
              >
                {t}
              </text>
            </g>
          ))}

          {rows.map((r, idx) => {
            const cy = padT + idx * rowStep + rowStep * 0.5;
            const accent =
              r.pid === "P4_causaltwin"
                ? SAFE_TEAL
                : r.pid === "P2_lgbm_treeshap"
                  ? HEAT_VERMILION
                  : r.pid === "P5_oracle"
                    ? HEAT_AMBER
                    : "#8B8B94";
            const x1 = xScale(r.ciLow);
            const x2 = xScale(r.ciHigh);
            const xm = xScale(r.mean);
            return (
              <g key={r.pid}>
                <text
                  x={padL - 10}
                  y={cy + 4}
                  textAnchor="end"
                  fill={r.pid === "P4_causaltwin" ? "var(--text-primary)" : "var(--text-secondary)"}
                  fontSize="12"
                  fontFamily="'Geist Variable', sans-serif"
                >
                  {r.label}
                </text>
                <line x1={x1} x2={x2} y1={cy} y2={cy} stroke={accent} strokeWidth={1.5} />
                <line x1={x1} x2={x1} y1={cy - 4} y2={cy + 4} stroke={accent} strokeWidth={1.5} />
                <line x1={x2} x2={x2} y1={cy - 4} y2={cy + 4} stroke={accent} strokeWidth={1.5} />
                <circle cx={xm} cy={cy} r={r.pid === "P4_causaltwin" ? 5 : 4} fill={accent} />
                <text
                  x={svgW - padR + 8}
                  y={cy + 4}
                  fill="var(--text-primary)"
                  fontSize="11"
                  fontFamily="'Geist Mono Variable', monospace"
                >
                  {r.mean.toFixed(3)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Mandatory Visible Where We Lose Table */}
      <div className="rounded-lg10 bg-bg1 hairline overflow-hidden">
        <div className="px-4 py-3 hairline-b flex items-center justify-between">
          <div>
            <div className="text-15 font-medium text-ink-primary">Where we lose</div>
            <div className="text-12 text-ink-tertiary">Auto-reported losses vs rivals</div>
          </div>
          <ProvenanceBadge chip="M" detail={sourceDetail} />
        </div>
        {losses.length === 0 ? (
          <div className="p-6 text-center text-13 text-ink-tertiary">No recorded losses</div>
        ) : (
          <div className="w-full overflow-x-auto">
            <table className="w-full min-w-[540px] text-left border-collapse">
              <thead>
                <tr className="hairline-b text-12 text-ink-secondary">
                  <th className="py-2.5 px-3 sm:px-4 font-normal">Scope</th>
                  <th className="py-2.5 px-3 sm:px-4 font-normal">Metric</th>
                  <th className="py-2.5 px-3 sm:px-4 font-normal">Winner policy</th>
                  <th className="py-2.5 px-3 sm:px-4 font-normal text-right whitespace-nowrap">Winner val</th>
                  <th className="py-2.5 px-3 sm:px-4 font-normal text-right">Hotspot</th>
                </tr>
              </thead>
              <tbody>
                {losses.map((row, idx) => (
                  <tr key={`${row.scope}-${row.metric}-${idx}`} className="hairline-b text-12">
                    <td className="py-2.5 px-3 sm:px-4 text-ink-secondary" title={row.scope}>
                      {formatLossScope(row.scope)}
                    </td>
                    <td className="py-2.5 px-3 sm:px-4 text-ink-primary" title={row.metric}>
                      {formatLossMetric(row.metric)}
                    </td>
                    <td className="py-2.5 px-3 sm:px-4 text-heat-amber" title={row.winner_policy}>
                      {formatPolicyLabel(row.winner_policy)}
                    </td>
                    <td className="py-2.5 px-3 sm:px-4 mono-num text-right text-ink-primary">
                      {row.winner_value.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 sm:px-4 mono-num text-right text-ink-secondary">
                      {row.p4_value.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
