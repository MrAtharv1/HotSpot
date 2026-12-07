import { scaleLinear } from "d3-scale";
import { curveMonotoneX, line } from "d3-shape";
import { RotateCcw } from "lucide-react";
import { useMemo } from "react";
import { formatCurrencyInr, HEAT_AMBER, HEAT_VERMILION, SAFE_TEAL } from "@/lib/heatColor";
import type { ProbeResult } from "@/types/api";

interface NotSurePanelProps {
  probe: ProbeResult;
  isCannotTell: boolean;
  probePlayed: boolean;
  onPlayProbe: () => void;
  onResetProbe: () => void;
}

const DEFAULT_MOISTURE_PROBE_COST_INR = 2500;

function getProbeButtonLabel(probeType: string): string {
  if (probeType === "probe_oil_moisture") return "Run oil moisture probe";
  if (probeType === "probe_ct_clamp") return "Run clamp CT check";
  return "Run IR thermal scan";
}

export function NotSurePanel({
  probe,
  isCannotTell,
  probePlayed,
  onPlayProbe,
  onResetProbe,
}: NotSurePanelProps) {
  const isProposal = "status" in probe && probe.status === "cannot_tell";
  const showPanel = isCannotTell || isProposal;

  const w = 320;
  const h = 112;
  const xScale = scaleLinear().domain([0, 20]).range([10, w - 10]);
  const yScale = scaleLinear().domain([0, 1]).range([h - 14, 12]);

  // Pre-probe: overlapping indistinguishable curves along observed meter current
  // Post-probe: curves separate sharply revealing true moisture/CT state
  const curves = useMemo(() => {
    const xs = Array.from({ length: 21 }, (_, i) => i);
    const base = xs.map((x) => {
      const t = x / 20;
      return 0.16 + 0.36 * Math.sin(t * Math.PI * 1.15) + 0.12 * t;
    });
    const curveA = xs.map((x, idx) => ({
      x,
      y: probePlayed ? Math.max(0.08, base[idx] - 0.18) : base[idx] + 0.015 * Math.sin(x),
    }));
    const curveB = xs.map((x, idx) => ({
      x,
      y: probePlayed
        ? Math.min(0.95, base[idx] + 0.34)
        : base[idx] - 0.015 * Math.cos(x),
    }));
    const curveC = xs.map((x, idx) => ({
      x,
      y: probePlayed ? Math.max(0.05, base[idx] - 0.25) : base[idx] + 0.01 * Math.sin(x * 1.4),
    }));

    const makePath = line<{ x: number; y: number }>()
      .x((d) => xScale(d.x))
      .y((d) => yScale(d.y))
      .curve(curveMonotoneX);

    return {
      dry: makePath(curveA) ?? "",
      latent: makePath(curveB) ?? "",
      cooling: makePath(curveC) ?? "",
    };
  }, [probePlayed, xScale, yScale]);

  if (!showPanel) return null;

  const probeType = isProposal ? probe.proposed_probe : "probe_oil_moisture";
  const probeCostInr = isProposal ? probe.estimated_cost_inr : DEFAULT_MOISTURE_PROBE_COST_INR;
  const hypothesisLabel = isProposal
    ? probe.competing_hypotheses[0]?.split(" ").slice(0, 3).join(" ")
    : "Dry paper vs moisture";

  return (
    <div className="p-4 hairline-b space-y-3 bg-bg1">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-15 font-medium text-ink-primary">
            {probePlayed ? "Hypothesis resolved" : "Meter cannot separate"}
          </div>
          <div className="text-12 text-ink-tertiary">
            {probePlayed ? "Uncertainty halo collapsed" : "Overlapping risk curves"}
          </div>
        </div>
        {probePlayed && (
          <button
            type="button"
            onClick={onResetProbe}
            className="h-7 px-2 rounded-sm6 bg-bg2 hairline flex items-center gap-1 text-12 text-ink-secondary hover:text-ink-primary"
            aria-label="Reset probe"
          >
            <RotateCcw strokeWidth={1.5} className="w-3 h-3" />
            <span>Reset</span>
          </button>
        )}
      </div>

      {/* Overlapping / Collapsing Hypothesis Curves */}
      <div className="rounded-sm6 bg-bg0 hairline p-2.5">
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-[108px]">
          <line x1="10" x2={w - 10} y1={h - 14} y2={h - 14} stroke="var(--border)" strokeWidth={1} />
          {curves.dry && (
            <path
              d={curves.dry}
              fill="none"
              stroke={SAFE_TEAL}
              strokeWidth={1.5}
              style={{
                opacity: probePlayed ? 0.35 : 0.9,
                transition: "opacity 200ms cubic-bezier(0.2, 0, 0, 1)",
              }}
            />
          )}
          {curves.cooling && (
            <path
              d={curves.cooling}
              fill="none"
              stroke={HEAT_AMBER}
              strokeWidth={1.5}
              strokeDasharray="3 3"
              style={{
                opacity: probePlayed ? 0.25 : 0.85,
                transition: "opacity 200ms cubic-bezier(0.2, 0, 0, 1)",
              }}
            />
          )}
          {curves.latent && (
            <path
              d={curves.latent}
              fill="none"
              stroke={HEAT_VERMILION}
              strokeWidth={probePlayed ? 2.25 : 1.5}
              style={{
                opacity: 1,
                transition: "stroke-width 200ms cubic-bezier(0.2, 0, 0, 1)",
              }}
            />
          )}
        </svg>

        <div className="mt-1.5 flex items-center justify-between text-12 text-ink-secondary">
          <span>{hypothesisLabel}</span>
          <span style={{ color: probePlayed ? HEAT_VERMILION : HEAT_AMBER }}>
            {probePlayed
              ? "Latent fault confirmed"
              : isProposal
                ? "Press Space to test"
                : "Low VOI · Space to test"}
          </span>
        </div>
      </div>

      {/* Single Primary Probe Action Button + SC Cost Chip */}
      <button
        type="button"
        onClick={onPlayProbe}
        disabled={probePlayed}
        className={`w-full h-9 px-3 rounded-sm6 flex items-center justify-between text-13 font-medium transition-colors ${
          probePlayed
            ? "bg-bg0 hairline text-safe-teal cursor-default"
            : "bg-bg2 border border-ink-primary text-ink-primary hover:bg-bg0"
        }`}
      >
        <span>
          {probePlayed ? "Probe completed" : getProbeButtonLabel(probeType)}
        </span>
        <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg1 hairline text-12 text-ink-secondary">
          {`SC · ₹${formatCurrencyInr(probeCostInr)}`}
        </span>
      </button>
    </div>
  );
}
