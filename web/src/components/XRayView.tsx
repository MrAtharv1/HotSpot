import { scaleLinear } from "d3-scale";
import { area, curveMonotoneX, line } from "d3-shape";
import { ArrowLeft, GripHorizontal } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import { PhoneWorkOrderDialog } from "@/components/PhoneWorkOrderDialog";
import { heatColorForRisk, heatColorForTemp, formatCurrencyInr } from "@/lib/heatColor";
import { formatEpistemicLabel, UI_TERMS } from "@/lib/labels";
import { useAppStore } from "@/store/useAppStore";
import type {
  InterventionLadder,
  ResponseGridPoint,
  TransformerDetail,
  TransformerResponseGrids,
} from "@/types/api";

interface XRayViewProps {
  detail: TransformerDetail;
  grids: TransformerResponseGrids;
  ladder: InterventionLadder;
  probePlayed: boolean;
}

function interpolateGridPoint(
  points: ResponseGridPoint[],
  amps: number,
): ResponseGridPoint | null {
  if (!points || points.length === 0) return null;
  const sorted = [...points].sort((a, b) => a.magnitude - b.magnitude);
  if (amps <= sorted[0].magnitude) return sorted[0];
  if (amps >= sorted[sorted.length - 1].magnitude) return sorted[sorted.length - 1];

  for (let i = 0; i < sorted.length - 1; i += 1) {
    const a = sorted[i];
    const b = sorted[i + 1];
    if (amps >= a.magnitude && amps <= b.magnitude) {
      const span = b.magnitude - a.magnitude;
      const t = span > 0 ? (amps - a.magnitude) / span : 0;
      return {
        magnitude: amps,
        unit: a.unit,
        peak_hotspot_mean_c: a.peak_hotspot_mean_c + (b.peak_hotspot_mean_c - a.peak_hotspot_mean_c) * t,
        peak_hotspot_ucb90_c: a.peak_hotspot_ucb90_c + (b.peak_hotspot_ucb90_c - a.peak_hotspot_ucb90_c) * t,
        risk_mean: a.risk_mean + (b.risk_mean - a.risk_mean) * t,
        risk_ucb90: a.risk_ucb90 + (b.risk_ucb90 - a.risk_ucb90) * t,
      };
    }
  }
  return sorted[0];
}

function snapToDiscreteStep(points: ResponseGridPoint[], amps: number): number {
  if (!points || points.length === 0) return 0;
  let best = points[0].magnitude;
  let bestDiff = Math.abs(amps - best);
  for (const pt of points) {
    const diff = Math.abs(amps - pt.magnitude);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = pt.magnitude;
    }
  }
  return best;
}

export function XRayView({ detail, grids, ladder, probePlayed }: XRayViewProps) {
  const navigate = useAppStore((s) => s.navigate);
  const heatVision = useAppStore((s) => s.heatVision);
  const rebalanceAmps = useAppStore((s) => s.rebalanceAmps);
  const setRebalanceAmps = useAppStore((s) => s.setRebalanceAmps);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const gridPoints = grids.grids.phase_rebalance;
  const maxAmps = gridPoints.length > 0 ? Math.max(...gridPoints.map((p) => p.magnitude)) : 30;

  // Identify peak timestep cleanly so initial view highlights worst stress instant
  const peakSeriesIdx = useMemo(() => {
    let bestIdx = 0;
    let bestVal = -Infinity;
    detail.series.forEach((pt, idx) => {
      if (pt.inferred_hotspot_c > bestVal) {
        bestVal = pt.inferred_hotspot_c;
        bestIdx = idx;
      }
    });
    return bestIdx;
  }, [detail.series]);

  const [crosshairIdx, setCrosshairIdx] = useState<number | null>(null);
  const activeIdx = crosshairIdx ?? peakSeriesIdx;
  const activeSample = detail.series[activeIdx] ?? detail.series[0];

  // Zero-round-trip <16ms grid evaluation strictly from /grid/{id}
  const baseGridPt = gridPoints[0] ?? null;
  const liveGridPt = useMemo(
    () => interpolateGridPoint(gridPoints, rebalanceAmps),
    [gridPoints, rebalanceAmps],
  );

  const rawBasePeak = useMemo(
    () => Math.max(...detail.series.map((s) => s.inferred_hotspot_c)),
    [detail.series],
  );
  const deltaHotspotC =
    liveGridPt && baseGridPt
      ? liveGridPt.peak_hotspot_mean_c - baseGridPt.peak_hotspot_mean_c
      : 0;

  const livePeakC = Math.max(40, rawBasePeak + deltaHotspotC);
  const baseRisk = liveGridPt ? liveGridPt.risk_ucb90 : 0.05;
  const liveHotColor = heatColorForTemp(livePeakC);
  const liveRiskColor = heatColorForRisk(baseRisk, 0.06);

  // Active 3-phase currents adjusted synchronously when dragging TRY IT handle
  const rawPhases = useMemo(() => {
    const r = activeSample?.i_r_a ?? 0;
    const y = activeSample?.i_y_a ?? 0;
    const b = activeSample?.i_b_a ?? 0;
    const items = [
      { key: "R", amps: r },
      { key: "Y", amps: y },
      { key: "B", amps: b },
    ];
    let hotKey = "R";
    let hotVal = -1;
    for (const it of items) {
      if (it.amps > hotVal) {
        hotVal = it.amps;
        hotKey = it.key;
      }
    }
    const shift = Math.min(rebalanceAmps, Math.max(0, hotVal * 0.48));
    return items.map((it) => {
      const adjusted =
        it.key === hotKey ? Math.max(0, it.amps - shift) : it.amps + shift * 0.5;
      return { key: it.key, base: it.amps, adjusted };
    });
  }, [activeSample, rebalanceAmps]);

  const maxPhaseAmps = Math.max(
    1,
    ...detail.series.flatMap((s) => [s.i_r_a ?? 0, s.i_y_a ?? 0, s.i_b_a ?? 0]),
    ...rawPhases.map((p) => p.adjusted),
  );

  const ratedPhaseAmps = (detail.rated_kva * 1000) / (Math.sqrt(3) * detail.rated_v_ll);

  // Uncertainty halo radius reacts to conformal band width + Screen 4 probe collapse
  const rawCiWidth = Math.max(
    4,
    (activeSample?.hotspot_ci90_high_c ?? 100) - (activeSample?.hotspot_ci90_low_c ?? 92),
  );
  const effectiveCiWidth =
    detail.epistemic_state === "cannot_tell_probe_needed" && !probePlayed
      ? rawCiWidth * 1.9
      : probePlayed
        ? rawCiWidth * 0.45
        : rawCiWidth;
  const haloRadius = Math.min(48, Math.max(18, effectiveCiWidth * 1.45));

  // Cost chip for rebalance action from ladder
  const rebalanceOpt = ladder.options.find((o) => o.action === "phase_rebalance");
  const rebalanceCostInr = rebalanceOpt?.cost_inr ?? 0;

  // 24h bottom curve geometry (D3 scales + D3 shape)
  const chartW = 720;
  const chartH = 172;
  const padL = 38;
  const padR = 14;
  const padT = 14;
  const padB = 26;

  const adjustedSeries = useMemo(
    () =>
      detail.series.map((pt) => {
        const shrinkFactor =
          detail.epistemic_state === "cannot_tell_probe_needed" && !probePlayed
            ? 1.6
            : probePlayed
              ? 0.45
              : 1.0;
        const mean = pt.inferred_hotspot_c + deltaHotspotC;
        const half = ((pt.hotspot_ci90_high_c - pt.hotspot_ci90_low_c) * 0.5) * shrinkFactor;
        return {
          ...pt,
          mean,
          lo: mean - half,
          hi: mean + half,
        };
      }),
    [detail.series, detail.epistemic_state, deltaHotspotC, probePlayed],
  );

  const xScale = useMemo(
    () =>
      scaleLinear()
        .domain([0, Math.max(1, adjustedSeries.length - 1)])
        .range([padL, chartW - padR]),
    [adjustedSeries.length],
  );

  const yDomainMax = useMemo(
    () =>
      Math.max(
        130,
        ...adjustedSeries.map((s) => s.hi),
        ...detail.series.map((s) => s.hotspot_ci90_high_c),
      ),
    [adjustedSeries, detail.series],
  );
  const yDomainMin = useMemo(
    () =>
      Math.min(
        20,
        ...adjustedSeries.map((s) => s.lo),
        ...detail.series.map((s) => s.ambient_c),
      ),
    [adjustedSeries, detail.series],
  );

  const yScale = useMemo(
    () =>
      scaleLinear()
        .domain([yDomainMin - 4, yDomainMax + 6])
        .range([chartH - padB, padT]),
    [yDomainMin, yDomainMax],
  );

  const ciBandPath = useMemo(() => {
    const gen = area<(typeof adjustedSeries)[number]>()
      .x((_d, i) => xScale(i))
      .y0((d) => yScale(d.lo))
      .y1((d) => yScale(d.hi))
      .curve(curveMonotoneX);
    return gen(adjustedSeries) ?? "";
  }, [adjustedSeries, xScale, yScale]);

  const hotspotLinePath = useMemo(() => {
    const gen = line<(typeof adjustedSeries)[number]>()
      .x((_d, i) => xScale(i))
      .y((d) => yScale(d.mean))
      .curve(curveMonotoneX);
    return gen(adjustedSeries) ?? "";
  }, [adjustedSeries, xScale, yScale]);

  const ambientLinePath = useMemo(() => {
    const gen = line<(typeof adjustedSeries)[number]>()
      .x((_d, i) => xScale(i))
      .y((d) => yScale(d.ambient_c))
      .curve(curveMonotoneX);
    return gen(adjustedSeries) ?? "";
  }, [adjustedSeries, xScale, yScale]);

  const updateDragFromClientX = (clientX: number, snap: boolean) => {
    const el = trackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const rawAmps = frac * maxAmps;
    setRebalanceAmps(snap ? snapToDiscreteStep(gridPoints, rawAmps) : rawAmps);
  };

  const activePoint = adjustedSeries[activeIdx] ?? adjustedSeries[0];
  const crossX = xScale(activeIdx);
  const crossY = yScale(activePoint?.mean ?? 80);
  const totalWindowHours = Math.round((detail.series.length * detail.dt_min) / 60);
  const formattedTime = activePoint
    ? new Date(activePoint.timestamp_utc).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        hour12: false,
      })
    : "";

  return (
    <div className="h-full flex flex-col justify-between p-5 gap-4">
      {/* Top Unit Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => navigate("/app")}
            className="h-8 px-2.5 rounded-sm6 bg-bg1 hairline flex items-center gap-1.5 text-12 text-ink-secondary hover:text-ink-primary hover:bg-bg2 transition-colors"
          >
            <ArrowLeft strokeWidth={1.5} className="w-3.5 h-3.5" />
            <span>Fleet</span>
          </button>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="mono-num text-20 font-medium text-ink-primary whitespace-nowrap">{detail.dt_id}</span>
              <span className="mono-num px-2 py-0.5 rounded-sm6 bg-bg1 hairline text-12 text-ink-secondary whitespace-nowrap">
                {`${Math.round(detail.rated_kva)} kVA`}
              </span>
              <span
                className="px-2 py-0.5 rounded-sm6 bg-bg1 hairline text-12 whitespace-nowrap"
                title={detail.epistemic_state}
                style={{
                  color:
                    detail.epistemic_state === "cannot_tell_probe_needed" && !probePlayed
                      ? "#F2B84B"
                      : "#5FB8A6",
                }}
              >
                {detail.epistemic_state === "cannot_tell_probe_needed" && !probePlayed
                  ? formatEpistemicLabel("cannot_tell")
                  : formatEpistemicLabel("identified")}
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <div className="text-right">
            <div className="text-12 text-ink-tertiary">Peak hot-spot</div>
            <div className="mono-num text-32 font-medium" style={{ color: liveHotColor }}>
              {`${livePeakC.toFixed(1)} °C`}
            </div>
          </div>
          <div className="text-right pl-4 hairline-l" title="90% upper confidence bound (risk_ucb90)">
            <div className="text-12 text-ink-tertiary">{UI_TERMS.worstCaseRisk}</div>
            <div className="mono-num text-20 font-medium" style={{ color: liveRiskColor }}>
              {`${(baseRisk * 100).toFixed(2)}%`}
            </div>
          </div>
          <div className="pl-2">
            <PhoneWorkOrderDialog dtId={detail.dt_id} />
          </div>
        </div>
      </div>

      {/* Middle Row: 3 Phase Bars Left + Hand-Built Pole Transformer SVG Center */}
      <div className="flex-1 min-h-[250px] grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
        {/* Left: 3 Vertical Phase Bars (R/Y/B) */}
        <div className="md:col-span-4 h-full rounded-lg10 bg-bg1 hairline p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <span className="text-13 font-medium text-ink-primary">Phase currents</span>
            <span className="mono-num text-12 text-ink-tertiary">{formattedTime}</span>
          </div>

          <div className="flex-1 flex items-end justify-around gap-4 py-4">
            {rawPhases.map((p) => {
              const heightPct = Math.min(100, Math.max(6, (p.adjusted / maxPhaseAmps) * 100));
              const ratio = p.adjusted / Math.max(1, ratedPhaseAmps);
              const color =
                ratio >= 1.1
                  ? "#FF5A36"
                  : ratio >= 0.85
                    ? "#F2B84B"
                    : "#5FB8A6";
              return (
                <div key={p.key} className="flex flex-col items-center h-full justify-end gap-2 w-12">
                  <span className="mono-num text-12 text-ink-primary">
                    {`${p.adjusted.toFixed(0)}A`}
                  </span>
                  <div className="w-5 h-32 rounded-sm6 bg-bg2 hairline flex items-end overflow-hidden p-0.5">
                    <div
                      className="w-full rounded-sm6 transition-all duration-75"
                      style={{ height: `${heightPct}%`, backgroundColor: color }}
                    />
                  </div>
                  <span className="mono-num text-12 text-ink-secondary">{p.key}</span>
                </div>
              );
            })}
          </div>

          <div className="flex items-center justify-between pt-2 hairline-t text-12 text-ink-tertiary">
            <span>Neutral current</span>
            <span className="mono-num text-ink-secondary">
              {`${Math.max(0, (activeSample?.i_n_a ?? 0) - rebalanceAmps * 1.1).toFixed(1)} A`}
            </span>
          </div>
        </div>

        {/* Center: Pole-Mounted Transformer Technical Line Drawing */}
        <div className="md:col-span-8 h-full rounded-lg10 bg-bg1 hairline p-4 flex flex-col justify-between relative overflow-hidden">
          <div className="flex items-center justify-between">
            <span className="text-13 font-medium text-ink-primary">Thermal X-Ray</span>
            <span className="text-12 text-ink-tertiary">
              {heatVision ? "Heat vision active" : "Hold Shift for internal thermal"}
            </span>
          </div>

          <div className="flex-1 flex items-center justify-center">
            <svg
              viewBox="0 0 460 220"
              className="w-full max-w-[460px] h-auto text-ink-secondary"
              aria-label="Pole-mounted transformer schematic"
            >
              {/* Pole H-frame silhouette */}
              <line x1="64" y1="16" x2="64" y2="206" stroke="currentColor" strokeWidth={1.5} opacity={0.45} />
              <line x1="396" y1="16" x2="396" y2="206" stroke="currentColor" strokeWidth={1.5} opacity={0.45} />
              <line x1="48" y1="176" x2="412" y2="176" stroke="currentColor" strokeWidth={2} opacity={0.55} />
              <line x1="48" y1="42" x2="412" y2="42" stroke="currentColor" strokeWidth={1.25} opacity={0.35} />

              {/* Conservator tank above main tank */}
              <rect x="260" y="54" width="66" height="22" rx="4" fill="none" stroke="currentColor" strokeWidth={1.25} />
              <line x1="286" y1="76" x2="286" y2="92" stroke="currentColor" strokeWidth={1.25} />

              {/* Main transformer tank */}
              <rect
                x="156"
                y="92"
                width="148"
                height="84"
                rx="4"
                fill={heatVision ? liveHotColor : "none"}
                fillOpacity={heatVision ? 0.14 : 0}
                stroke="currentColor"
                strokeWidth={1.5}
              />

              {/* Radiator cooling fins */}
              {[136, 144, 310, 318].map((fx) => (
                <line
                  key={fx}
                  x1={fx}
                  y1="100"
                  x2={fx}
                  y2="168"
                  stroke="currentColor"
                  strokeWidth={1.25}
                  opacity={0.7}
                />
              ))}
              <line x1="132" y1="106" x2="156" y2="106" stroke="currentColor" strokeWidth={1.25} opacity={0.7} />
              <line x1="132" y1="162" x2="156" y2="162" stroke="currentColor" strokeWidth={1.25} opacity={0.7} />
              <line x1="304" y1="106" x2="322" y2="106" stroke="currentColor" strokeWidth={1.25} opacity={0.7} />
              <line x1="304" y1="162" x2="322" y2="162" stroke="currentColor" strokeWidth={1.25} opacity={0.7} />

              {/* LV bushings */}
              {[186, 230, 274].map((bx) => (
                <rect key={bx} x={bx - 5} y="76" width="10" height="16" fill="none" stroke="currentColor" strokeWidth={1.25} />
              ))}

              {/* 3 Animated Phase Pipes (R, Y, B) scaled dynamically with current */}
              {rawPhases.map((p, idx) => {
                const startX = 186 + idx * 44;
                const endX = 82 + idx * 18;
                const loadNorm = Math.min(1, p.adjusted / Math.max(1, ratedPhaseAmps * 1.25));
                const thickness = 1.4 + loadNorm * 4.2;
                const pipeColor = heatColorForTemp(75 + loadNorm * 65);
                return (
                  <g key={p.key}>
                    <path
                      d={`M ${startX} 76 L ${startX} 48 L ${endX} 48 L ${endX} 20`}
                      fill="none"
                      stroke={pipeColor}
                      strokeOpacity={0.32}
                      strokeWidth={thickness + 1.5}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                    <path
                      d={`M ${startX} 76 L ${startX} 48 L ${endX} 48 L ${endX} 20`}
                      fill="none"
                      stroke={pipeColor}
                      strokeWidth={Math.max(1.2, thickness * 0.7)}
                      strokeDasharray="6 6"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      className="phase-pipe-flow"
                    />
                    <text
                      x={endX}
                      y="13"
                      textAnchor="middle"
                      fill="currentColor"
                      fontSize="10"
                      fontFamily="'Geist Mono Variable', monospace"
                    >
                      {p.key}
                    </text>
                  </g>
                );
              })}

              {/* Internal Winding Core + Uncertainty Halo + Heat Glow */}
              <circle
                cx="230"
                cy="134"
                r={haloRadius}
                fill={liveHotColor}
                fillOpacity={heatVision ? 0.24 : 0.12}
                stroke={liveHotColor}
                strokeOpacity={0.42}
                strokeWidth={1}
                strokeDasharray={
                  detail.epistemic_state === "cannot_tell_probe_needed" && !probePlayed
                    ? "3 3"
                    : undefined
                }
              />
              <circle
                cx="230"
                cy="134"
                r={haloRadius * 0.62}
                fill={liveHotColor}
                fillOpacity={heatVision ? 0.38 : 0.22}
              />
              <rect
                x="202"
                y="112"
                width="56"
                height="44"
                rx="3"
                fill="none"
                stroke={liveHotColor}
                strokeWidth={1.5}
              />
              <circle cx="230" cy="134" r="6.5" fill={liveHotColor} />

              {/* Heat Vision Shift overlay callouts */}
              {heatVision && (
                <g fontFamily="'Geist Mono Variable', monospace" fontSize="11" fill="#EDEDEF">
                  <text x="230" y="106" textAnchor="middle">
                    {`Oil ${(activeSample?.inferred_top_oil_c ?? 85).toFixed(1)}°C`}
                  </text>
                  <text x="230" y="168" textAnchor="middle">
                    {`Amb ${(activeSample?.ambient_c ?? 35).toFixed(1)}°C`}
                  </text>
                </g>
              )}
            </svg>
          </div>

          {/* TRY IT Phase-Transfer Handle (sub-16ms strictly from /grid/{id}, snaps on release) */}
          <div className="pt-3 hairline-t flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2 shrink-0">
              <span className="text-12 font-medium text-ink-primary">TRY IT</span>
              <span className="mono-num text-12 text-heat-amber">
                {`${Math.round(rebalanceAmps)} A shifted`}
              </span>
            </div>

            <div
              ref={trackRef}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                setDragging(true);
                updateDragFromClientX(e.clientX, false);
              }}
              onPointerMove={(e) => {
                if (!dragging) return;
                updateDragFromClientX(e.clientX, false);
              }}
              onPointerUp={(e) => {
                if (!dragging) return;
                setDragging(false);
                updateDragFromClientX(e.clientX, true);
              }}
              onPointerCancel={(e) => {
                if (!dragging) return;
                setDragging(false);
                updateDragFromClientX(e.clientX, true);
              }}
              className="relative flex-1 h-7 flex items-center cursor-ew-resize select-none touch-none"
              role="slider"
              aria-label="Phase transfer amps"
              aria-valuemin={0}
              aria-valuemax={maxAmps}
              aria-valuenow={Math.round(rebalanceAmps)}
            >
              <div className="w-full h-1.5 rounded-full bg-bg2 hairline overflow-hidden">
                <div
                  className="h-full"
                  style={{
                    width: `${(rebalanceAmps / Math.max(1, maxAmps)) * 100}%`,
                    backgroundColor: liveHotColor,
                  }}
                />
              </div>
              {gridPoints.map((pt) => (
                <span
                  key={pt.magnitude}
                  className="pointer-events-none absolute top-1/2 -translate-y-1/2 w-1 h-2 bg-ink-tertiary opacity-50"
                  style={{ left: `${(pt.magnitude / Math.max(1, maxAmps)) * 100}%` }}
                />
              ))}
              <div
                className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-6 h-5 rounded-sm6 bg-bg0 border border-ink-primary flex items-center justify-center"
                style={{ left: `${(rebalanceAmps / Math.max(1, maxAmps)) * 100}%` }}
              >
                <GripHorizontal strokeWidth={1.5} className="w-3.5 h-3.5 text-ink-primary" />
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <span className="mono-num px-2 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary">
                {`SC · ₹${formatCurrencyInr(rebalanceCostInr)}`}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom: 24h Window SVG Hot-Spot Curve + Band + Shared Crosshair */}
      <div className="rounded-lg10 bg-bg1 hairline p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div className="flex items-center gap-2.5">
            <span className="text-13 font-medium text-ink-primary whitespace-nowrap">Internal temp history</span>
            <span className="mono-num text-12 text-ink-tertiary whitespace-nowrap">{`${totalWindowHours}h window`}</span>
          </div>
          <div className="mono-num flex flex-wrap items-center gap-3 text-12 whitespace-nowrap">
            <span className="text-ink-secondary">{formattedTime}</span>
            <span style={{ color: liveHotColor }}>
              {`${(activePoint?.mean ?? 0).toFixed(1)} °C`}
            </span>
            <span className="text-ink-secondary" title="90% conformal interval (CI90)">
              {`${UI_TERMS.likelyTempRange} ${(activePoint?.lo ?? 0).toFixed(0)}–${(activePoint?.hi ?? 0).toFixed(0)}`}
            </span>
          </div>
        </div>

        <svg
          viewBox={`0 0 ${chartW} ${chartH}`}
          className="w-full h-[168px] cursor-crosshair select-none"
          onPointerMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const svgX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * chartW;
            const idx = Math.round(xScale.invert(svgX));
            setCrosshairIdx(Math.max(0, Math.min(adjustedSeries.length - 1, idx)));
          }}
          onPointerLeave={() => setCrosshairIdx(null)}
        >
          {/* Horizontal gridlines */}
          {yScale.ticks(4).map((t) => (
            <g key={t}>
              <line
                x1={padL}
                x2={chartW - padR}
                y1={yScale(t)}
                y2={yScale(t)}
                stroke="var(--border)"
                strokeWidth={1}
              />
              <text
                x={padL - 6}
                y={yScale(t) + 3}
                textAnchor="end"
                fill="var(--text-tertiary)"
                fontSize="10"
                fontFamily="'Geist Mono Variable', monospace"
              >
                {t}
              </text>
            </g>
          ))}

          {/* Uncertainty band */}
          {ciBandPath && <path d={ciBandPath} fill={liveHotColor} fillOpacity={0.14} />}

          {/* Ambient dashed line (prominent on Shift Heat Vision) */}
          {ambientLinePath && (
            <path
              d={ambientLinePath}
              fill="none"
              stroke="var(--text-tertiary)"
              strokeWidth={1}
              strokeDasharray="3 3"
              strokeOpacity={heatVision ? 0.9 : 0.45}
            />
          )}

          {/* Main inferred hot-spot line */}
          {hotspotLinePath && (
            <path
              d={hotspotLinePath}
              fill="none"
              stroke={liveHotColor}
              strokeWidth={1.75}
            />
          )}

          {/* Shared vertical crosshair linked to Phase Bars */}
          <line
            x1={crossX}
            x2={crossX}
            y1={padT}
            y2={chartH - padB}
            stroke="var(--text-secondary)"
            strokeWidth={1}
            strokeDasharray="2 2"
          />
          <circle cx={crossX} cy={crossY} r="3.5" fill={liveHotColor} stroke="var(--bg0)" strokeWidth={1.5} />
        </svg>
      </div>
    </div>
  );
}
