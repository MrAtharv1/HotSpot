import { ArrowRight, X } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useMemo, useRef, useState } from "react";
import { heatColorForTemp, HEAT_AMBER, HEAT_VERMILION, SAFE_TEAL, formatCurrencyInr } from "@/lib/heatColor";
import { rankCrewQueue } from "@/lib/queue";
import { useAppStore } from "@/store/useAppStore";
import type { FleetSnapshot, FleetTransformer } from "@/types/api";

interface TonightScreenProps {
  fleet: FleetSnapshot;
}

interface PositionedNode {
  row: FleetTransformer;
  lane: number;
  colFrac: number;
  ny: number;
}

const LANE_COUNT = 8;
const LEFT_GUTTER_PX = 58;
const RIGHT_PAD_PX = 14;

function getDotXY(node: PositionedNode, width: number, height: number): { x: number; y: number } {
  const usableW = Math.max(40, width - LEFT_GUTTER_PX - RIGHT_PAD_PX);
  return {
    x: LEFT_GUTTER_PX + node.colFrac * usableW,
    y: node.ny * height,
  };
}

export function TonightScreen({ fleet }: TonightScreenProps) {
  const navigate = useAppStore((s) => s.navigate);
  const heatVision = useAppStore((s) => s.heatVision);
  const queueOpen = useAppStore((s) => s.queueOpen);
  const setQueueOpen = useAppStore((s) => s.setQueueOpen);
  const queueCursor = useAppStore((s) => s.queueCursor);
  const setQueueCursor = useAppStore((s) => s.setQueueCursor);
  const theme = useAppStore((s) => s.theme);
  const agentHighlightDtIds = useAppStore((s) => s.agentHighlightDtIds);
  const agentQueueOverride = useAppStore((s) => s.agentQueueOverride);
  const agentQueueSummary = useAppStore((s) => s.agentQueueSummary);
  const clearAgentPlanOverrides = useAppStore((s) => s.clearAgentPlanOverrides);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [canvasSize, setCanvasSize] = useState({ width: 960, height: 560 });
  const [hoverInfo, setHoverInfo] = useState<{
    row: FleetTransformer;
    px: number;
    py: number;
  } | null>(null);

  const [showGhost, setShowGhost] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    return window.sessionStorage.getItem("hotspot-ghost-seen") !== "1";
  });

  const rankedQueue = useMemo(
    () => rankCrewQueue(fleet.transformers),
    [fleet.transformers],
  );
  const needsCrew = rankedQueue;

  // Arrange ~200 units calmly in horizontal feeder lanes
  const nodes = useMemo<PositionedNode[]>(() => {
    const sorted = [...fleet.transformers].sort((a, b) => a.dt_id.localeCompare(b.dt_id));
    const perLane = Math.max(1, Math.ceil(sorted.length / LANE_COUNT));
    return sorted.map((row, idx) => {
      const lane = Math.floor(idx / perLane);
      const col = idx % perLane;
      const laneSpan = Math.max(1, perLane - 1);
      const colFrac = perLane <= 1 ? 0.5 : col / laneSpan;
      const ny = 0.24 + (lane / Math.max(1, LANE_COUNT - 1)) * 0.68;
      return { row, lane, colFrac, ny };
    });
  }, [fleet.transformers]);

  const hottestNode = useMemo(() => {
    if (nodes.length === 0) return null;
    return nodes.reduce((best, cur) =>
      cur.row.inferred_hotspot_c > best.row.inferred_hotspot_c ? cur : best,
    );
  }, [nodes]);
  const hottestPos = hottestNode
    ? getDotXY(hottestNode, canvasSize.width, canvasSize.height)
    : null;

  // Dismiss ghost coach on completion or first interaction
  useEffect(() => {
    if (!showGhost) return;
    const timer = window.setTimeout(() => {
      window.sessionStorage.setItem("hotspot-ghost-seen", "1");
      setShowGhost(false);
    }, 3600);
    return () => window.clearTimeout(timer);
  }, [showGhost]);

  // Observe container resize cleanly
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => {
      setCanvasSize({
        width: Math.max(320, el.clientWidth),
        height: Math.max(360, el.clientHeight),
      });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [queueOpen]);

  // Calm field Canvas renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let rafId = 0;

    const renderFrame = (timeMs: number) => {
      const dpr = window.devicePixelRatio || 1;
      const { width, height } = canvasSize;
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const lineInk = theme === "dark" ? "rgba(255,255,255,0.06)" : "rgba(11,11,12,0.08)";
      const labelInk = theme === "dark" ? "rgba(139,139,148,0.55)" : "rgba(87,87,96,0.65)";
      const primaryInk = theme === "dark" ? "#EDEDEF" : "#141416";

      // Draw calm horizontal feeder rails
      ctx.font = "12px 'Geist Mono Variable', monospace";
      for (let lane = 0; lane < LANE_COUNT; lane += 1) {
        const y = (0.24 + (lane / Math.max(1, LANE_COUNT - 1)) * 0.68) * height;
        ctx.strokeStyle = lineInk;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(52, y);
        ctx.lineTo(width * 0.96, y);
        ctx.stroke();

        ctx.fillStyle = labelInk;
        ctx.fillText(`F-${String(lane + 1).padStart(2, "0")}`, 14, y + 4);
      }

      // Draw transformer field dots
      for (let i = 0; i < nodes.length; i += 1) {
        const node = nodes[i];
        const { x, y } = getDotXY(node, width, height);
        const t = node.row;

        const isUncertain = t.epistemic_state === "cannot_tell_probe_needed";
        const isHighRisk = t.risk_status === "high_risk" || t.inferred_hotspot_c >= 120;
        const ciWidth = Math.max(4, t.hotspot_ci90_high_c - t.hotspot_ci90_low_c);
        const ringThickness = Math.min(4.2, Math.max(1, ciWidth / 7));

        const baseRadius = isHighRisk ? 5.2 : isUncertain ? 4.8 : 3.8;
        const pulseRate = isHighRisk ? 0.0028 : isUncertain ? 0.0022 : 0.001;
        const pulseAmp = reducedMotion ? 0 : isHighRisk ? 1.1 : 0.35;
        const phase = i * 0.37;
        const pulse = (Math.sin(timeMs * pulseRate + phase) + 1) * 0.5;
        const r = baseRadius + pulse * pulseAmp * 0.5;

        const color = isUncertain ? HEAT_AMBER : heatColorForTemp(t.inferred_hotspot_c);

        // Outer uncertainty halo ring (color-blind readable thickness)
        ctx.save();
        ctx.beginPath();
        if (isUncertain) ctx.setLineDash([2.5, 2.5]);
        ctx.arc(x, y, r + ringThickness + 1.2, 0, Math.PI * 2);
        ctx.strokeStyle = color;
        ctx.globalAlpha = isHighRisk || isUncertain ? 0.58 : 0.25;
        ctx.lineWidth = ringThickness;
        ctx.stroke();
        ctx.restore();

        // Core thermal dot fill
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();

        // Highlight hovered, active queue item, or Cmd+K agent-matched units
        const activeQueueDt = queueOpen ? rankedQueue[queueCursor]?.row.dt_id : null;
        const isAgentHighlighted = agentHighlightDtIds.includes(t.dt_id);
        if (hoverInfo?.row.dt_id === t.dt_id || activeQueueDt === t.dt_id || isAgentHighlighted) {
          ctx.beginPath();
          ctx.arc(x, y, r + ringThickness + 4.5, 0, Math.PI * 2);
          ctx.strokeStyle = isAgentHighlighted ? SAFE_TEAL : primaryInk;
          ctx.lineWidth = isAgentHighlighted ? 1.5 : 1;
          ctx.stroke();
        }

        // Shift held -> Heat Vision numeric temperature callouts directly on elevated dots
        if (heatVision && (isHighRisk || isUncertain || t.inferred_hotspot_c >= 105)) {
          ctx.fillStyle = primaryInk;
          ctx.font = "12px 'Geist Mono Variable', monospace";
          ctx.fillText(`${Math.round(t.inferred_hotspot_c)}°`, x + r + 5, y + 3);
        }
      }

      if (!reducedMotion) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    renderFrame(performance.now());
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [canvasSize, nodes, heatVision, hoverInfo, queueOpen, queueCursor, rankedQueue, theme]);

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let best: PositionedNode | null = null;
    let bestDist = 14;
    for (const node of nodes) {
      const pos = getDotXY(node, canvasSize.width, canvasSize.height);
      const dx = pos.x - mx;
      const dy = pos.y - my;
      const d = Math.hypot(dx, dy);
      if (d < bestDist) {
        bestDist = d;
        best = node;
      }
    }
    if (best) {
      const pos = getDotXY(best, canvasSize.width, canvasSize.height);
      setHoverInfo({
        row: best.row,
        px: pos.x,
        py: pos.y,
      });
    } else {
      setHoverInfo(null);
    }
  };

  const handleCanvasClick = () => {
    if (showGhost) {
      window.sessionStorage.setItem("hotspot-ghost-seen", "1");
      setShowGhost(false);
    }
    if (hoverInfo) {
      navigate(`/app/transformer/${encodeURIComponent(hoverInfo.row.dt_id)}`);
    }
  };

  return (
    <div className="h-full w-full flex overflow-hidden">
      {/* Main Fleet Field */}
      <div ref={wrapRef} className="relative flex-1 min-w-0 h-full overflow-hidden">
        {/* Top-left Hero Metric + Primary CTA */}
        <div className="pointer-events-none absolute left-6 top-5 z-10 flex items-end gap-5">
          <div>
            <div className="mono-num text-64 font-medium text-ink-primary">
              {needsCrew.length}
            </div>
            <div className="text-13 text-ink-secondary">Need crew tonight</div>
          </div>

          <button
            type="button"
            onClick={() => setQueueOpen(!queueOpen)}
            className="pointer-events-auto mb-1 h-9 px-3.5 rounded-sm6 bg-bg1 hairline flex items-center gap-2 text-13 font-medium text-ink-primary hover:bg-bg2 transition-colors"
          >
            <span>Fix tonight</span>
            <ArrowRight strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
          </button>
        </div>

        {/* Bottom Legend Bar (minimalist, single chromatic scale) */}
        <div className="pointer-events-none absolute left-6 bottom-4 z-10 flex items-center gap-4 text-12 text-ink-tertiary">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: SAFE_TEAL }} />
            <span>Safe</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: HEAT_AMBER }} />
            <span>Uncertain</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: HEAT_VERMILION }} />
            <span>Hot risk</span>
          </span>
          <span className="text-ink-tertiary">Ring = uncertainty</span>
        </div>

        <canvas
          ref={canvasRef}
          onPointerMove={handlePointerMove}
          onPointerLeave={() => setHoverInfo(null)}
          onClick={handleCanvasClick}
          className={`w-full h-full block ${hoverInfo ? "cursor-pointer" : "cursor-default"}`}
        />

        {/* Floating Coordinate Tooltip */}
        {hoverInfo && (
          <div
            className="pointer-events-none absolute z-20 rounded-sm6 bg-bg2 hairline px-2.5 py-2 text-12 text-ink-primary"
            style={{
              left: Math.min(canvasSize.width - 195, Math.max(12, hoverInfo.px + 12)),
              top: Math.max(12, hoverInfo.py - 56),
            }}
          >
            <div className="flex items-center justify-between gap-3 mb-1">
              <span className="mono-num font-medium">{hoverInfo.row.dt_id}</span>
              <span
                className="mono-num"
                style={{ color: heatColorForTemp(hoverInfo.row.inferred_hotspot_c) }}
              >
                {`${hoverInfo.row.inferred_hotspot_c.toFixed(1)} °C`}
              </span>
            </div>
            <div className="mono-num text-ink-secondary">
              {`Range ${hoverInfo.row.hotspot_ci90_low_c.toFixed(0)}–${hoverInfo.row.hotspot_ci90_high_c.toFixed(0)} °C`}
            </div>
          </div>
        )}

        {/* First-Run Ghost Cursor Coach (zero modal, travels once & fades) */}
        {showGhost && hottestPos && (
          <motion.div
            initial={{
              opacity: 0,
              x: Math.max(LEFT_GUTTER_PX, canvasSize.width * 0.18),
              y: canvasSize.height * 0.22,
            }}
            animate={{
              opacity: [0, 0.9, 0.9, 0],
              x: hottestPos.x,
              y: hottestPos.y,
            }}
            transition={{
              duration: 3.1,
              ease: [0.2, 0, 0, 1],
              times: [0, 0.15, 0.78, 1],
            }}
            className="pointer-events-none absolute left-0 top-0 z-20 -translate-x-1 -translate-y-1"
          >
            <div className="w-5 h-5 rounded-full border border-ink-primary bg-bg2 flex items-center justify-center">
              <div className="w-1.5 h-1.5 rounded-full bg-heat-vermilion" />
            </div>
          </motion.div>
        )}
      </div>

      {/* Right Queue Drawer (Ranked by INR saved / crew-h) */}
      {queueOpen && (
        <aside className="absolute right-0 top-0 bottom-0 lg:static z-30 w-full max-w-[360px] shrink-0 h-full bg-bg1 hairline-l flex flex-col">
          <div className="px-4 py-3 hairline-b flex items-center justify-between">
            <div>
              <div className="text-15 font-medium text-ink-primary">
                {agentQueueOverride ? "Agent crew plan" : "Crew dispatch queue"}
              </div>
              <div className="text-12 text-ink-tertiary">
                {agentQueueSummary
                  ? `${agentQueueSummary.used_hours} / ${agentQueueSummary.budget_hours} crew-h · ${agentQueueSummary.selected_count} jobs`
                  : "Ranked by ₹ saved per crew-h"}
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              {agentQueueOverride && (
                <button
                  type="button"
                  onClick={() => clearAgentPlanOverrides()}
                  className="px-2 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-heat-amber hover:text-ink-primary"
                >
                  Reset plan
                </button>
              )}
              <button
                type="button"
                onClick={() => setQueueOpen(false)}
                className="p-1 rounded-sm6 text-ink-secondary hover:bg-bg2"
                aria-label="Close queue"
              >
                <X strokeWidth={1.5} className="w-4 h-4" />
              </button>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
            {agentQueueOverride ? (
              agentQueueOverride.length === 0 ? (
                <div className="p-3 text-12 text-ink-tertiary">
                  No positive-value jobs fit inside this crew-hour constraint.
                </div>
              ) : (
                agentQueueOverride.map((item) => (
                  <button
                    key={item.dt_id}
                    type="button"
                    onClick={() => navigate(`/app/transformer/${encodeURIComponent(item.dt_id)}`)}
                    className="w-full text-left px-3 py-2.5 rounded-sm6 bg-bg1 hairline hover:bg-bg2 transition-colors"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="mono-num text-13 font-medium text-ink-primary">
                        {item.dt_id}
                      </span>
                      <span className="mono-num text-12 text-safe-teal">
                        {`${item.crew_hours}h · ₹${formatCurrencyInr(item.cost_inr)}`}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between gap-2 text-12 text-ink-secondary">
                      <span className="truncate">{`${item.feeder} · ${item.action_label}`}</span>
                      <span className="mono-num shrink-0">
                        {`₹${formatCurrencyInr(item.net_benefit_inr)} net`}
                      </span>
                    </div>
                  </button>
                ))
              )
            ) : (
              rankedQueue.map((item, idx) => {
              const selected = idx === queueCursor;
              const isCannotTell = item.row.epistemic_state === "cannot_tell_probe_needed";
              return (
                <button
                  key={item.row.dt_id}
                  type="button"
                  onMouseEnter={() => setQueueCursor(idx)}
                  onClick={() => navigate(`/app/transformer/${encodeURIComponent(item.row.dt_id)}`)}
                  className={`w-full text-left px-3 py-2.5 rounded-sm6 transition-colors ${
                    selected
                      ? "bg-bg2 border border-ink-primary"
                      : "bg-bg1 hairline hover:bg-bg2"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="mono-num text-13 font-medium text-ink-primary">
                      {item.row.dt_id}
                    </span>
                    <span
                      className="mono-num text-12"
                      style={{ color: heatColorForTemp(item.row.inferred_hotspot_c) }}
                    >
                      {`${item.row.inferred_hotspot_c.toFixed(1)} °C`}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between gap-2 text-12 text-ink-secondary">
                    <span className="truncate">
                      {isCannotTell
                        ? "Not sure yet · needs test"
                        : item.row.phase_imbalance_ratio >= 1.25
                          ? "Phase skew"
                          : "Thermal load"}
                    </span>
                    <span className="mono-num shrink-0">
                      {`₹${formatCurrencyInr(item.savedPerCrewHr)}/h`}
                    </span>
                  </div>
                </button>
              );
            })
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
