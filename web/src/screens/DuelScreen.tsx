import { scaleLinear } from "d3-scale";
import { curveMonotoneX, line } from "d3-shape";
import { Download, Flame, Play, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
import { postRollout } from "@/lib/api";
import { formatCurrencyInr, HEAT_AMBER, HEAT_VERMILION, SAFE_TEAL } from "@/lib/heatColor";
import { ACTION_LABELS, formatActionLabel, SCENARIO_LABELS } from "@/lib/labels";
import { useAppStore } from "@/store/useAppStore";
import type { DataSourceMode, RolloutResponse } from "@/types/api";

interface DuelScreenProps {
  onModeUpdate: (mode: DataSourceMode) => void;
}

const SCENARIO_PILLS: ReadonlyArray<{ dtId: string; label: string }> = [
  { dtId: "DT-SCEN-SHAP", label: SCENARIO_LABELS.shap_trap },
  { dtId: "DT-SCEN-BENIGN", label: SCENARIO_LABELS.benign_spike },
  { dtId: "DT-SCEN-COOLING", label: SCENARIO_LABELS.cooling_degraded },
];

const USER_ACTIONS: ReadonlyArray<{ id: string; label: string }> = [
  { id: "phase_rebalance", label: ACTION_LABELS.phase_rebalance },
  { id: "load_transfer", label: ACTION_LABELS.load_transfer },
  { id: "emergency_derate", label: ACTION_LABELS.emergency_derate },
  { id: "cooling_service", label: ACTION_LABELS.cooling_service },
  { id: "no_action", label: ACTION_LABELS.no_action },
];

const DISCRETE_STEPS = [0, 0.25, 0.5, 0.75, 1.0];
const BURN_THRESHOLD_C = 120;

export function DuelScreen({ onModeUpdate }: DuelScreenProps) {
  const revealedSignal = useAppStore((s) => s.revealed);
  const theme = useAppStore((s) => s.theme);

  const [scenarioDt, setScenarioDt] = useState("DT-SCEN-SHAP");
  const [userAction, setUserAction] = useState("phase_rebalance");
  const [magnitude, setMagnitude] = useState(0.5);
  const [dragging, setDragging] = useState(false);
  const trackRef = useRef<HTMLDivElement | null>(null);

  const [rollout, setRollout] = useState<RolloutResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [revealedCount, setRevealedCount] = useState(0);
  const [replayDone, setReplayDone] = useState(false);
  const [streak, setStreak] = useState<number>(() => {
    if (typeof window === "undefined") return 0;
    const saved = Number(window.localStorage.getItem("hotspot-duel-streak") || "0");
    return Number.isFinite(saved) ? saved : 0;
  });

  const runReveal = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    setReplayDone(false);
    setRevealedCount(0);
    try {
      const { data, mode } = await postRollout({
        dt_id: scenarioDt,
        action: userAction,
        magnitude,
        seed: 42,
      });
      setRollout(data);
      onModeUpdate(mode);
      setLoading(false);
    } catch {
      setErrorMsg("Could not simulate rollout");
      setLoading(false);
    }
  }, [scenarioDt, userAction, magnitude, onModeUpdate]);

  // Allow global 'R' shortcut when mounted on /app/duel
  const prevRevealedRef = useRef(revealedSignal);
  useEffect(() => {
    if (prevRevealedRef.current !== revealedSignal) {
      prevRevealedRef.current = revealedSignal;
      runReveal();
    }
  }, [revealedSignal, runReveal]);

  // Animate 30-day replay smoothly over ~6 seconds (instant under prefers-reduced-motion)
  useEffect(() => {
    if (!rollout) return;
    const total = rollout.dates.length;
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      setRevealedCount(total);
      setReplayDone(true);
      return;
    }

    let rafId = 0;
    const startMs = performance.now();
    const durationMs = 5800;

    const tick = (now: number) => {
      const progress = Math.min(1, (now - startMs) / durationMs);
      const count = Math.max(2, Math.round(progress * total));
      setRevealedCount(count);
      if (progress < 1) {
        rafId = window.requestAnimationFrame(tick);
      } else {
        setReplayDone(true);
        const beatShap =
          rollout.you.failure_risk_reduction >= rollout.shap_advice.failure_risk_reduction &&
          rollout.you.cost_inr <= rollout.shap_advice.cost_inr;
        const nextStreak = beatShap ? streak + 1 : 0;
        setStreak(nextStreak);
        if (typeof window !== "undefined") {
          window.localStorage.setItem("hotspot-duel-streak", String(nextStreak));
        }
      }
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rollout]);

  const updateDrag = (clientX: number, snap: boolean) => {
    const el = trackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const raw = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    if (!snap) {
      setMagnitude(raw);
      return;
    }
    let best = DISCRETE_STEPS[0];
    let bestDiff = Math.abs(raw - best);
    for (const st of DISCRETE_STEPS) {
      const diff = Math.abs(raw - st);
      if (diff < bestDiff) {
        bestDiff = diff;
        best = st;
      }
    }
    setMagnitude(best);
  };

  const chartW = 780;
  const chartH = 260;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;

  const { youPath, shapPath, hotPath, xScale, yScale } = useMemo(() => {
    const len = rollout?.dates.length ?? 30;
    const allVals = rollout
      ? [
          ...rollout.you.curve_30d_hotspot_c,
          ...rollout.shap_advice.curve_30d_hotspot_c,
          ...rollout.hotspot.curve_30d_hotspot_c,
        ]
      : [60, 145];
    const minY = Math.min(45, ...allVals) - 4;
    const maxY = Math.max(130, ...allVals) + 6;
    const xs = scaleLinear().domain([0, Math.max(1, len - 1)]).range([padL, chartW - padR]);
    const ys = scaleLinear().domain([minY, maxY]).range([chartH - padB, padT]);

    const build = (arr: number[] | undefined) => {
      if (!arr || revealedCount <= 0) return "";
      const slice = arr.slice(0, revealedCount);
      const gen = line<number>()
        .x((_d, i) => xs(i))
        .y((d) => ys(d))
        .curve(curveMonotoneX);
      return gen(slice) ?? "";
    };

    return {
      youPath: build(rollout?.you.curve_30d_hotspot_c),
      shapPath: build(rollout?.shap_advice.curve_30d_hotspot_c),
      hotPath: build(rollout?.hotspot.curve_30d_hotspot_c),
      xScale: xs,
      yScale: ys,
    };
  }, [rollout, revealedCount]);

  const exportScorecardPng = () => {
    if (!rollout) return;
    const canvas = document.createElement("canvas");
    canvas.width = 960;
    canvas.height = 420;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const bg = theme === "dark" ? "#0B0B0C" : "#F6F4EF";
    const card = theme === "dark" ? "#111113" : "#EFECE5";
    const ink = theme === "dark" ? "#EDEDEF" : "#141416";
    const sub = theme === "dark" ? "#8B8B94" : "#575760";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.strokeRect(20, 20, 920, 380);

    ctx.fillStyle = ink;
    ctx.font = "600 28px 'Geist Variable', sans-serif";
    ctx.fillText(`HOTSPOT · THE DUEL (${rollout.dt_id})`, 48, 72);
    ctx.fillStyle = sub;
    ctx.font = "14px 'Geist Mono Variable', monospace";
    ctx.fillText("Simulated 30-day comparison", 48, 98);

    const arms = [
      { title: "YOU", arm: rollout.you, accent: HEAT_AMBER, x: 48 },
      { title: "SHAP ADVICE", arm: rollout.shap_advice, accent: HEAT_VERMILION, x: 344 },
      { title: "HOTSPOT", arm: rollout.hotspot, accent: SAFE_TEAL, x: 640 },
    ];
    for (const item of arms) {
      ctx.fillStyle = card;
      ctx.fillRect(item.x, 128, 272, 240);
      ctx.strokeStyle = item.accent;
      ctx.strokeRect(item.x, 128, 272, 240);

      ctx.fillStyle = item.accent;
      ctx.font = "600 16px 'Geist Mono Variable', monospace";
      ctx.fillText(item.title, item.x + 20, 162);

      ctx.fillStyle = ink;
      ctx.font = "500 18px 'Geist Mono Variable', monospace";
      ctx.fillText(formatActionLabel(item.arm.action), item.x + 20, 198);
      ctx.fillText(
        `Peak ${item.arm.peak_hotspot_c.toFixed(1)} C`,
        item.x + 20,
        240,
      );
      ctx.fillText(
        `Saved ${(item.arm.failure_risk_reduction * 100).toFixed(2)}% risk`,
        item.x + 20,
        276,
      );
      ctx.fillText(
        `Cost Rs ${Math.round(item.arm.cost_inr).toLocaleString("en-IN")}`,
        item.x + 20,
        312,
      );
    }

    const link = document.createElement("a");
    link.download = `hotspot-duel-${rollout.dt_id.toLowerCase()}.png`;
    link.href = canvas.toDataURL("image/png");
    link.click();
  };

  if (loading && !rollout) {
    return <RouteSkeleton label="Simulating 30-day outcome" />;
  }

  if (errorMsg) {
    return <ErrorState message={errorMsg} onRetry={runReveal} />;
  }

  return (
    <div className="max-w-[1040px] mx-auto p-6 space-y-5">
      {/* Header + Streak */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-20 font-medium text-ink-primary">The Duel</div>
          <div className="text-12 text-ink-tertiary">Pick a fix, then run preview</div>
        </div>
        <div className="flex items-center gap-2">
          <div className="h-8 px-3 rounded-sm6 bg-bg1 hairline inline-flex items-center gap-2 text-12">
            <Flame strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
            <span className="text-ink-secondary">Streak</span>
            <span className="mono-num text-ink-primary">{streak}</span>
          </div>
          <span className="mono-num h-8 px-2.5 rounded-sm6 bg-bg1 hairline inline-flex items-center text-12 text-ink-secondary">
            M · Simulator
          </span>
        </div>
      </div>

      {/* Curated Scenario Pills + User Controls */}
      <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            {SCENARIO_PILLS.map((p) => {
              const active = scenarioDt === p.dtId;
              return (
                <button
                  key={p.dtId}
                  type="button"
                  onClick={() => {
                    setScenarioDt(p.dtId);
                    setRollout(null);
                    setReplayDone(false);
                  }}
                  className={`h-8 px-3 rounded-sm6 text-13 transition-colors ${
                    active
                      ? "bg-bg2 border border-ink-primary text-ink-primary"
                      : "bg-bg0 hairline text-ink-secondary hover:text-ink-primary"
                  }`}
                >
                  {p.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={runReveal}
            className="h-9 px-4 rounded-sm6 bg-bg2 border border-ink-primary inline-flex items-center gap-2 text-13 font-medium text-ink-primary hover:bg-bg0 transition-colors"
          >
            {rollout ? (
              <RotateCcw strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
            ) : (
              <Play strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
            )}
            <span>{rollout ? "Replay (R)" : "Reveal (R)"}</span>
          </button>
        </div>

        {/* User Fix Picker + Discrete Drag Handle */}
        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center pt-3 hairline-t">
          <div className="md:col-span-7 flex flex-wrap gap-1.5">
            {USER_ACTIONS.map((a) => {
              const active = userAction === a.id;
              return (
                <button
                  key={a.id}
                  type="button"
                  onClick={() => setUserAction(a.id)}
                  className={`h-7 px-2.5 rounded-sm6 text-12 transition-colors ${
                    active
                      ? "bg-bg2 border border-ink-primary text-ink-primary"
                      : "bg-bg0 hairline text-ink-secondary hover:text-ink-primary"
                  }`}
                >
                  {a.label}
                </button>
              );
            })}
          </div>

          <div className="md:col-span-5 flex items-center gap-3">
            <span className="text-12 text-ink-secondary shrink-0">Magnitude</span>
            <div
              ref={trackRef}
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                setDragging(true);
                updateDrag(e.clientX, false);
              }}
              onPointerMove={(e) => dragging && updateDrag(e.clientX, false)}
              onPointerUp={(e) => {
                if (!dragging) return;
                setDragging(false);
                updateDrag(e.clientX, true);
              }}
              onPointerCancel={(e) => {
                if (!dragging) return;
                setDragging(false);
                updateDrag(e.clientX, true);
              }}
              className="relative flex-1 h-7 flex items-center cursor-ew-resize select-none touch-none"
              role="slider"
              aria-label="Intervention magnitude"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(magnitude * 100)}
            >
              <div className="w-full h-1.5 rounded-full bg-bg2 hairline overflow-hidden">
                <div
                  className="h-full"
                  style={{ width: `${magnitude * 100}%`, backgroundColor: HEAT_AMBER }}
                />
              </div>
              <div
                className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-4 h-4 rounded-sm6 bg-bg0 border border-ink-primary"
                style={{ left: `${magnitude * 100}%` }}
              />
            </div>
            <span className="mono-num text-12 text-ink-primary w-10 text-right">
              {`${Math.round(magnitude * 100)}%`}
            </span>
          </div>
        </div>
      </div>

      {/* 3-Curve SVG Replay Chart */}
      {!rollout ? (
        <div className="h-[260px] rounded-lg10 bg-bg1 hairline flex items-center justify-center text-13 text-ink-tertiary">
          Select fix and press Reveal
        </div>
      ) : (
        <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-12">
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: HEAT_AMBER }} />
                <span>You</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: HEAT_VERMILION }} />
                <span>SHAP</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: SAFE_TEAL }} />
                <span>Hotspot</span>
              </span>
            </div>
            <span className="mono-num text-ink-tertiary">
              {`Day ${revealedCount} / ${rollout.dates.length}`}
            </span>
          </div>

          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-[240px]">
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

            {/* Bubble-onset critical thermal line */}
            <line
              x1={padL}
              x2={chartW - padR}
              y1={yScale(BURN_THRESHOLD_C)}
              y2={yScale(BURN_THRESHOLD_C)}
              stroke={HEAT_VERMILION}
              strokeOpacity={0.35}
              strokeDasharray="3 3"
              strokeWidth={1}
            />

            {shapPath && (
              <path d={shapPath} fill="none" stroke={HEAT_VERMILION} strokeWidth={1.5} strokeOpacity={0.85} />
            )}
            {youPath && <path d={youPath} fill="none" stroke={HEAT_AMBER} strokeWidth={1.75} />}
            {hotPath && <path d={hotPath} fill="none" stroke={SAFE_TEAL} strokeWidth={2} />}

            {/* Burn marks where peak exceeds bubble threshold */}
            {[
              { vals: rollout.shap_advice.curve_30d_hotspot_c, color: HEAT_VERMILION },
              { vals: rollout.you.curve_30d_hotspot_c, color: HEAT_AMBER },
              { vals: rollout.hotspot.curve_30d_hotspot_c, color: SAFE_TEAL },
            ].map((arm, aIdx) =>
              arm.vals.slice(0, revealedCount).map((val, dIdx) =>
                val >= BURN_THRESHOLD_C ? (
                  <g
                    key={`${aIdx}-${dIdx}`}
                    transform={`translate(${xScale(dIdx)}, ${yScale(val)})`}
                  >
                    <circle r="3" fill={HEAT_VERMILION} fillOpacity={0.35} stroke={arm.color} strokeWidth={1} />
                  </g>
                ) : null,
              ),
            )}
          </svg>
        </div>
      )}

      {/* Ending Crisp Score Card + One-Tap Canvas PNG Share */}
      {rollout && replayDone && (
        <div className="space-y-3">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {[
              { title: "You", arm: rollout.you, accent: HEAT_AMBER },
              { title: "SHAP advice", arm: rollout.shap_advice, accent: HEAT_VERMILION },
              { title: "Hotspot", arm: rollout.hotspot, accent: SAFE_TEAL },
            ].map((card) => (
              <div
                key={card.title}
                className="rounded-lg10 bg-bg1 hairline p-4 space-y-2"
                style={{ borderColor: card.title === "Hotspot" ? SAFE_TEAL : undefined }}
              >
                <div className="flex items-center justify-between">
                  <span className="text-13 font-medium" style={{ color: card.accent }}>
                    {card.title}
                  </span>
                  <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary">
                    M
                  </span>
                </div>
                <div className="text-12 text-ink-secondary" title={card.arm.action}>
                  {formatActionLabel(card.arm.action)}
                </div>
                <div className="flex items-baseline justify-between pt-2 hairline-t">
                  <div>
                    <div className="text-12 text-ink-tertiary">Risk avoided</div>
                    <div className="mono-num text-20 font-medium text-ink-primary">
                      {`${(card.arm.failure_risk_reduction * 100).toFixed(2)}%`}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-12 text-ink-tertiary">Spent</div>
                    <div className="mono-num text-20 font-medium text-ink-primary">
                      {`₹${formatCurrencyInr(card.arm.cost_inr)}`}
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="flex justify-end">
            <button
              type="button"
              onClick={exportScorecardPng}
              className="h-8 px-3 rounded-sm6 bg-bg1 hairline inline-flex items-center gap-2 text-12 text-ink-primary hover:bg-bg2 transition-colors"
            >
              <Download strokeWidth={1.5} className="w-3.5 h-3.5" />
              <span>Export PNG</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
