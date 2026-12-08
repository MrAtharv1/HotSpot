import * as Slider from "@radix-ui/react-slider";
import { scaleLinear } from "d3-scale";
import { area, curveMonotoneX, line } from "d3-shape";
import { Eye, EyeOff, Play } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Claim } from "@/components/Claim";
import { LadderPanel } from "@/components/LadderPanel";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
import { getLabRealKaggle, postPerturb } from "@/lib/api";
import {
  HEAT_AMBER,
  HEAT_VERMILION,
  heatColorForTemp,
  SAFE_TEAL,
} from "@/lib/heatColor";
import { UI_TERMS } from "@/lib/labels";
import { useAppStore } from "@/store/useAppStore";
import type {
  DataSourceMode,
  PerturbResponse,
  RealKaggleResponse,
  RealKaggleSeriesPoint,
} from "@/types/api";

interface LabScreenProps {
  onModeUpdate: (mode: DataSourceMode) => void;
}

type LabTabId = "perturb" | "real-kaggle";

const MODEL_CARD_ORDER: Array<{ key: string; label: string }> = [
  { key: "physics_plus_residual", label: "Physics+Residual" },
  { key: "physics_only", label: "Physics Only" },
  { key: "lightgbm_only", label: "LightGBM Only" },
  { key: "persistence", label: "Persistence" },
];

const IOT_TEXT = {
  overallHeading: "Overall error (RMSE)",
  shiftHeading: "Hot shift error",
  conformalLabel: UI_TERMS.likelyTempRange,
  heldOutWindow: "Held-out test window",
};

export function LabScreen({ onModeUpdate }: LabScreenProps) {
  const setCausalDrawerOpen = useAppStore((s) => s.setCausalDrawerOpen);
  const tariffPreset = useAppStore((s) => s.tariffPreset);
  const agentPerturbDraft = useAppStore((s) => s.agentPerturbDraft);

  const [tab, setTab] = useState<LabTabId>("perturb");

  // Tab 1: Perturb Simulator
  const [heatwaveDelta, setHeatwaveDelta] = useState(4.0);
  const [phaseSkewPct, setPhaseSkewPct] = useState(15);
  const [coolingMult, setCoolingMult] = useState(1.25);
  const [forceTimeout, setForceTimeout] = useState(false);

  const [result, setResult] = useState<PerturbResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!agentPerturbDraft) return;
    setTab("perturb");
    setHeatwaveDelta(agentPerturbDraft.heatwave_delta_c);
    setPhaseSkewPct(Math.round(agentPerturbDraft.phase_skew * 100));
    setCoolingMult(agentPerturbDraft.cooling_degrade_mult);
    setForceTimeout(false);
    void (async () => {
      setLoading(true);
      try {
        const { data, mode } = await postPerturb({
          dt_id: agentPerturbDraft.dt_id,
          heatwave_delta_c: agentPerturbDraft.heatwave_delta_c,
          phase_skew: agentPerturbDraft.phase_skew,
          cooling_degrade_mult: agentPerturbDraft.cooling_degrade_mult,
          timeout_s: 12.0,
          tariff_preset: agentPerturbDraft.tariff_preset,
        });
        setResult(data);
        onModeUpdate(mode);
      } catch {
        setErr("Perturbation request failed");
      } finally {
        setLoading(false);
      }
    })();
  }, [agentPerturbDraft, onModeUpdate]);

  // Tab 2: Real Indian IoT Unit
  const [kaggleData, setKaggleData] = useState<RealKaggleResponse | null>(null);
  const [kaggleLoading, setKaggleLoading] = useState(false);
  const [kaggleErr, setKaggleErr] = useState<string | null>(null);
  const [revealSensor, setRevealSensor] = useState(false);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const runPerturbation = useCallback(async () => {
    setLoading(true);
    setErr(null);
    setCausalDrawerOpen(false);
    try {
      const { data, mode } = await postPerturb({
        dt_id: "DT-SCEN-SHAP",
        heatwave_delta_c: heatwaveDelta,
        phase_skew: phaseSkewPct / 100,
        cooling_degrade_mult: coolingMult,
        timeout_s: forceTimeout ? 0.0 : 12.0,
        tariff_preset: tariffPreset,
      });
      setResult(data);
      onModeUpdate(mode);
      setLoading(false);
    } catch {
      setErr("Perturbation request failed");
      setLoading(false);
    }
  }, [heatwaveDelta, phaseSkewPct, coolingMult, forceTimeout, tariffPreset, onModeUpdate, setCausalDrawerOpen]);

  const loadRealKaggle = useCallback(async () => {
    setKaggleLoading(true);
    setKaggleErr(null);
    try {
      const { data, mode } = await getLabRealKaggle();
      setKaggleData(data);
      onModeUpdate(mode);
      setKaggleLoading(false);
    } catch {
      setKaggleErr("Real IoT telemetry could not be loaded");
      setKaggleLoading(false);
    }
  }, [onModeUpdate]);

  useEffect(() => {
    runPerturbation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tariffPreset]);

  useEffect(() => {
    if (tab === "real-kaggle" && !kaggleData && !kaggleLoading && !kaggleErr) {
      loadRealKaggle();
    }
  }, [tab, kaggleData, kaggleLoading, kaggleErr, loadRealKaggle]);

  // R key shortcut toggles masked oil reveal on the Real Indian IoT tab
  useEffect(() => {
    if (tab !== "real-kaggle") return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      if (e.key.toLowerCase() === "r") {
        e.preventDefault();
        setRevealSensor((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tab]);

  // Chart scales for live held-out Kaggle replay
  const series = kaggleData?.series ?? [];
  const chartW = 860;
  const chartH = 260;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 28;

  const { xScale, yScale, bandPath, hybPath, actualPath, lgbPath } = useMemo(() => {
    const emptyX = scaleLinear().domain([0, 1]).range([padL, chartW - padR]);
    const emptyY = scaleLinear().domain([20, 80]).range([chartH - padB, padT]);
    if (series.length === 0) {
      return { xScale: emptyX, yScale: emptyY, bandPath: "", hybPath: "", actualPath: "", lgbPath: "" };
    }
    const vals: number[] = [];
    for (const s of series) {
      vals.push(s.ci90_lo_c, s.ci90_hi_c, s.predicted_oil_c);
      if (revealSensor) {
        vals.push(s.lightgbm_oil_c);
        if (s.actual_masked_oil_c !== null) vals.push(s.actual_masked_oil_c);
      }
    }
    const loY = Math.floor(Math.min(...vals) / 5) * 5 - 2;
    const hiY = Math.ceil(Math.max(...vals) / 5) * 5 + 3;
    const xs = scaleLinear()
      .domain([0, Math.max(1, series.length - 1)])
      .range([padL, chartW - padR]);
    const ys = scaleLinear()
      .domain([loY, hiY])
      .range([chartH - padB, padT]);

    const bandGen = area<RealKaggleSeriesPoint>()
      .x((_d, idx) => xs(idx))
      .y0((d) => ys(d.ci90_lo_c))
      .y1((d) => ys(d.ci90_hi_c))
      .curve(curveMonotoneX);

    const hybGen = line<RealKaggleSeriesPoint>()
      .x((_d, idx) => xs(idx))
      .y((d) => ys(d.predicted_oil_c))
      .curve(curveMonotoneX);

    const lgbGen = line<RealKaggleSeriesPoint>()
      .x((_d, idx) => xs(idx))
      .y((d) => ys(d.lightgbm_oil_c))
      .curve(curveMonotoneX);

    const actGen = line<RealKaggleSeriesPoint>()
      .defined((d) => d.actual_masked_oil_c !== null)
      .x((_d, idx) => xs(idx))
      .y((d) => ys(d.actual_masked_oil_c ?? d.predicted_oil_c))
      .curve(curveMonotoneX);

    return {
      xScale: xs,
      yScale: ys,
      bandPath: bandGen(series) ?? "",
      hybPath: hybGen(series) ?? "",
      actualPath: actGen(series) ?? "",
      lgbPath: lgbGen(series) ?? "",
    };
  }, [series, revealSensor]);

  const activeIdx = hoverIdx !== null ? Math.max(0, Math.min(series.length - 1, hoverIdx)) : series.length - 1;
  const activePt = series[activeIdx];

  return (
    <div className="max-w-[1040px] mx-auto p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-20 font-medium text-ink-primary">Break-It Lab</div>
          <div className="text-12 text-ink-tertiary">
            {tab === "perturb" ? "Stress test weather, load & cooling" : "Zero-sensor check on real Indian unit"}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Sub-navigation Tabs */}
          <div className="inline-flex rounded-sm6 bg-bg1 hairline p-0.5 gap-1">
            <button
              type="button"
              onClick={() => setTab("perturb")}
              className={`h-8 px-3 rounded-sm6 text-12 transition-colors ${
                tab === "perturb"
                  ? "bg-bg2 border border-ink-primary text-ink-primary"
                  : "text-ink-secondary hover:text-ink-primary"
              }`}
            >
              {UI_TERMS.stressTest}
            </button>
            <button
              type="button"
              onClick={() => setTab("real-kaggle")}
              className={`h-8 px-3 rounded-sm6 text-12 transition-colors ${
                tab === "real-kaggle"
                  ? "bg-bg2 border border-ink-primary text-ink-primary"
                  : "text-ink-secondary hover:text-ink-primary"
              }`}
            >
              Real Indian IoT
            </button>
          </div>

          {tab === "perturb" && (
            <button
              type="button"
              onClick={runPerturbation}
              disabled={loading}
              className="h-9 px-4 rounded-sm6 bg-bg2 border border-ink-primary inline-flex items-center gap-2 text-13 font-medium text-ink-primary hover:bg-bg0 transition-colors"
            >
              <Play strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
              <span>{loading ? "Refitting..." : "Run refit"}</span>
            </button>
          )}
        </div>
      </div>

      {tab === "perturb" ? (
        err && !result ? (
          <ErrorState message={err} onRetry={runPerturbation} />
        ) : (
          <>
            {/* Three Perturbation Controls */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* Heatwave */}
              <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-3">
                <div className="flex items-center justify-between text-12">
                  <span className="text-ink-secondary">Heatwave</span>
                  <span className="mono-num text-ink-primary">{`+${heatwaveDelta.toFixed(1)} °C`}</span>
                </div>
                <Slider.Root
                  min={0}
                  max={10}
                  step={0.5}
                  value={[heatwaveDelta]}
                  onValueChange={(v) => setHeatwaveDelta(v[0] ?? 4)}
                  className="relative flex items-center select-none touch-none w-full h-5"
                  aria-label="Heatwave delta"
                >
                  <Slider.Track className="bg-bg2 hairline relative grow rounded-full h-1.5">
                    <Slider.Range className="absolute bg-heat-amber rounded-full h-full" />
                  </Slider.Track>
                  <Slider.Thumb className="block w-4 h-4 rounded-full bg-bg0 border border-ink-primary focus:outline-none" />
                </Slider.Root>
              </div>

              {/* Phase skew */}
              <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-3">
                <div className="flex items-center justify-between text-12">
                  <span className="text-ink-secondary">Phase skew</span>
                  <span className="mono-num text-ink-primary">{`${phaseSkewPct}%`}</span>
                </div>
                <Slider.Root
                  min={0}
                  max={40}
                  step={5}
                  value={[phaseSkewPct]}
                  onValueChange={(v) => setPhaseSkewPct(v[0] ?? 15)}
                  className="relative flex items-center select-none touch-none w-full h-5"
                  aria-label="Phase skew percent"
                >
                  <Slider.Track className="bg-bg2 hairline relative grow rounded-full h-1.5">
                    <Slider.Range className="absolute bg-heat-vermilion rounded-full h-full" />
                  </Slider.Track>
                  <Slider.Thumb className="block w-4 h-4 rounded-full bg-bg0 border border-ink-primary focus:outline-none" />
                </Slider.Root>
              </div>

              {/* Cooling degradation */}
              <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-3">
                <div className="flex items-center justify-between text-12">
                  <span className="text-ink-secondary">Cooling degrade</span>
                  <span className="mono-num text-ink-primary">{`${coolingMult.toFixed(2)}x`}</span>
                </div>
                <Slider.Root
                  min={1.0}
                  max={1.6}
                  step={0.05}
                  value={[coolingMult]}
                  onValueChange={(v) => setCoolingMult(v[0] ?? 1.25)}
                  className="relative flex items-center select-none touch-none w-full h-5"
                  aria-label="Cooling degradation multiplier"
                >
                  <Slider.Track className="bg-bg2 hairline relative grow rounded-full h-1.5">
                    <Slider.Range className="absolute bg-ink-primary rounded-full h-full" />
                  </Slider.Track>
                  <Slider.Thumb className="block w-4 h-4 rounded-full bg-bg0 border border-ink-primary focus:outline-none" />
                </Slider.Root>
              </div>
            </div>

            {/* Timeout Fallback Test Switch + Live Readout */}
            <div className="rounded-lg10 bg-bg1 hairline p-4 flex flex-wrap items-center justify-between gap-4">
              <label className="inline-flex items-center gap-2 text-12 text-ink-secondary cursor-pointer">
                <input
                  type="checkbox"
                  checked={forceTimeout}
                  onChange={(e) => setForceTimeout(e.target.checked)}
                  className="accent-[#F2B84B]"
                />
                <span>Simulate strict timeout fallback</span>
              </label>

              {result && (
                <div className="flex flex-wrap items-center gap-4 text-12">
                  {result.fallback_used && (
                    <span className="px-2 py-0.5 rounded-sm6 bg-bg2 border border-heat-amber text-heat-amber">
                      Fallback cached scenario
                    </span>
                  )}
                  <div>
                    <span className="text-ink-tertiary">Refit time </span>
                    <span className="mono-num text-ink-primary">{`${result.refit_ms.toFixed(1)} ms`}</span>
                  </div>
                  <div>
                    <span className="text-ink-tertiary">Perturbed peak </span>
                    <span
                      className="mono-num"
                      style={{ color: heatColorForTemp(result.perturbed_peak_hotspot_c) }}
                    >
                      {`${result.perturbed_peak_hotspot_c.toFixed(1)} °C`}
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Perturbed Ladder Result */}
            {loading && !result ? (
              <RouteSkeleton label="Refitting perturbed thermal twin" />
            ) : (
              result && (
                <div className="rounded-lg10 bg-bg1 hairline overflow-hidden">
                  <LadderPanel
                    ladder={result.ladder}
                    isCannotTell={false}
                    probePlayed={false}
                    rebalanceAmps={0}
                  />
                </div>
              )
            )}
          </>
        )
      ) : kaggleLoading && !kaggleData ? (
        <RouteSkeleton label="Evaluating held-out real IoT window" />
      ) : kaggleErr && !kaggleData ? (
        <ErrorState message={kaggleErr} onRetry={loadRealKaggle} />
      ) : (
        kaggleData && (
          <div className="space-y-4">
            {/* Honest Scope & Provenance Strip */}
            <div className="rounded-lg10 bg-bg1 hairline p-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2 text-12">
                <span
                  className="px-2 py-0.5 rounded-sm6 bg-bg2 hairline"
                  style={{
                    color: kaggleData.mode === "live_held_out_replay" ? SAFE_TEAL : HEAT_AMBER,
                  }}
                >
                  {kaggleData.mode === "live_held_out_replay"
                    ? "Live held-out replay"
                    : "Saved validation figure"}
                </span>
                <span className="px-2 py-0.5 rounded-sm6 bg-bg2 hairline text-ink-primary">
                  Single instrumented transformer
                </span>
                <span className="mono-num px-2 py-0.5 rounded-sm6 bg-bg0 hairline text-ink-secondary">
                  {kaggleData.provenance}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-12">
                <Claim id="twin_kaggle_oil_rmse" decimals={2} suffix=" °C overall" />
                <Claim id="twin_kaggle_shift_rmse" decimals={2} suffix=" °C shift" />
              </div>
            </div>

            <div className="text-12 text-ink-tertiary flex flex-wrap items-center justify-between gap-2">
              <span>{kaggleData.split_label}</span>
              <span>{kaggleData.single_transformer_notice}</span>
            </div>

            {/* 4 Side-by-Side MEASURED Comparison Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              {MODEL_CARD_ORDER.map((item) => {
                const ov = kaggleData.summary.overall_oil[item.key];
                const sh = kaggleData.summary.shift_oil[item.key];
                const isBestOverall = item.key === "physics_plus_residual";
                return (
                  <div
                    key={item.key}
                    className={`rounded-lg10 bg-bg1 p-4 space-y-2 ${
                      isBestOverall ? "border border-ink-primary" : "hairline"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-13 font-medium text-ink-primary">{item.label}</span>
                      <span className="mono-num text-12 text-ink-tertiary">M</span>
                    </div>

                    <div className="pt-1 space-y-1 text-12">
                      <div className="flex items-center justify-between">
                        <span className="text-ink-tertiary">{IOT_TEXT.overallHeading}</span>
                        <span className="mono-num text-ink-primary font-medium">
                          {ov ? `${ov.rmse_c.toFixed(2)} °C` : "—"}
                        </span>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-ink-tertiary">{IOT_TEXT.shiftHeading}</span>
                        <span
                          className="mono-num font-medium"
                          style={{
                            color:
                              sh && sh.rmse_c > 7
                                ? HEAT_VERMILION
                                : isBestOverall
                                  ? SAFE_TEAL
                                  : "var(--text-primary)",
                          }}
                        >
                          {sh ? `${sh.rmse_c.toFixed(2)} °C` : "—"}
                        </span>
                      </div>
                      <div className="flex items-center justify-between pt-1 hairline-t text-ink-secondary">
                        <span>Heatwave hit rate</span>
                        <span className="mono-num">
                          {sh ? `${(sh.coverage * 100).toFixed(1)}%` : "—"}
                        </span>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Live Held-Out Test Replay Chart OR Offline Saved Figure */}
            {kaggleData.mode === "live_held_out_replay" && series.length > 0 ? (
              <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2 text-12">
                    <span className="text-15 font-medium text-ink-primary">
                      {IOT_TEXT.heldOutWindow}
                    </span>
                    <span
                      className="px-2 py-0.5 rounded-sm6 bg-bg2 hairline"
                      style={{ color: revealSensor ? SAFE_TEAL : HEAT_AMBER }}
                    >
                      {revealSensor ? "Actual oil sensor shown" : "Oil sensor hidden"}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    {activePt && (
                      <div className="mono-num text-12 flex items-center gap-3 text-ink-secondary">
                        <span>{`${activePt.ambient_c.toFixed(1)} °C amb`}</span>
                        <span style={{ color: HEAT_AMBER }}>
                          {`Pred ${activePt.predicted_oil_c.toFixed(1)} °C`}
                        </span>
                        {revealSensor && activePt.actual_masked_oil_c !== null && (
                          <span style={{ color: SAFE_TEAL }}>
                            {`OTI ${activePt.actual_masked_oil_c.toFixed(1)} °C`}
                          </span>
                        )}
                      </div>
                    )}

                    <button
                      type="button"
                      onClick={() => setRevealSensor((v) => !v)}
                      className="h-8 px-3 rounded-sm6 bg-bg2 border border-ink-primary inline-flex items-center gap-1.5 text-12 text-ink-primary hover:bg-bg0 transition-colors"
                    >
                      {revealSensor ? (
                        <EyeOff strokeWidth={1.5} className="w-3.5 h-3.5 text-ink-secondary" />
                      ) : (
                        <Eye strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
                      )}
                      <span>
                        {revealSensor ? "Hide oil sensor" : "Show actual oil sensor"}
                      </span>
                    </button>
                  </div>
                </div>

                <svg
                  viewBox={`0 0 ${chartW} ${chartH}`}
                  className="w-full h-[250px] cursor-crosshair select-none"
                  onPointerMove={(e) => {
                    const rect = e.currentTarget.getBoundingClientRect();
                    const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * chartW;
                    const idx = Math.round(xScale.invert(px));
                    setHoverIdx(Math.max(0, Math.min(series.length - 1, idx)));
                  }}
                  onPointerLeave={() => setHoverIdx(null)}
                >
                  {yScale.ticks(5).map((t) => (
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

                  {bandPath && <path d={bandPath} fill={HEAT_AMBER} fillOpacity={0.14} />}
                  {hybPath && (
                    <path d={hybPath} fill="none" stroke={HEAT_AMBER} strokeWidth={1.75} />
                  )}
                  {revealSensor && lgbPath && (
                    <path
                      d={lgbPath}
                      fill="none"
                      stroke={HEAT_VERMILION}
                      strokeWidth={1.5}
                      strokeDasharray="4 4"
                      strokeOpacity={0.85}
                    />
                  )}
                  {revealSensor && actualPath && (
                    <path d={actualPath} fill="none" stroke={SAFE_TEAL} strokeWidth={2} />
                  )}

                  {activePt && (
                    <line
                      x1={xScale(activeIdx)}
                      x2={xScale(activeIdx)}
                      y1={padT}
                      y2={chartH - padB}
                      stroke="var(--text-tertiary)"
                      strokeWidth={1}
                      strokeDasharray="2 3"
                    />
                  )}
                </svg>

                <div className="flex flex-wrap items-center justify-between gap-2 text-12 text-ink-tertiary">
                  <div className="flex flex-wrap items-center gap-4">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: HEAT_AMBER }} />
                      <span>Zero-sensor Physics+Residual</span>
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-ink-tertiary">
                      <span>{IOT_TEXT.conformalLabel}</span>
                    </span>
                    {revealSensor && (
                      <>
                        <span className="inline-flex items-center gap-1.5" style={{ color: SAFE_TEAL }}>
                          <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: SAFE_TEAL }} />
                          <span>Actual oil sensor</span>
                        </span>
                        <span className="inline-flex items-center gap-1.5" style={{ color: HEAT_VERMILION }}>
                          <span className="w-3 h-0.5 inline-block" style={{ backgroundColor: HEAT_VERMILION }} />
                          <span>LightGBM Only</span>
                        </span>
                      </>
                    )}
                  </div>
                  <span>Press R to show or hide actual oil sensor</span>
                </div>
              </div>
            ) : (
              <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-3">
                <div className="text-13 font-medium text-ink-primary">
                  Saved validation summary chart
                </div>
                <div className="rounded-sm6 bg-[#EDEDEF] p-2 overflow-hidden">
                  <img
                    src={kaggleData.figure_url}
                    alt="Saved Tier-A twin validation summary"
                    className="w-full h-auto"
                  />
                </div>
              </div>
            )}
          </div>
        )
      )}
    </div>
  );
}
