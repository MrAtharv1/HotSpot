import * as Slider from "@radix-ui/react-slider";
import { Play } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { LadderPanel } from "@/components/LadderPanel";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
import { postPerturb } from "@/lib/api";
import { heatColorForTemp } from "@/lib/heatColor";
import { useAppStore } from "@/store/useAppStore";
import type { DataSourceMode, PerturbResponse } from "@/types/api";

interface LabScreenProps {
  onModeUpdate: (mode: DataSourceMode) => void;
}

export function LabScreen({ onModeUpdate }: LabScreenProps) {
  const setCausalDrawerOpen = useAppStore((s) => s.setCausalDrawerOpen);

  const [heatwaveDelta, setHeatwaveDelta] = useState(4.0);
  const [phaseSkewPct, setPhaseSkewPct] = useState(15);
  const [coolingMult, setCoolingMult] = useState(1.25);
  const [forceTimeout, setForceTimeout] = useState(false);

  const [result, setResult] = useState<PerturbResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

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
      });
      setResult(data);
      onModeUpdate(mode);
      setLoading(false);
    } catch {
      setErr("Perturbation request failed");
      setLoading(false);
    }
  }, [heatwaveDelta, phaseSkewPct, coolingMult, forceTimeout, onModeUpdate, setCausalDrawerOpen]);

  useEffect(() => {
    runPerturbation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (err && !result) {
    return <ErrorState message={err} onRetry={runPerturbation} />;
  }

  return (
    <div className="max-w-[1040px] mx-auto p-6 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="text-20 font-medium text-ink-primary">Judge Break-It Lab</div>
          <div className="text-12 text-ink-tertiary">Perturb physics and refit</div>
        </div>
        <button
          type="button"
          onClick={runPerturbation}
          disabled={loading}
          className="h-9 px-4 rounded-sm6 bg-bg2 border border-ink-primary inline-flex items-center gap-2 text-13 font-medium text-ink-primary hover:bg-bg0 transition-colors"
        >
          <Play strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
          <span>{loading ? "Refitting..." : "Run refit"}</span>
        </button>
      </div>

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
    </div>
  );
}
