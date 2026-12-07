import { ArrowLeft, Check } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
import { getTransformerDetail, getWorkOrder } from "@/lib/api";
import { formatCurrencyInr, HEAT_VERMILION, SAFE_TEAL } from "@/lib/heatColor";
import { useAppStore } from "@/store/useAppStore";
import type { DataSourceMode, TransformerDetail, WorkOrder } from "@/types/api";

interface WorkOrderScreenProps {
  dtId: string;
  onModeUpdate: (mode: DataSourceMode) => void;
}

export function WorkOrderScreen({ dtId, onModeUpdate }: WorkOrderScreenProps) {
  const navigate = useAppStore((s) => s.navigate);

  const [wo, setWo] = useState<WorkOrder | null>(null);
  const [detail, setDetail] = useState<TransformerDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [lang, setLang] = useState<"en" | "hi">("en");
  const [done, setDone] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setErr(null);
    try {
      const [wRes, dRes] = await Promise.all([
        getWorkOrder(dtId),
        getTransformerDetail(dtId),
      ]);
      setWo(wRes.data);
      setDetail(dRes.data);
      onModeUpdate(wRes.mode);
      setLoading(false);
    } catch {
      setErr("Could not load work order");
      setLoading(false);
    }
  }, [dtId, onModeUpdate]);

  useEffect(() => {
    load();
  }, [load]);

  if (loading) return <RouteSkeleton label="Loading field card" />;
  if (err || !wo || !detail) {
    return <ErrorState message={err ?? "No work order found"} onRetry={load} />;
  }

  const peakSample = detail.series.reduce((best, s) =>
    s.inferred_hotspot_c > best.inferred_hotspot_c ? s : best,
  );
  const phases = [
    { key: "R", amps: peakSample.i_r_a ?? 0 },
    { key: "Y", amps: peakSample.i_y_a ?? 0 },
    { key: "B", amps: peakSample.i_b_a ?? 0 },
  ];
  const avgAmps = (phases[0].amps + phases[1].amps + phases[2].amps) / 3;
  const maxAmps = Math.max(1, ...phases.map((p) => p.amps), avgAmps);

  const visibleSteps = wo.field_steps.filter((s) =>
    lang === "en" ? s.startsWith("[EN]") : s.startsWith("[HI"),
  );

  return (
    <div className="min-h-full w-full bg-bg0 p-4 flex justify-center">
      <div className="w-full max-w-[390px] space-y-4 py-2">
        <div className="flex items-center justify-between">
          <button
            type="button"
            onClick={() => navigate(`/app/transformer/${encodeURIComponent(dtId)}`)}
            className="h-8 px-2.5 rounded-sm6 bg-bg1 hairline inline-flex items-center gap-1.5 text-12 text-ink-secondary hover:text-ink-primary"
          >
            <ArrowLeft strokeWidth={1.5} className="w-3.5 h-3.5" />
            <span>Back</span>
          </button>

          <div className="inline-flex rounded-sm6 bg-bg1 hairline p-0.5 gap-1">
            {(
              [
                { id: "en", label: "EN" },
                { id: "hi", label: "HI" },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setLang(t.id)}
                className={`h-7 px-3 rounded-sm6 text-12 transition-colors ${
                  lang === t.id
                    ? "bg-bg2 border border-ink-primary text-ink-primary"
                    : "text-ink-secondary hover:text-ink-primary"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        {/* Huge Pole ID */}
        <div className="rounded-lg10 bg-bg1 hairline p-5 space-y-2">
          <div className="mono-num text-32 font-medium text-ink-primary break-words">
            {wo.dt_id}
          </div>
          <div className="flex items-center justify-between text-12 text-ink-secondary">
            <span className="mono-num">{wo.action_type}</span>
            <span className="mono-num">{`SC · ₹${formatCurrencyInr(wo.estimated_cost_inr)}`}</span>
          </div>
        </div>

        {/* 3 Vertical Phase Bars with Target Marker */}
        <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-3">
          <div className="flex items-center justify-between text-12">
            <span className="text-ink-secondary">Phase balance</span>
            <span className="mono-num text-safe-teal">{`Target ${avgAmps.toFixed(0)} A`}</span>
          </div>
          <div className="grid grid-cols-3 gap-4 pt-2">
            {phases.map((p) => {
              const heightPct = Math.min(100, Math.max(8, (p.amps / maxAmps) * 100));
              const targetPct = Math.min(100, Math.max(8, (avgAmps / maxAmps) * 100));
              const hot = p.amps > avgAmps * 1.15;
              return (
                <div key={p.key} className="flex flex-col items-center gap-1.5">
                  <span className="mono-num text-12 text-ink-primary">
                    {`${p.amps.toFixed(0)}A`}
                  </span>
                  <div className="relative w-7 h-28 rounded-sm6 bg-bg2 hairline flex items-end overflow-hidden p-0.5">
                    <div
                      className="w-full rounded-sm6"
                      style={{
                        height: `${heightPct}%`,
                        backgroundColor: hot ? HEAT_VERMILION : SAFE_TEAL,
                      }}
                    />
                    <div
                      className="pointer-events-none absolute left-0 right-0 border-t border-dashed border-ink-primary"
                      style={{ bottom: `${targetPct}%` }}
                    />
                  </div>
                  <span className="mono-num text-12 text-ink-secondary">{p.key}</span>
                </div>
              );
            })}
          </div>
        </div>

        {/* 3-Line Bilingual Steps */}
        <div className="rounded-lg10 bg-bg1 hairline p-4 space-y-2.5">
          {visibleSteps.map((step, idx) => (
            <div key={idx} className="flex gap-2.5 text-13 text-ink-primary leading-relaxed">
              <span className="mono-num text-12 text-ink-tertiary shrink-0">{idx + 1}</span>
              <span>{step.replace(/^\[(EN|HI[^\]]*)\]\s*/, "")}</span>
            </div>
          ))}
          {lang === "hi" && (
            <div className="pt-2 hairline-t mono-num text-12 text-ink-secondary">
              PENDING_NATIVE_SPEAKER_REVIEW
            </div>
          )}
        </div>

        {/* Single Large Done Button */}
        <button
          type="button"
          onClick={() => setDone(!done)}
          className={`w-full h-12 rounded-sm6 inline-flex items-center justify-center gap-2 text-15 font-medium transition-colors ${
            done
              ? "bg-bg2 border border-safe-teal text-safe-teal"
              : "bg-bg2 border border-ink-primary text-ink-primary hover:bg-bg1"
          }`}
        >
          <Check strokeWidth={1.5} className="w-4 h-4" />
          <span>{done ? "Completed" : "Done"}</span>
        </button>
      </div>
    </div>
  );
}
