import { ArrowLeft, Check, Copy, MessageSquare, Square, Volume2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
import { getTransformerDetail, getWorkOrder } from "@/lib/api";
import { formatCurrencyInr, HEAT_VERMILION, SAFE_TEAL } from "@/lib/heatColor";
import { formatActionLabel } from "@/lib/labels";
import { formatForSpeech, selectNaturalVoice } from "@/lib/speech";
import { useAppStore } from "@/store/useAppStore";
import type { DataSourceMode, TransformerDetail, WorkOrder } from "@/types/api";

interface WorkOrderScreenProps {
  dtId: string;
  onModeUpdate: (mode: DataSourceMode) => void;
}

const STEP_PREFIX_REGEX = /^\[(EN|HI[^\]]*)\]\s*/;
const DEVANAGARI_RE = /[\u0900-\u097F]/;

export function WorkOrderScreen({ dtId, onModeUpdate }: WorkOrderScreenProps) {
  const navigate = useAppStore((s) => s.navigate);

  const [wo, setWo] = useState<WorkOrder | null>(null);
  const [detail, setDetail] = useState<TransformerDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [lang, setLang] = useState<"en" | "hi">("en");
  const [done, setDone] = useState(false);
  const [copied, setCopied] = useState(false);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [speaking, setSpeaking] = useState(false);
  const speechRunIdRef = useRef(0);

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

  // Feature-detect OS/browser SpeechSynthesis voices asynchronously
  useEffect(() => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    const synth = window.speechSynthesis;
    const refreshVoices = () => {
      setVoices(synth.getVoices());
    };
    refreshVoices();
    synth.onvoiceschanged = refreshVoices;
    return () => {
      speechRunIdRef.current += 1;
      synth.onvoiceschanged = null;
      synth.cancel();
    };
  }, []);

  // Cancel speech cleanly when switching EN/HI
  useEffect(() => {
    speechRunIdRef.current += 1;
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeaking(false);
  }, [lang]);

  const matchingVoice = useMemo(() => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return null;
    return selectNaturalVoice(voices, lang);
  }, [voices, lang]);

  const visibleSteps = useMemo(() => {
    if (!wo) return [];
    const filtered = wo.field_steps.filter((s) =>
      lang === "hi" ? DEVANAGARI_RE.test(s) : !DEVANAGARI_RE.test(s),
    );
    if (filtered.length > 0) return filtered;
    return lang === "hi" ? wo.field_steps.slice(3, 6) : wo.field_steps.slice(0, 3);
  }, [wo, lang]);

  const cleanSteps = useMemo(
    () => visibleSteps.map((s) => s.replace(STEP_PREFIX_REGEX, "").trim()),
    [visibleSteps],
  );

  const formattedOrder = useMemo(() => {
    if (!wo) return "";
    const lines = [
      `HOTSPOT Work Order | ${wo.dt_id} | ${formatActionLabel(wo.action_type)} | Rs ${formatCurrencyInr(wo.estimated_cost_inr)} (est.)`,
      ...cleanSteps.map((line, i) => `${i + 1}. ${line}`),
    ];
    return lines.join("\n");
  }, [wo, cleanSteps]);

  const handleCopy = async () => {
    if (!formattedOrder) return;
    let ok = false;
    try {
      if (window.isSecureContext && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(formattedOrder);
        ok = true;
      }
    } catch {
      ok = false;
    }
    if (!ok) {
      const ta = document.createElement("textarea");
      ta.value = formattedOrder;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      ok = document.execCommand("copy");
      document.body.removeChild(ta);
    }
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  const handleToggleSpeech = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window) || !matchingVoice) {
      return;
    }
    const synth = window.speechSynthesis;
    if (speaking) {
      speechRunIdRef.current += 1;
      synth.cancel();
      setSpeaking(false);
      return;
    }

    synth.cancel();
    const runId = ++speechRunIdRef.current;
    const stepUtterances = cleanSteps
      .map((line) => formatForSpeech([line], lang))
      .filter(Boolean);

    if (stepUtterances.length === 0) return;

    setSpeaking(true);
    const speakLineAt = (idx: number) => {
      if (runId !== speechRunIdRef.current || idx >= stepUtterances.length) {
        if (runId === speechRunIdRef.current) setSpeaking(false);
        return;
      }
      const utterance = new SpeechSynthesisUtterance(stepUtterances[idx]);
      utterance.voice = matchingVoice;
      utterance.lang = matchingVoice.lang;
      utterance.rate = 0.94;
      utterance.pitch = 1.0;
      utterance.onend = () => {
        if (runId !== speechRunIdRef.current) return;
        speakLineAt(idx + 1);
      };
      utterance.onerror = () => {
        if (runId === speechRunIdRef.current) setSpeaking(false);
      };
      synth.speak(utterance);
    };

    speakLineAt(0);
  };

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

  const hindiNotice = wo.safety_checks.find((s) => s.includes("PENDING_NATIVE_SPEAKER_REVIEW"));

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
            <span title={wo.action_type}>{formatActionLabel(wo.action_type)}</span>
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
          {cleanSteps.map((step, idx) => (
            <div key={idx} className="flex gap-2.5 text-13 text-ink-primary leading-relaxed">
              <span className="mono-num text-12 text-ink-tertiary shrink-0">{idx + 1}</span>
              <span>{step}</span>
            </div>
          ))}
          {lang === "hi" && hindiNotice && (
            <div className="pt-2 hairline-t mono-num text-12 text-ink-tertiary">
              {hindiNotice}
            </div>
          )}
        </div>

        {/* Dispatch Actions: WhatsApp + Copy + Conditional Feature-Detected Listen */}
        <div className="flex flex-wrap items-center gap-2">
          <a
            href={`https://wa.me/?text=${encodeURIComponent(formattedOrder)}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex-1 min-w-[110px] h-10 px-3 rounded-sm6 bg-bg1 hairline inline-flex items-center justify-center gap-1.5 text-12 text-ink-primary hover:bg-bg2 transition-colors"
          >
            <MessageSquare strokeWidth={1.5} className="w-3.5 h-3.5 text-safe-teal" />
            <span>WhatsApp</span>
          </a>

          <button
            type="button"
            onClick={handleCopy}
            className="h-10 px-3 rounded-sm6 bg-bg1 hairline inline-flex items-center justify-center gap-1.5 text-12 text-ink-primary hover:bg-bg2 transition-colors"
          >
            {copied ? (
              <Check strokeWidth={1.5} className="w-3.5 h-3.5 text-safe-teal" />
            ) : (
              <Copy strokeWidth={1.5} className="w-3.5 h-3.5 text-ink-secondary" />
            )}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>

          {matchingVoice && (
            <button
              type="button"
              onClick={handleToggleSpeech}
              className="h-10 px-3 rounded-sm6 bg-bg1 hairline inline-flex items-center justify-center gap-1.5 text-12 text-ink-primary hover:bg-bg2 transition-colors"
            >
              {speaking ? (
                <Square strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-vermilion" />
              ) : (
                <Volume2 strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
              )}
              <span>{speaking ? "Stop" : "Listen"}</span>
            </button>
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
