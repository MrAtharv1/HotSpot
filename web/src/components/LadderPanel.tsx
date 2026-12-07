import * as Slider from "@radix-ui/react-slider";
import { Network, X } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useMemo } from "react";
import { Claim } from "@/components/Claim";
import { rerankLadderForTau } from "@/lib/api";
import { formatCurrencyInr, heatColorForRisk } from "@/lib/heatColor";
import { formatActionLabel, formatRationalePlain, UI_TERMS } from "@/lib/labels";
import { useAppStore } from "@/store/useAppStore";
import type { InterventionLadder, LadderOption, TariffPresetId } from "@/types/api";

const TARIFF_SEGMENT_OPTIONS: ReadonlyArray<{ id: TariffPresetId; label: string }> = [
  { id: "rural_63kva", label: "63 kVA Rural" },
  { id: "standard_100kva", label: "100 kVA" },
  { id: "urban_250kva", label: "250 kVA Urban" },
];

const SCENARIO_TARIFF_NOTICE = "SCENARIO tariff — not 30-seed benchmarked";

interface LadderPanelProps {
  ladder: InterventionLadder;
  isCannotTell: boolean;
  probePlayed: boolean;
  rebalanceAmps: number;
}

interface LadderRungSlot {
  rungKey: string;
  title: string;
  option: LadderOption | null;
  qualifying: boolean;
  isRecommended: boolean;
}

function mapOptionsToFourRungs(
  ladder: InterventionLadder,
  tau: number,
  isCannotTell: boolean,
  probePlayed: boolean,
): LadderRungSlot[] {
  const { options, qualifyingActions, recommended } = rerankLadderForTau(ladder, tau, {
    probePlayed,
  });

  const remoteOpt =
    options.find((o) => o.action === "emergency_derate") ??
    options.find((o) => o.action === "load_transfer") ??
    null;
  const rebalanceOpt = options.find((o) => o.action === "phase_rebalance") ?? null;

  const nonSwapTreat = options
    .filter((o) => o.action === "cooling_service" && o.cost_inr < 100000)
    .sort((a, b) => a.cost_inr - b.cost_inr)[0];
  const probeOpt = options.find((o) => o.action.startsWith("probe_")) ?? null;
  const treatOpt =
    (isCannotTell && !probePlayed ? probeOpt : null) ??
    nonSwapTreat ??
    probeOpt ??
    options.find((o) => o.action === "load_transfer" && o !== remoteOpt) ??
    null;

  const swapCandidates = options
    .filter((o) => o.action === "cooling_service" && o.cost_inr >= 100000)
    .sort((a, b) => b.cost_inr - a.cost_inr);
  const replaceOpt =
    swapCandidates[0] ??
    options
      .filter((o) => o !== remoteOpt && o !== rebalanceOpt && o !== treatOpt && o.cost_inr > 0)
      .sort((a, b) => b.cost_inr - a.cost_inr)[0] ??
    options.find((o) => o.action === "no_action") ??
    null;

  const slots: Array<{ rungKey: string; title: string; option: LadderOption | null }> = [
    { rungKey: "remote", title: "Remote", option: remoteOpt },
    { rungKey: "rebalance", title: "Rebalance", option: rebalanceOpt },
    { rungKey: "treat", title: "Treat", option: treatOpt },
    { rungKey: "replace", title: "Replace", option: replaceOpt },
  ];

  // After Screen 4 moisture probe resolves, highlight Treat / Reduce load
  const recAction =
    isCannotTell && !probePlayed
      ? (treatOpt?.action ?? recommended)
      : isCannotTell && probePlayed
        ? (nonSwapTreat?.action ?? rebalanceOpt?.action ?? recommended)
        : recommended;

  return slots.map((slot) => {
    const opt = slot.option;
    const blockedUnprobed = isCannotTell && !probePlayed && slot.rungKey !== "treat";
    const qualifying = Boolean(opt && qualifyingActions.has(opt.action) && !blockedUnprobed);
    const isRecommended = Boolean(
      qualifying &&
        opt &&
        (isCannotTell
          ? slot.rungKey === "treat"
          : opt === options.find((o) => o.action === recAction && o.cost_inr === opt.cost_inr)),
    );
    return {
      ...slot,
      qualifying,
      isRecommended,
    };
  });
}

export function LadderPanel({
  ladder,
  isCannotTell,
  probePlayed,
  rebalanceAmps,
}: LadderPanelProps) {
  const selectedTau = useAppStore((s) => s.selectedTau);
  const setSelectedTau = useAppStore((s) => s.setSelectedTau);
  const tariffPreset = useAppStore((s) => s.tariffPreset);
  const setTariffPreset = useAppStore((s) => s.setTariffPreset);
  const selectedRungIndex = useAppStore((s) => s.selectedRungIndex);
  const setSelectedRungIndex = useAppStore((s) => s.setSelectedRungIndex);
  const setCausalDrawerOpen = useAppStore((s) => s.setCausalDrawerOpen);
  const navigate = useAppStore((s) => s.navigate);

  const rungs = useMemo(
    () => mapOptionsToFourRungs(ladder, selectedTau, isCannotTell, probePlayed),
    [ladder, selectedTau, isCannotTell, probePlayed],
  );

  const recommendedIndex = rungs.findIndex((r) => r.isRecommended);

  useEffect(() => {
    if (recommendedIndex >= 0) {
      setSelectedRungIndex(recommendedIndex);
    }
  }, [ladder.dt_id, probePlayed, recommendedIndex, setSelectedRungIndex]);

  const activeRung = rungs[selectedRungIndex] ?? rungs[0];
  const activeOption = activeRung?.option;

  return (
    <div className="p-4 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-15 font-medium text-ink-primary">Action plan</div>
          <div className="text-12 text-ink-tertiary">Cheapest safe fix first</div>
        </div>
        <button
          type="button"
          onClick={() => setCausalDrawerOpen(true)}
          className="h-7 px-2.5 rounded-sm6 bg-bg2 hairline flex items-center gap-1.5 text-12 text-ink-primary hover:border-ink-secondary transition-colors whitespace-nowrap shrink-0"
        >
          <Network strokeWidth={1.5} className="w-3.5 h-3.5 shrink-0" />
          <span>Why this happens</span>
        </button>
      </div>

      {/* UPFRONT DISCOM Tariff Preset Switch */}
      <div className="space-y-1.5">
        <div className="grid grid-cols-3 rounded-sm6 bg-bg0 hairline p-0.5 gap-1">
          {TARIFF_SEGMENT_OPTIONS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => setTariffPreset(preset.id)}
              className={`h-7 px-1.5 rounded-sm6 text-12 whitespace-nowrap truncate transition-colors ${
                tariffPreset === preset.id
                  ? "bg-bg2 border border-ink-primary text-ink-primary"
                  : "text-ink-secondary hover:text-ink-primary"
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>
        {tariffPreset !== "standard_100kva" && (
          <div className="flex flex-wrap items-center justify-between gap-2 text-12 text-heat-amber px-0.5">
            <span className="inline-flex items-center gap-1.5">
              <span className="mono-num px-1 rounded-sm6 bg-bg2 hairline text-ink-secondary">
                SC
              </span>
              <span>{SCENARIO_TARIFF_NOTICE}</span>
            </span>
            <span className="inline-flex items-center gap-2 text-ink-tertiary">
              <Claim id="discom_cost_data_pvvnl_2025" label="PVVNL Cost Book" />
              <Claim id="discom_cost_data_msedcl_2024" label="MSEDCL Rates" />
            </span>
          </div>
        )}
      </div>

      {/* 4 Vertical Rungs Left-to-Right: Remote, Rebalance, Treat, Replace */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        {rungs.map((slot, idx) => {
          const opt = slot.option;
          const baseProb = opt?.expected_failure_prob ?? 0.1;
          const adjProb =
            slot.rungKey === "rebalance" && rebalanceAmps > 0
              ? Math.max(0.0005, baseProb * Math.max(0.15, 1 - rebalanceAmps / 40))
              : baseProb;
          const barPct = Math.min(100, Math.max(8, (adjProb / 0.15) * 100));
          const barColor = heatColorForRisk(adjProb, selectedTau);
          const isSelected = idx === selectedRungIndex;

          return (
            <motion.button
              key={slot.rungKey}
              layout
              transition={{ duration: 0.18, ease: [0.2, 0, 0, 1] }}
              type="button"
              onClick={() => setSelectedRungIndex(idx)}
              className={`rounded-sm6 p-2 flex flex-col items-center gap-2 transition-colors text-center ${
                slot.isRecommended
                  ? "bg-bg2 border border-ink-primary"
                  : isSelected
                    ? "bg-bg2 border border-ink-secondary"
                    : "bg-bg0 hairline hover:bg-bg2"
              }`}
            >
              <div className="w-full flex items-center justify-between text-12">
                <span className="mono-num text-ink-tertiary">{idx + 1}</span>
                {!slot.qualifying && (
                  <X strokeWidth={1.5} className="w-3 h-3 text-heat-vermilion" aria-label="Non-qualifying" />
                )}
              </div>

              {/* Vertical Risk Meter */}
              <div className="relative w-5 h-24 rounded-sm6 bg-bg1 hairline flex items-end overflow-hidden p-0.5">
                <div
                  className="w-full rounded-sm6 transition-all duration-150"
                  style={{ height: `${barPct}%`, backgroundColor: barColor }}
                />
                {/* Tau cutoff line */}
                <div
                  className="pointer-events-none absolute left-0 right-0 border-t border-ink-secondary opacity-60"
                  style={{ bottom: `${Math.min(95, (selectedTau / 0.15) * 100)}%` }}
                />
              </div>

              <div className="text-12 font-medium text-ink-primary truncate w-full">
                {slot.title}
              </div>

              {/* SC Cost Chip */}
              <div className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg1 hairline text-12 text-ink-secondary w-full truncate">
                {opt ? `₹${formatCurrencyInr(opt.cost_inr)}` : "—"}
              </div>
            </motion.button>
          );
        })}
      </div>

      {/* Safety Limit Dial */}
      <div className="rounded-sm6 bg-bg0 hairline p-3 space-y-2" title="Decision risk threshold (tau)">
        <div className="flex items-center justify-between text-12">
          <span className="text-ink-secondary">{UI_TERMS.safetyLimit}</span>
          <span className="mono-num text-ink-primary">{`${(selectedTau * 100).toFixed(1)}%`}</span>
        </div>
        <Slider.Root
          min={0.01}
          max={0.15}
          step={0.005}
          value={[selectedTau]}
          onValueChange={(vals) => setSelectedTau(vals[0] ?? 0.06)}
          className="relative flex items-center select-none touch-none w-full h-5"
          aria-label={UI_TERMS.safetyLimit}
        >
          <Slider.Track className="bg-bg2 hairline relative grow rounded-full h-1.5">
            <Slider.Range className="absolute bg-ink-secondary rounded-full h-full" />
          </Slider.Track>
          <Slider.Thumb className="block w-4 h-4 rounded-full bg-bg0 border border-ink-primary focus:outline-none" />
        </Slider.Root>
      </div>

      {/* Selected Rung Readout + Provenance */}
      {activeOption && (
        <div className="rounded-sm6 bg-bg0 hairline p-3 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-13 font-medium text-ink-primary" title={activeOption.action}>
              {formatActionLabel(activeOption.action, {
                costInr: activeOption.cost_inr,
                rationale: activeOption.rationale,
              })}
            </span>
            <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary">
              {`SC · ${activeOption.crew_hours.toFixed(1)}h`}
            </span>
          </div>
          <div className="text-12 text-ink-secondary">
            {formatRationalePlain(activeOption.rationale)}
          </div>
          <div className="pt-2 hairline-t flex items-center justify-between text-12">
            <span className="text-ink-tertiary">Fleet efficiency claim</span>
            <Claim id="bench_p4_per_lakh_inr" decimals={3} />
          </div>
          <div className="pt-2 hairline-t flex justify-end">
            <button
              type="button"
              onClick={() => navigate(`/workorder/${encodeURIComponent(ladder.dt_id)}`)}
              className="h-7 px-2.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary hover:border-ink-secondary transition-colors"
            >
              Lineman work order
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
