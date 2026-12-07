import { useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { CausalGraphDrawer } from "@/components/CausalGraphDrawer";
import { LadderPanel } from "@/components/LadderPanel";
import { NotSurePanel } from "@/components/NotSurePanel";
import { XRayView } from "@/components/XRayView";
import {
  getInterventionLadder,
  getProbeProposal,
  getResponseGrids,
  getTransformerDetail,
} from "@/lib/api";
import { useAppStore } from "@/store/useAppStore";
import type {
  DataSourceMode,
  InterventionLadder,
  ProbeResult,
  TransformerDetail,
  TransformerResponseGrids,
} from "@/types/api";

interface TransformerScreenProps {
  dtId: string;
  sourceMode: DataSourceMode;
  onModeUpdate: (mode: DataSourceMode) => void;
  setActiveProbeAvailable: (available: boolean) => void;
}

export function TransformerScreen({
  dtId,
  sourceMode,
  onModeUpdate,
  setActiveProbeAvailable,
}: TransformerScreenProps) {
  const selectedTau = useAppStore((s) => s.selectedTau);
  const rebalanceAmps = useAppStore((s) => s.rebalanceAmps);
  const probePlayedByDt = useAppStore((s) => s.probePlayedByDt);
  const playProbeForDt = useAppStore((s) => s.playProbeForDt);

  const [detail, setDetail] = useState<TransformerDetail | null>(null);
  const [ladder, setLadder] = useState<InterventionLadder | null>(null);
  const [grids, setGrids] = useState<TransformerResponseGrids | null>(null);
  const [probe, setProbe] = useState<ProbeResult | null>(null);
  const [loadedDt, setLoadedDt] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([
      getTransformerDetail(dtId),
      getResponseGrids(dtId),
      getProbeProposal(dtId),
    ]).then(([dRes, gRes, pRes]) => {
      if (!active) return;
      setDetail(dRes.data);
      setGrids(gRes.data);
      setProbe(pRes.data);
      onModeUpdate(dRes.mode);
      setLoadedDt(dtId);
    });
    return () => {
      active = false;
    };
  }, [dtId, onModeUpdate]);

  useEffect(() => {
    let active = true;
    getInterventionLadder(dtId, selectedTau).then((lRes) => {
      if (!active) return;
      setLadder(lRes.data);
    });
    return () => {
      active = false;
    };
  }, [dtId, selectedTau]);

  useEffect(() => {
    const canProbe = Boolean(probe && "status" in probe && probe.status === "cannot_tell");
    setActiveProbeAvailable(canProbe);
    return () => setActiveProbeAvailable(false);
  }, [probe, setActiveProbeAvailable]);

  if (loadedDt !== dtId || !detail || !ladder || !grids || !probe) {
    return (
      <AppShell sourceMode={sourceMode}>
        <div className="h-full w-full flex items-center justify-center p-8 text-13 text-ink-tertiary">
          Loading unit telemetry...
        </div>
      </AppShell>
    );
  }

  const probePlayed = Boolean(probePlayedByDt[dtId]);
  const isCannotTell =
    detail.epistemic_state === "cannot_tell_probe_needed" ||
    ("status" in probe && probe.status === "cannot_tell");

  const inspector = (
    <div className="flex flex-col">
      {isCannotTell && (
        <NotSurePanel
          probe={probe}
          probePlayed={probePlayed}
          onPlayProbe={() => playProbeForDt(dtId, true)}
          onResetProbe={() => playProbeForDt(dtId, false)}
        />
      )}
      <LadderPanel
        ladder={ladder}
        isCannotTell={isCannotTell}
        probePlayed={probePlayed}
        rebalanceAmps={rebalanceAmps}
      />
      <CausalGraphDrawer isCannotTell={isCannotTell} probePlayed={probePlayed} />
    </div>
  );

  return (
    <AppShell sourceMode={sourceMode} rightPanel={inspector}>
      <div className="min-h-full flex flex-col">
        <div className="flex-1">
          <XRayView
            detail={detail}
            grids={grids}
            ladder={ladder}
            probePlayed={probePlayed}
          />
        </div>
        <div className="lg:hidden hairline-t bg-bg1">{inspector}</div>
      </div>
    </AppShell>
  );
}
