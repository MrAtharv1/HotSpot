import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { CausalGraphDrawer } from "@/components/CausalGraphDrawer";
import { LadderPanel } from "@/components/LadderPanel";
import { NotSurePanel } from "@/components/NotSurePanel";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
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
  const tariffPreset = useAppStore((s) => s.tariffPreset);
  const rebalanceAmps = useAppStore((s) => s.rebalanceAmps);
  const probePlayedByDt = useAppStore((s) => s.probePlayedByDt);
  const playProbeForDt = useAppStore((s) => s.playProbeForDt);

  const [detail, setDetail] = useState<TransformerDetail | null>(null);
  const [ladder, setLadder] = useState<InterventionLadder | null>(null);
  const [grids, setGrids] = useState<TransformerResponseGrids | null>(null);
  const [probe, setProbe] = useState<ProbeResult | null>(null);
  const [loadedDt, setLoadedDt] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const loadAll = useCallback(() => {
    setErr(null);
    Promise.all([
      getTransformerDetail(dtId),
      getResponseGrids(dtId),
      getProbeProposal(dtId),
    ])
      .then(([dRes, gRes, pRes]) => {
        setDetail(dRes.data);
        setGrids(gRes.data);
        setProbe(pRes.data);
        onModeUpdate(dRes.mode);
        setLoadedDt(dtId);
      })
      .catch(() => setErr("Could not load unit telemetry"));
  }, [dtId, onModeUpdate]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  useEffect(() => {
    let active = true;
    getInterventionLadder(dtId, selectedTau, tariffPreset)
      .then((lRes) => {
        if (!active) return;
        setLadder(lRes.data);
      })
      .catch(() => {
        if (!active) return;
        setErr("Could not score ladder");
      });
    return () => {
      active = false;
    };
  }, [dtId, selectedTau, tariffPreset]);

  useEffect(() => {
    const isEpistemic = detail?.epistemic_state === "cannot_tell_probe_needed";
    const isProbeProposal = Boolean(probe && "status" in probe && probe.status === "cannot_tell");
    setActiveProbeAvailable(Boolean(isEpistemic || isProbeProposal));
    return () => setActiveProbeAvailable(false);
  }, [detail, probe, setActiveProbeAvailable]);

  if (err) {
    return (
      <AppShell sourceMode={sourceMode}>
        <ErrorState message={err} onRetry={loadAll} />
      </AppShell>
    );
  }

  if (loadedDt !== dtId || !detail || !ladder || !grids || !probe) {
    return (
      <AppShell sourceMode={sourceMode}>
        <RouteSkeleton label="Loading unit telemetry" />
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
          isCannotTell={isCannotTell}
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
