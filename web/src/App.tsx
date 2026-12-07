import { MotionConfig } from "motion/react";
import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { CommandPalette } from "@/components/CommandPalette";
import { ErrorState, RouteSkeleton } from "@/components/RouteSkeleton";
import { ShortcutsDialog } from "@/components/ShortcutsDialog";
import { getFleet } from "@/lib/api";
import { rankCrewQueue } from "@/lib/queue";
import { useAppStore } from "@/store/useAppStore";
import type { DataSourceMode, FleetSnapshot } from "@/types/api";

const LandingScreen = lazy(() =>
  import("@/screens/LandingScreen").then((m) => ({ default: m.LandingScreen })),
);
const TonightScreen = lazy(() =>
  import("@/screens/TonightScreen").then((m) => ({ default: m.TonightScreen })),
);
const TransformerScreen = lazy(() =>
  import("@/screens/TransformerScreen").then((m) => ({ default: m.TransformerScreen })),
);
const DuelScreen = lazy(() =>
  import("@/screens/DuelScreen").then((m) => ({ default: m.DuelScreen })),
);
const ProofScreen = lazy(() =>
  import("@/screens/ProofScreen").then((m) => ({ default: m.ProofScreen })),
);
const LabScreen = lazy(() =>
  import("@/screens/LabScreen").then((m) => ({ default: m.LabScreen })),
);
const WorkOrderScreen = lazy(() =>
  import("@/screens/WorkOrderScreen").then((m) => ({ default: m.WorkOrderScreen })),
);

export function App() {
  const theme = useAppStore((s) => s.theme);
  const route = useAppStore((s) => s.route);
  const navigate = useAppStore((s) => s.navigate);
  const syncFromPopstate = useAppStore((s) => s.syncFromPopstate);
  const setHeatVision = useAppStore((s) => s.setHeatVision);
  const queueOpen = useAppStore((s) => s.queueOpen);
  const setQueueOpen = useAppStore((s) => s.setQueueOpen);
  const queueCursor = useAppStore((s) => s.queueCursor);
  const setQueueCursor = useAppStore((s) => s.setQueueCursor);
  const commandOpen = useAppStore((s) => s.commandOpen);
  const setCommandOpen = useAppStore((s) => s.setCommandOpen);
  const shortcutsOpen = useAppStore((s) => s.shortcutsOpen);
  const setShortcutsOpen = useAppStore((s) => s.setShortcutsOpen);
  const toggleRevealed = useAppStore((s) => s.toggleRevealed);
  const setSelectedRungIndex = useAppStore((s) => s.setSelectedRungIndex);
  const probePlayedByDt = useAppStore((s) => s.probePlayedByDt);
  const playProbeForDt = useAppStore((s) => s.playProbeForDt);

  const [fleet, setFleet] = useState<FleetSnapshot | null>(null);
  const [fleetErr, setFleetErr] = useState<string | null>(null);
  const [sourceMode, setSourceMode] = useState<DataSourceMode>("offline");
  const [activeProbeAvailable, setActiveProbeAvailable] = useState(false);

  const handleModeUpdate = useCallback((m: DataSourceMode) => {
    setSourceMode(m);
  }, []);

  const loadFleet = useCallback(() => {
    setFleetErr(null);
    getFleet()
      .then(({ data, mode }) => {
        setFleet(data);
        setSourceMode(mode);
      })
      .catch(() => setFleetErr("Could not load fleet"));
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    loadFleet();
  }, [loadFleet]);

  useEffect(() => {
    window.addEventListener("popstate", syncFromPopstate);
    return () => window.removeEventListener("popstate", syncFromPopstate);
  }, [syncFromPopstate]);

  const queueOrder = useMemo(
    () => (fleet ? rankCrewQueue(fleet.transformers) : []),
    [fleet],
  );

  // Global keyboard shortcuts (Cmd+K, hold Shift Heat Vision, J/K, Enter, 1-4, Space, R, ?)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Shift") {
        setHeatVision(true);
        return;
      }

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandOpen(!commandOpen);
        return;
      }

      const target = e.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable);
      if (inInput) return;

      if (e.key === "?") {
        e.preventDefault();
        setShortcutsOpen(!shortcutsOpen);
        return;
      }

      if (commandOpen || shortcutsOpen) return;

      if (e.key.toLowerCase() === "j") {
        e.preventDefault();
        if (!queueOpen && !route.dtId && route.section === "tonight") setQueueOpen(true);
        setQueueCursor(Math.min(Math.max(0, queueOrder.length - 1), queueCursor + 1));
        return;
      }

      if (e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (!queueOpen && !route.dtId && route.section === "tonight") setQueueOpen(true);
        setQueueCursor(Math.max(0, queueCursor - 1));
        return;
      }

      if (e.key === "Enter" && !route.dtId && route.section === "tonight") {
        const picked = queueOrder[queueCursor];
        if (picked) {
          e.preventDefault();
          navigate(`/app/transformer/${encodeURIComponent(picked.row.dt_id)}`);
        }
        return;
      }

      if (route.section === "duel" && e.key.toLowerCase() === "r") {
        e.preventDefault();
        toggleRevealed();
        return;
      }

      if (route.dtId && route.section === "tonight") {
        if (e.key >= "1" && e.key <= "4") {
          setSelectedRungIndex(Number(e.key) - 1);
          return;
        }
        if (e.key === " " && activeProbeAvailable) {
          e.preventDefault();
          playProbeForDt(route.dtId, !probePlayedByDt[route.dtId]);
          return;
        }
        if (e.key.toLowerCase() === "r") {
          if (activeProbeAvailable && probePlayedByDt[route.dtId]) {
            playProbeForDt(route.dtId, false);
          } else {
            toggleRevealed();
          }
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === "Shift") setHeatVision(false);
    };

    const onBlur = () => setHeatVision(false);

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [
    activeProbeAvailable,
    commandOpen,
    navigate,
    playProbeForDt,
    probePlayedByDt,
    queueCursor,
    queueOpen,
    queueOrder,
    route.dtId,
    route.section,
    setCommandOpen,
    setHeatVision,
    setQueueCursor,
    setQueueOpen,
    setSelectedRungIndex,
    setShortcutsOpen,
    shortcutsOpen,
    toggleRevealed,
  ]);

  let content;
  if (route.section === "landing") {
    content = (
      <Suspense fallback={<RouteSkeleton />}>
        <LandingScreen />
      </Suspense>
    );
  } else if (route.section === "workorder" && route.dtId) {
    content = (
      <Suspense fallback={<RouteSkeleton />}>
        <WorkOrderScreen dtId={route.dtId} onModeUpdate={handleModeUpdate} />
      </Suspense>
    );
  } else if (route.dtId && route.section === "tonight") {
    content = (
      <Suspense
        fallback={
          <AppShell sourceMode={sourceMode}>
            <RouteSkeleton label="Loading unit telemetry" />
          </AppShell>
        }
      >
        <TransformerScreen
          dtId={route.dtId}
          sourceMode={sourceMode}
          onModeUpdate={handleModeUpdate}
          setActiveProbeAvailable={setActiveProbeAvailable}
        />
      </Suspense>
    );
  } else if (route.section === "duel") {
    content = (
      <AppShell sourceMode={sourceMode}>
        <Suspense fallback={<RouteSkeleton label="Loading Duel" />}>
          <DuelScreen onModeUpdate={handleModeUpdate} />
        </Suspense>
      </AppShell>
    );
  } else if (route.section === "proof") {
    content = (
      <AppShell sourceMode={sourceMode}>
        <Suspense fallback={<RouteSkeleton label="Loading Benchmark Proof" />}>
          <ProofScreen onModeUpdate={handleModeUpdate} />
        </Suspense>
      </AppShell>
    );
  } else if (route.section === "lab") {
    content = (
      <AppShell sourceMode={sourceMode}>
        <Suspense fallback={<RouteSkeleton label="Loading Break-It Lab" />}>
          <LabScreen onModeUpdate={handleModeUpdate} />
        </Suspense>
      </AppShell>
    );
  } else if (fleetErr) {
    content = (
      <AppShell sourceMode={sourceMode}>
        <ErrorState message={fleetErr} onRetry={loadFleet} />
      </AppShell>
    );
  } else if (!fleet) {
    content = (
      <AppShell sourceMode={sourceMode}>
        <RouteSkeleton label="Loading fleet telemetry" />
      </AppShell>
    );
  } else {
    content = (
      <AppShell sourceMode={sourceMode}>
        <Suspense fallback={<RouteSkeleton label="Loading fleet view" />}>
          <TonightScreen fleet={fleet} />
        </Suspense>
      </AppShell>
    );
  }

  return (
    <MotionConfig reducedMotion="user">
      {content}
      <CommandPalette transformers={fleet?.transformers ?? []} />
      <ShortcutsDialog />
    </MotionConfig>
  );
}

export default App;
