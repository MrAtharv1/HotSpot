import { MotionConfig } from "motion/react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { CommandPalette } from "@/components/CommandPalette";
import { ShortcutsDialog } from "@/components/ShortcutsDialog";
import { getFleet } from "@/lib/api";
import { rankCrewQueue } from "@/lib/queue";
import { PendingScreen } from "@/screens/PendingScreen";
import { TonightScreen } from "@/screens/TonightScreen";
import { TransformerScreen } from "@/screens/TransformerScreen";
import { useAppStore } from "@/store/useAppStore";
import type { DataSourceMode, FleetSnapshot } from "@/types/api";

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
  const [sourceMode, setSourceMode] = useState<DataSourceMode>("offline");
  const [activeProbeAvailable, setActiveProbeAvailable] = useState(false);

  const handleModeUpdate = useCallback((m: DataSourceMode) => {
    setSourceMode(m);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    getFleet().then(({ data, mode }) => {
      setFleet(data);
      setSourceMode(mode);
    });
  }, []);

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
        if (!queueOpen && !route.dtId) setQueueOpen(true);
        setQueueCursor(Math.min(Math.max(0, queueOrder.length - 1), queueCursor + 1));
        return;
      }

      if (e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (!queueOpen && !route.dtId) setQueueOpen(true);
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

      if (route.dtId) {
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
  if (route.dtId) {
    content = (
      <TransformerScreen
        dtId={route.dtId}
        sourceMode={sourceMode}
        onModeUpdate={handleModeUpdate}
        setActiveProbeAvailable={setActiveProbeAvailable}
      />
    );
  } else if (route.section === "duel") {
    content = (
      <AppShell sourceMode={sourceMode}>
        <PendingScreen title="The Duel" />
      </AppShell>
    );
  } else if (route.section === "proof") {
    content = (
      <AppShell sourceMode={sourceMode}>
        <PendingScreen title="Proof & Honesty" />
      </AppShell>
    );
  } else if (route.section === "lab") {
    content = (
      <AppShell sourceMode={sourceMode}>
        <PendingScreen title="Break-It Lab" />
      </AppShell>
    );
  } else if (!fleet) {
    content = (
      <AppShell sourceMode={sourceMode}>
        <div className="h-full w-full flex items-center justify-center text-13 text-ink-tertiary">
          Loading fleet telemetry...
        </div>
      </AppShell>
    );
  } else {
    content = (
      <AppShell sourceMode={sourceMode}>
        <TonightScreen fleet={fleet} />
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
