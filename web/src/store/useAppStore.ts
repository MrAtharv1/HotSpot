import { create } from "zustand";
import type {
  AgentPerturbParams,
  AgentQueueAssignment,
  AgentQueueSummary,
  AgentUiIntent,
  TariffPresetId,
} from "@/types/api";

export type AppTheme = "dark" | "light";
export type NavSection = "landing" | "tonight" | "duel" | "proof" | "lab" | "workorder";

export interface ParsedRoute {
  section: NavSection;
  dtId: string | null;
}

export function parseRoute(pathname: string): ParsedRoute {
  const clean = pathname.replace(/\/+$/, "") || "/";
  const txMatch = clean.match(/^\/app\/transformer\/([^/]+)$/);
  if (txMatch) {
    return { section: "tonight", dtId: decodeURIComponent(txMatch[1]) };
  }
  const woMatch = clean.match(/^\/workorder\/([^/]+)$/);
  if (woMatch) {
    return { section: "workorder", dtId: decodeURIComponent(woMatch[1]) };
  }
  if (clean === "/app") {
    return { section: "tonight", dtId: null };
  }
  if (clean === "/duel" || clean === "/app/duel") {
    return { section: "duel", dtId: null };
  }
  if (clean === "/proof" || clean === "/app/proof") {
    return { section: "proof", dtId: null };
  }
  if (clean === "/lab" || clean === "/app/lab") {
    return { section: "lab", dtId: null };
  }
  return { section: "landing", dtId: null };
}

function getInitialTheme(): AppTheme {
  if (typeof window === "undefined") return "dark";
  const saved = window.localStorage.getItem("hotspot-theme");
  return saved === "light" ? "light" : "dark";
}

interface AppState {
  theme: AppTheme;
  route: ParsedRoute;
  heatVision: boolean;
  queueOpen: boolean;
  queueCursor: number;
  causalDrawerOpen: boolean;
  commandOpen: boolean;
  shortcutsOpen: boolean;
  revealed: boolean;
  selectedTau: number;
  selectedRungIndex: number;
  rebalanceAmps: number;
  tariffPreset: TariffPresetId;
  probePlayedByDt: Record<string, boolean>;
  agentHighlightDtIds: string[];
  agentQueueOverride: AgentQueueAssignment[] | null;
  agentQueueSummary: AgentQueueSummary | null;
  agentPerturbDraft: AgentPerturbParams | null;
  toggleTheme: () => void;
  navigate: (path: string) => void;
  syncFromPopstate: () => void;
  setHeatVision: (active: boolean) => void;
  setQueueOpen: (open: boolean) => void;
  setQueueCursor: (idx: number) => void;
  setCausalDrawerOpen: (open: boolean) => void;
  setCommandOpen: (open: boolean) => void;
  setShortcutsOpen: (open: boolean) => void;
  toggleRevealed: () => void;
  setSelectedTau: (tau: number) => void;
  setSelectedRungIndex: (idx: number) => void;
  setRebalanceAmps: (amps: number) => void;
  setTariffPreset: (preset: TariffPresetId) => void;
  playProbeForDt: (dtId: string, played?: boolean) => void;
  applyAgentUiIntent: (intent: AgentUiIntent | null, opts?: { autoNavigate?: boolean }) => void;
  clearAgentPlanOverrides: () => void;
}

export const useAppStore = create<AppState>((set) => ({
  theme: getInitialTheme(),
  route: typeof window !== "undefined" ? parseRoute(window.location.pathname) : { section: "tonight", dtId: null },
  heatVision: false,
  queueOpen: false,
  queueCursor: 0,
  causalDrawerOpen: false,
  commandOpen: false,
  shortcutsOpen: false,
  revealed: false,
  selectedTau: 0.06,
  selectedRungIndex: 1,
  rebalanceAmps: 0,
  tariffPreset: "standard_100kva",
  probePlayedByDt: {},
  agentHighlightDtIds: [],
  agentQueueOverride: null,
  agentQueueSummary: null,
  agentPerturbDraft: null,

  toggleTheme: () =>
    set((s) => {
      const next: AppTheme = s.theme === "dark" ? "light" : "dark";
      if (typeof document !== "undefined") {
        document.documentElement.setAttribute("data-theme", next);
      }
      if (typeof window !== "undefined") {
        window.localStorage.setItem("hotspot-theme", next);
      }
      return { theme: next };
    }),

  navigate: (path: string) =>
    set(() => {
      if (typeof window !== "undefined" && window.location.pathname !== path) {
        window.history.pushState(null, "", path);
      }
      return {
        route: parseRoute(path),
        rebalanceAmps: 0,
        selectedRungIndex: 1,
      };
    }),

  syncFromPopstate: () =>
    set(() => ({
      route: typeof window !== "undefined" ? parseRoute(window.location.pathname) : { section: "tonight", dtId: null },
      rebalanceAmps: 0,
    })),

  setHeatVision: (active: boolean) => set({ heatVision: active }),
  setQueueOpen: (open: boolean) => set({ queueOpen: open }),
  setQueueCursor: (idx: number) => set({ queueCursor: Math.max(0, idx) }),
  setCausalDrawerOpen: (open: boolean) => set({ causalDrawerOpen: open }),
  setCommandOpen: (open: boolean) => set({ commandOpen: open }),
  setShortcutsOpen: (open: boolean) => set({ shortcutsOpen: open }),
  toggleRevealed: () => set((s) => ({ revealed: !s.revealed })),
  setSelectedTau: (tau: number) => set({ selectedTau: tau }),
  setSelectedRungIndex: (idx: number) => set({ selectedRungIndex: idx }),
  setRebalanceAmps: (amps: number) => set({ rebalanceAmps: amps }),
  setTariffPreset: (preset: TariffPresetId) => set({ tariffPreset: preset }),
  playProbeForDt: (dtId: string, played = true) =>
    set((s) => ({
      probePlayedByDt: { ...s.probePlayedByDt, [dtId]: played },
    })),

  clearAgentPlanOverrides: () =>
    set({
      agentHighlightDtIds: [],
      agentQueueOverride: null,
      agentQueueSummary: null,
      agentPerturbDraft: null,
    }),

  applyAgentUiIntent: (intent: AgentUiIntent | null, opts?: { autoNavigate?: boolean }) =>
    set(() => {
      if (!intent) return {};
      if (intent.reset_plan) {
        return {
          agentHighlightDtIds: [],
          agentQueueOverride: null,
          agentQueueSummary: null,
          agentPerturbDraft: null,
        };
      }
      const next: Partial<AppState> = {
        agentHighlightDtIds: intent.highlight_dt_ids ?? [],
      };
      if (intent.queue_override) {
        next.agentQueueOverride = intent.queue_override;
        next.agentQueueSummary = intent.queue_summary ?? null;
        next.queueOpen = true;
      }
      if (intent.perturb_params) {
        next.agentPerturbDraft = intent.perturb_params;
      }
      if (opts?.autoNavigate !== false) {
        let targetPath: string | null = null;
        if (intent.queue_override) targetPath = "/app";
        else if (intent.perturb_params) targetPath = "/app/lab";
        else if (intent.view === "unit" && intent.dt_id) {
          targetPath = `/app/transformer/${encodeURIComponent(intent.dt_id)}`;
        } else if (intent.view === "proof") {
          targetPath = "/app/proof";
        }
        if (targetPath) {
          if (typeof window !== "undefined" && window.location.pathname !== targetPath) {
            window.history.pushState(null, "", targetPath);
          }
          next.route = parseRoute(targetPath);
        }
      }
      return next;
    }),
}));
