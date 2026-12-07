import * as Tooltip from "@radix-ui/react-tooltip";
import {
  Activity,
  BarChart3,
  Flame,
  HelpCircle,
  Moon,
  Search,
  SlidersHorizontal,
  Sun,
  Swords,
  Thermometer,
} from "lucide-react";
import type { ReactNode } from "react";
import { BRAND } from "@/brand";
import { useAppStore, type NavSection } from "@/store/useAppStore";
import type { DataSourceMode } from "@/types/api";

interface AppShellProps {
  children: ReactNode;
  rightPanel?: ReactNode;
  sourceMode: DataSourceMode;
}

const NAV_ITEMS: ReadonlyArray<{
  id: NavSection;
  label: string;
  path: string;
  Icon: typeof Activity;
}> = [
  { id: "tonight", label: "Tonight", path: "/app", Icon: Activity },
  { id: "duel", label: "Duel", path: "/app/duel", Icon: Swords },
  { id: "proof", label: "Proof", path: "/app/proof", Icon: BarChart3 },
  { id: "lab", label: "Lab", path: "/app/lab", Icon: SlidersHorizontal },
];

export function AppShell({ children, rightPanel, sourceMode }: AppShellProps) {
  const route = useAppStore((s) => s.route);
  const navigate = useAppStore((s) => s.navigate);
  const theme = useAppStore((s) => s.theme);
  const toggleTheme = useAppStore((s) => s.toggleTheme);
  const heatVision = useAppStore((s) => s.heatVision);
  const setHeatVision = useAppStore((s) => s.setHeatVision);
  const setCommandOpen = useAppStore((s) => s.setCommandOpen);
  const setShortcutsOpen = useAppStore((s) => s.setShortcutsOpen);

  const isMac =
    typeof navigator !== "undefined" && /Mac|iPod|iPhone|iPad/.test(navigator.platform);
  const paletteShortcut = isMac ? "⌘K" : "Ctrl+K";

  return (
    <Tooltip.Provider delayDuration={180}>
      <div className="h-screen w-screen flex overflow-hidden bg-bg0 text-ink-primary">
        {/* 56px Left Icon Rail */}
        <aside className="w-[56px] shrink-0 bg-bg1 hairline-r flex flex-col items-center justify-between py-3">
          <div className="flex flex-col items-center gap-3">
            <button
              type="button"
              onClick={() => navigate("/")}
              className="w-9 h-9 rounded-sm6 bg-bg2 hairline flex items-center justify-center text-heat-amber hover:border-ink-secondary transition-colors"
              aria-label={BRAND.name}
            >
              <Flame strokeWidth={1.5} className="w-4 h-4" />
            </button>

            <nav className="flex flex-col items-center gap-1.5 mt-2" aria-label="Primary navigation">
              {NAV_ITEMS.map(({ id, label, path, Icon }) => {
                const active = route.section === id;
                return (
                  <Tooltip.Root key={id}>
                    <Tooltip.Trigger asChild>
                      <button
                        type="button"
                        onClick={() => navigate(path)}
                        aria-label={label}
                        className={`w-9 h-9 rounded-sm6 flex items-center justify-center transition-colors ${
                          active
                            ? "bg-bg2 hairline text-ink-primary"
                            : "text-ink-tertiary hover:text-ink-primary hover:bg-bg2"
                        }`}
                      >
                        <Icon strokeWidth={1.5} className="w-4 h-4" />
                      </button>
                    </Tooltip.Trigger>
                    <Tooltip.Portal>
                      <Tooltip.Content
                        side="right"
                        sideOffset={8}
                        className="z-50 px-2.5 py-1 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary"
                      >
                        {label}
                      </Tooltip.Content>
                    </Tooltip.Portal>
                  </Tooltip.Root>
                );
              })}
            </nav>
          </div>

          <div className="flex flex-col items-center gap-1.5">
            <Tooltip.Root>
              <Tooltip.Trigger asChild>
                <button
                  type="button"
                  onPointerDown={() => setHeatVision(true)}
                  onPointerUp={() => setHeatVision(false)}
                  onPointerLeave={() => setHeatVision(false)}
                  aria-label="Heat vision"
                  className={`w-9 h-9 rounded-sm6 flex items-center justify-center transition-colors ${
                    heatVision
                      ? "bg-bg2 border border-heat-amber text-heat-amber"
                      : "text-ink-tertiary hover:text-ink-primary hover:bg-bg2"
                  }`}
                >
                  <Thermometer strokeWidth={1.5} className="w-4 h-4" />
                </button>
              </Tooltip.Trigger>
              <Tooltip.Portal>
                <Tooltip.Content
                  side="right"
                  sideOffset={8}
                  className="z-50 px-2.5 py-1 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary"
                >
                  Hold Shift · Heat vision
                </Tooltip.Content>
              </Tooltip.Portal>
            </Tooltip.Root>

            <Tooltip.Root>
              <Tooltip.Trigger asChild>
                <button
                  type="button"
                  onClick={toggleTheme}
                  aria-label="Toggle theme"
                  className="w-9 h-9 rounded-sm6 flex items-center justify-center text-ink-tertiary hover:text-ink-primary hover:bg-bg2 transition-colors"
                >
                  {theme === "dark" ? (
                    <Sun strokeWidth={1.5} className="w-4 h-4" />
                  ) : (
                    <Moon strokeWidth={1.5} className="w-4 h-4" />
                  )}
                </button>
              </Tooltip.Trigger>
              <Tooltip.Portal>
                <Tooltip.Content
                  side="right"
                  sideOffset={8}
                  className="z-50 px-2.5 py-1 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary"
                >
                  {theme === "dark" ? "Warm paper mode" : "Dark lab mode"}
                </Tooltip.Content>
              </Tooltip.Portal>
            </Tooltip.Root>

            <Tooltip.Root>
              <Tooltip.Trigger asChild>
                <button
                  type="button"
                  onClick={() => setShortcutsOpen(true)}
                  aria-label="Keyboard shortcuts"
                  className="w-9 h-9 rounded-sm6 flex items-center justify-center text-ink-tertiary hover:text-ink-primary hover:bg-bg2 transition-colors"
                >
                  <HelpCircle strokeWidth={1.5} className="w-4 h-4" />
                </button>
              </Tooltip.Trigger>
              <Tooltip.Portal>
                <Tooltip.Content
                  side="right"
                  sideOffset={8}
                  className="z-50 px-2.5 py-1 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary"
                >
                  Shortcuts (?)
                </Tooltip.Content>
              </Tooltip.Portal>
            </Tooltip.Root>
          </div>
        </aside>

        {/* Center Workspace */}
        <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
          <header className="h-[44px] shrink-0 px-3 sm:px-4 flex items-center justify-between gap-2 hairline-b bg-bg0">
            <div className="flex items-center gap-2 sm:gap-3 min-w-0">
              <button
                type="button"
                onClick={() => navigate("/")}
                className="text-15 font-medium tracking-tight text-ink-primary hover:text-ink-secondary transition-colors whitespace-nowrap shrink-0"
              >
                {BRAND.name}
              </button>
              <span className="hidden sm:inline text-12 text-ink-tertiary">/</span>
              <span className="hidden sm:inline mono-num text-12 text-ink-secondary truncate">
                {route.dtId ? route.dtId : route.section}
              </span>
              {heatVision && (
                <span className="px-2 py-0.5 rounded-sm6 bg-bg2 border border-heat-amber text-12 text-heat-amber whitespace-nowrap shrink-0">
                  Heat Vision
                </span>
              )}
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setCommandOpen(true)}
                className="h-7 px-2.5 rounded-sm6 bg-bg1 hairline flex items-center gap-2 text-12 text-ink-secondary hover:text-ink-primary hover:bg-bg2 transition-colors whitespace-nowrap shrink-0"
              >
                <Search strokeWidth={1.5} className="w-3.5 h-3.5 shrink-0" />
                <span>Jump</span>
                <kbd className="hidden sm:inline mono-num text-ink-tertiary">{paletteShortcut}</kbd>
              </button>
              <span className="h-7 px-2.5 rounded-sm6 bg-bg1 hairline inline-flex items-center gap-1.5 text-12 text-ink-secondary whitespace-nowrap shrink-0">
                <span
                  className="w-1.5 h-1.5 rounded-full shrink-0"
                  style={{
                    backgroundColor: sourceMode === "live" ? "#5FB8A6" : "#F2B84B",
                  }}
                />
                <span>{sourceMode === "live" ? "Live API" : "Offline bundle"}</span>
              </span>
            </div>
          </header>

          <div className="flex-1 min-h-0 flex overflow-hidden">
            <main className="flex-1 min-w-0 overflow-y-auto overflow-x-hidden relative bg-bg0">
              {children}
            </main>
            {rightPanel && (
              <aside className="w-full max-w-[360px] shrink-0 bg-bg1 hairline-l overflow-y-auto hidden lg:block">
                {rightPanel}
              </aside>
            )}
          </div>
        </div>
      </div>
    </Tooltip.Provider>
  );
}
