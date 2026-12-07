import * as Dialog from "@radix-ui/react-dialog";
import { Command } from "cmdk";
import { Search, X } from "lucide-react";
import { heatColorForTemp } from "@/lib/heatColor";
import { SCENARIO_LABELS } from "@/lib/labels";
import { useAppStore } from "@/store/useAppStore";
import type { FleetTransformer } from "@/types/api";

interface CommandPaletteProps {
  transformers: FleetTransformer[];
}

export function CommandPalette({ transformers }: CommandPaletteProps) {
  const commandOpen = useAppStore((s) => s.commandOpen);
  const setCommandOpen = useAppStore((s) => s.setCommandOpen);
  const navigate = useAppStore((s) => s.navigate);
  const toggleTheme = useAppStore((s) => s.toggleTheme);
  const setShortcutsOpen = useAppStore((s) => s.setShortcutsOpen);

  const priorityFirst = [...transformers].sort((a, b) => {
    const aScen = a.dt_id.startsWith("DT-SCEN-") ? 0 : 1;
    const bScen = b.dt_id.startsWith("DT-SCEN-") ? 0 : 1;
    if (aScen !== bScen) return aScen - bScen;
    return b.inferred_hotspot_c - a.inferred_hotspot_c;
  });

  return (
    <Dialog.Root open={commandOpen} onOpenChange={setCommandOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-bg0 opacity-80" />
        <Dialog.Content className="fixed left-1/2 top-[18%] z-50 w-[92vw] max-w-[520px] -translate-x-1/2 rounded-lg10 bg-bg1 hairline overflow-hidden">
          <Dialog.Title className="sr-only">Command palette</Dialog.Title>
          <Command className="flex flex-col bg-bg1 text-ink-primary">
            <div className="flex items-center gap-2 px-3 py-2.5 hairline-b">
              <Search strokeWidth={1.5} className="w-4 h-4 text-ink-secondary shrink-0" />
              <Command.Input
                autoFocus
                placeholder="Jump to transformer or view..."
                className="w-full bg-transparent text-13 text-ink-primary placeholder:text-ink-tertiary outline-none"
              />
              <button
                type="button"
                onClick={() => setCommandOpen(false)}
                className="p-1 rounded-sm6 text-ink-secondary hover:bg-bg2"
                aria-label="Close palette"
              >
                <X strokeWidth={1.5} className="w-4 h-4" />
              </button>
            </div>
            <Command.List className="max-h-[340px] overflow-y-auto p-1.5">
              <Command.Empty className="py-6 text-center text-12 text-ink-tertiary">
                No matching transformer
              </Command.Empty>

              <Command.Group heading="Views" className="px-2 py-1 text-12 text-ink-tertiary">
                <Command.Item
                  value="view landing overview"
                  onSelect={() => {
                    navigate("/");
                    setCommandOpen(false);
                  }}
                  className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                >
                  <span>Overview landing</span>
                  <span className="mono-num text-12 text-ink-tertiary">/</span>
                </Command.Item>
                <Command.Item
                  value="view tonight fleet"
                  onSelect={() => {
                    navigate("/app");
                    setCommandOpen(false);
                  }}
                  className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                >
                  <span>Tonight fleet</span>
                  <span className="mono-num text-12 text-ink-tertiary">/app</span>
                </Command.Item>
                <Command.Item
                  value="view duel"
                  onSelect={() => {
                    navigate("/app/duel");
                    setCommandOpen(false);
                  }}
                  className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                >
                  <span>The Duel</span>
                  <span className="mono-num text-12 text-ink-tertiary">/app/duel</span>
                </Command.Item>
                <Command.Item
                  value="view proof benchmark"
                  onSelect={() => {
                    navigate("/app/proof");
                    setCommandOpen(false);
                  }}
                  className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                >
                  <span>Proof and losses</span>
                  <span className="mono-num text-12 text-ink-tertiary">/app/proof</span>
                </Command.Item>
                <Command.Item
                  value="view break it lab"
                  onSelect={() => {
                    navigate("/app/lab");
                    setCommandOpen(false);
                  }}
                  className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                >
                  <span>Break-It Lab</span>
                  <span className="mono-num text-12 text-ink-tertiary">/app/lab</span>
                </Command.Item>
                <Command.Item
                  value="toggle theme light dark"
                  onSelect={() => {
                    toggleTheme();
                    setCommandOpen(false);
                  }}
                  className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                >
                  <span>Switch theme</span>
                  <span className="text-12 text-ink-tertiary">Dark / Paper</span>
                </Command.Item>
                <Command.Item
                  value="keyboard shortcuts help"
                  onSelect={() => {
                    setCommandOpen(false);
                    setShortcutsOpen(true);
                  }}
                  className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                >
                  <span>Keyboard shortcuts</span>
                  <span className="mono-num text-12 text-ink-tertiary">?</span>
                </Command.Item>
              </Command.Group>

              <Command.Group heading="Transformers" className="px-2 pt-2 pb-1 text-12 text-ink-tertiary">
                {priorityFirst.slice(0, 40).map((t) => (
                  <Command.Item
                    key={t.dt_id}
                    value={`${t.dt_id} ${t.scenario_tag ?? ""} ${t.risk_status}`}
                    onSelect={() => {
                      navigate(`/app/transformer/${encodeURIComponent(t.dt_id)}`);
                      setCommandOpen(false);
                    }}
                    className="flex items-center justify-between px-2.5 py-2 rounded-sm6 text-13 text-ink-primary cursor-pointer aria-selected:bg-bg2"
                  >
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ backgroundColor: heatColorForTemp(t.inferred_hotspot_c) }}
                      />
                      <span className="mono-num truncate">{t.dt_id}</span>
                      {t.scenario_tag && (
                        <span className="text-12 text-ink-tertiary truncate">
                          {SCENARIO_LABELS[t.scenario_tag] ?? t.scenario_tag.replace(/_/g, " ")}
                        </span>
                      )}
                    </div>
                    <span className="mono-num text-12 text-ink-secondary shrink-0">
                      {`${t.inferred_hotspot_c.toFixed(1)} °C`}
                    </span>
                  </Command.Item>
                ))}
              </Command.Group>
            </Command.List>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
