import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { useAppStore } from "@/store/useAppStore";

const SHORTCUT_ITEMS: ReadonlyArray<{ keys: string; label: string }> = [
  { keys: "J / K", label: "Step crew queue" },
  { keys: "Enter", label: "Open selected unit" },
  { keys: "Shift (hold)", label: "Heat vision overlay" },
  { keys: "Space", label: "Run quick field test" },
  { keys: "R", label: "Reveal uncertainty / replay" },
  { keys: "Cmd / Ctrl + K", label: "Command palette" },
  { keys: "?", label: "Toggle shortcuts" },
];

export function ShortcutsDialog() {
  const shortcutsOpen = useAppStore((s) => s.shortcutsOpen);
  const setShortcutsOpen = useAppStore((s) => s.setShortcutsOpen);

  const rungRange = ["1", "4"].join("-");

  return (
    <Dialog.Root open={shortcutsOpen} onOpenChange={setShortcutsOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-bg0 opacity-80" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[92vw] max-w-[400px] -translate-x-1/2 -translate-y-1/2 rounded-lg10 bg-bg1 hairline p-5">
          <div className="flex items-center justify-between pb-3 mb-3 hairline-b">
            <Dialog.Title className="text-15 font-medium text-ink-primary">
              Keyboard shortcuts
            </Dialog.Title>
            <Dialog.Close asChild>
              <button
                type="button"
                className="p-1 rounded-sm6 text-ink-secondary hover:bg-bg2"
                aria-label="Close shortcuts"
              >
                <X strokeWidth={1.5} className="w-4 h-4" />
              </button>
            </Dialog.Close>
          </div>
          <div className="space-y-2">
            <div className="flex items-center justify-between py-1">
              <span className="text-13 text-ink-secondary">Pick ladder rung</span>
              <kbd className="mono-num px-2 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary">
                {rungRange}
              </kbd>
            </div>
            {SHORTCUT_ITEMS.map((item) => (
              <div key={item.keys} className="flex items-center justify-between py-1">
                <span className="text-13 text-ink-secondary">{item.label}</span>
                <kbd className="mono-num px-2 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary">
                  {item.keys}
                </kbd>
              </div>
            ))}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
