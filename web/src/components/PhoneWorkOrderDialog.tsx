import * as Dialog from "@radix-ui/react-dialog";
import { ExternalLink, QrCode, X } from "lucide-react";
import QRCode from "qrcode";
import { useEffect, useState } from "react";
import { useAppStore } from "@/store/useAppStore";

interface PhoneWorkOrderDialogProps {
  dtId: string;
}

function getDefaultPublicOrigin(): string {
  const configured = import.meta.env.VITE_PUBLIC_ORIGIN as string | undefined;
  if (configured && configured.trim().length > 0) {
    return configured.trim().replace(/\/+$/, "");
  }
  if (typeof window !== "undefined" && window.location?.origin) {
    return window.location.origin.replace(/\/+$/, "");
  }
  return "";
}

export function PhoneWorkOrderDialog({ dtId }: PhoneWorkOrderDialogProps) {
  const navigate = useAppStore((s) => s.navigate);
  const [open, setOpen] = useState(false);
  const [originInput, setOriginInput] = useState<string>(getDefaultPublicOrigin);
  const [svgMarkup, setSvgMarkup] = useState<string>("");

  const cleanOrigin = originInput.trim().replace(/\/+$/, "");
  const workOrderPath = `/workorder/${encodeURIComponent(dtId)}`;
  const targetUrl = cleanOrigin ? `${cleanOrigin}${workOrderPath}` : workOrderPath;
  const isLocalHost =
    /(?:localhost|127\.0\.0\.1|0\.0\.0\.0)/i.test(cleanOrigin);

  useEffect(() => {
    if (!open) return;
    let active = true;
    QRCode.toString(targetUrl, {
      type: "svg",
      margin: 1,
      width: 196,
      color: { dark: "#EDEDEF", light: "#111113" },
    })
      .then((svg) => {
        if (active) setSvgMarkup(svg);
      })
      .catch(() => {
        if (active) setSvgMarkup("");
      });
    return () => {
      active = false;
    };
  }, [open, targetUrl]);

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Trigger asChild>
        <button
          type="button"
          className="h-8 px-2.5 rounded-sm6 bg-bg1 hairline inline-flex items-center gap-1.5 text-12 text-ink-primary hover:bg-bg2 transition-colors whitespace-nowrap"
        >
          <QrCode strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
          <span>Phone WO</span>
        </button>
      </Dialog.Trigger>

      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/70" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 -translate-x-1/2 -translate-y-1/2 w-[92vw] max-w-[380px] rounded-lg10 bg-bg1 hairline p-5 space-y-4 focus:outline-none">
          <div className="flex items-center justify-between gap-3">
            <div>
              <Dialog.Title className="text-15 font-medium text-ink-primary">
                Lineman mobile card
              </Dialog.Title>
              <Dialog.Description className="mono-num text-12 text-ink-tertiary">
                {dtId}
              </Dialog.Description>
            </div>
            <Dialog.Close asChild>
              <button
                type="button"
                aria-label="Close dialog"
                className="w-7 h-7 rounded-sm6 bg-bg2 hairline inline-flex items-center justify-center text-ink-secondary hover:text-ink-primary"
              >
                <X strokeWidth={1.5} className="w-3.5 h-3.5" />
              </button>
            </Dialog.Close>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="phone-wo-origin"
              className="block text-12 text-ink-secondary"
            >
              Base URL
            </label>
            <input
              id="phone-wo-origin"
              type="url"
              value={originInput}
              onChange={(e) => setOriginInput(e.target.value)}
              placeholder="https://your-deploy.vercel.app"
              className="w-full h-8 px-2.5 rounded-sm6 bg-bg0 hairline mono-num text-12 text-ink-primary focus:outline-none focus:border-ink-secondary"
            />
            {isLocalHost && (
              <div className="text-12 text-heat-amber">
                Use HTTPS deploy URL for mobile data
              </div>
            )}
          </div>

          <div className="flex flex-col items-center gap-2 py-1">
            {svgMarkup ? (
              <div
                className="rounded-sm6 bg-bg1 hairline p-2 inline-flex items-center justify-center"
                // Safe local QR SVG generated synchronously by qrcode package
                dangerouslySetInnerHTML={{ __html: svgMarkup }}
              />
            ) : (
              <div className="w-[212px] h-[212px] rounded-sm6 bg-bg2 hairline animate-pulse" />
            )}
            <div className="w-full mono-num text-12 text-ink-tertiary truncate text-center">
              {targetUrl}
            </div>
          </div>

          <div className="flex items-center justify-end gap-2 pt-2 hairline-t">
            <Dialog.Close asChild>
              <button
                type="button"
                className="h-8 px-3 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary hover:text-ink-primary"
              >
                Close
              </button>
            </Dialog.Close>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                navigate(workOrderPath);
              }}
              className="h-8 px-3 rounded-sm6 bg-bg2 border border-ink-primary inline-flex items-center gap-1.5 text-12 text-ink-primary hover:bg-bg0 transition-colors"
            >
              <ExternalLink strokeWidth={1.5} className="w-3.5 h-3.5 text-heat-amber" />
              <span>Open</span>
            </button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
