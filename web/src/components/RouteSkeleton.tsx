import { RotateCcw } from "lucide-react";

export function RouteSkeleton({ label }: { label?: string }) {
  return (
    <div className="h-full w-full p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div className="h-8 w-44 rounded-sm6 bg-bg1 hairline animate-pulse" />
        <div className="h-8 w-28 rounded-sm6 bg-bg1 hairline animate-pulse" />
      </div>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="h-28 rounded-lg10 bg-bg1 hairline animate-pulse" />
        <div className="h-28 rounded-lg10 bg-bg1 hairline animate-pulse" />
        <div className="h-28 rounded-lg10 bg-bg1 hairline animate-pulse" />
      </div>
      <div className="h-64 rounded-lg10 bg-bg1 hairline animate-pulse" />
      {label && <div className="text-12 text-ink-tertiary">{label}</div>}
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry: () => void;
}) {
  return (
    <div className="h-full w-full flex items-center justify-center p-6">
      <div className="max-w-[340px] rounded-lg10 bg-bg1 hairline p-5 space-y-3 text-center">
        <div className="text-15 font-medium text-ink-primary">{message}</div>
        <button
          type="button"
          onClick={onRetry}
          className="h-8 px-3 rounded-sm6 bg-bg2 border border-ink-primary inline-flex items-center gap-2 text-12 text-ink-primary hover:bg-bg0 transition-colors"
        >
          <RotateCcw strokeWidth={1.5} className="w-3.5 h-3.5" />
          <span>Try again</span>
        </button>
      </div>
    </div>
  );
}
