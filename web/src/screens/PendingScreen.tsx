import { useAppStore } from "@/store/useAppStore";

interface PendingScreenProps {
  title: string;
}

export function PendingScreen({ title }: PendingScreenProps) {
  const navigate = useAppStore((s) => s.navigate);

  return (
    <div className="h-full w-full flex flex-col items-center justify-center p-8 text-center">
      <div className="max-w-[340px] rounded-lg10 bg-bg1 hairline p-6 space-y-3">
        <div className="text-20 font-medium text-ink-primary">{title}</div>
        <div className="text-13 text-ink-secondary">Scheduled next phase</div>
        <button
          type="button"
          onClick={() => navigate("/")}
          className="px-3 py-1.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary hover:border-ink-secondary transition-colors"
        >
          Back to Tonight
        </button>
      </div>
    </div>
  );
}
