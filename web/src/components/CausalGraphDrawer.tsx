import * as Dialog from "@radix-ui/react-dialog";
import { AlertCircle, GitBranch, HelpCircle, Lock, X } from "lucide-react";
import { getCausalGraph } from "@/lib/api";
import { HEAT_AMBER, SAFE_TEAL } from "@/lib/heatColor";
import { EDGE_STATUS_LABELS, formatGraphNode } from "@/lib/labels";
import { useAppStore } from "@/store/useAppStore";
import type { EdgeStatus } from "@/types/api";

interface CausalGraphDrawerProps {
  isCannotTell: boolean;
  probePlayed: boolean;
}

const SELECTED_NODES: ReadonlyArray<{
  id: string;
  label: string;
  x: number;
  y: number;
}> = [
  { id: "ambient_c", label: "Ambient", x: 64, y: 38 },
  { id: "load_current_k_eff", label: "Load K_eff", x: 64, y: 112 },
  { id: "imbalance", label: "Phase skew", x: 64, y: 186 },
  { id: "neutral_current", label: "Neutral I_n", x: 196, y: 186 },
  { id: "voltage_sag", label: "V sag", x: 196, y: 112 },
  { id: "physics_theta_o_c", label: "Top oil", x: 320, y: 56 },
  { id: "physics_theta_h_c", label: "Hot-spot", x: 438, y: 92 },
  { id: "latent_moisture", label: "Moisture", x: 320, y: 186 },
];

const STATUS_META: Record<
  EdgeStatus,
  { Icon: typeof Lock; chip: string; prov: string; color: string }
> = {
  PHYSICS_FIXED: { Icon: Lock, chip: EDGE_STATUS_LABELS.PHYSICS_FIXED, prov: "MEASURED", color: SAFE_TEAL },
  DISCOVERED: { Icon: GitBranch, chip: EDGE_STATUS_LABELS.DISCOVERED, prov: "MEASURED", color: "#EDEDEF" },
  UNVERIFIED_PRIOR: { Icon: AlertCircle, chip: EDGE_STATUS_LABELS.UNVERIFIED_PRIOR, prov: "SCENARIO", color: "#8B8B94" },
  FLAGGED_LATENT: { Icon: HelpCircle, chip: EDGE_STATUS_LABELS.FLAGGED_LATENT, prov: "SCENARIO", color: HEAT_AMBER },
};

export function CausalGraphDrawer({ isCannotTell, probePlayed }: CausalGraphDrawerProps) {
  const open = useAppStore((s) => s.causalDrawerOpen);
  const setOpen = useAppStore((s) => s.setCausalDrawerOpen);

  const graph = getCausalGraph();
  const nodeMap = new Map(SELECTED_NODES.map((n) => [n.id, n]));

  // Keep <= 8 core nodes and project relevant edges + explicit FLAGGED_LATENT moisture edge
  const displayedEdges = [
    ...graph.edges.filter((e) => nodeMap.has(e.source) && nodeMap.has(e.target)),
    {
      source: "latent_moisture",
      target: "physics_theta_h_c",
      lag: 0,
      edge_mark: "-->",
      status: (isCannotTell && !probePlayed ? "FLAGGED_LATENT" : "UNVERIFIED_PRIOR") as EdgeStatus,
      bootstrap_freq: 0,
      mean_effect: null,
      rationale: "Unobserved internal defect requires diagnostic probe when flagged.",
    },
  ].slice(0, 10);

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-bg0 opacity-75" />
        <Dialog.Content className="fixed right-0 top-0 bottom-0 z-50 w-[94vw] max-w-[540px] bg-bg1 hairline-l flex flex-col">
          <div className="px-5 py-4 hairline-b flex items-center justify-between">
            <div>
              <Dialog.Title className="text-15 font-medium text-ink-primary">
                Why this happens
              </Dialog.Title>
              <div className="flex items-center gap-2 mt-1">
                <span
                  className="text-12 text-ink-secondary"
                  title={graph.method_used}
                >
                  Heat physics + data links
                </span>
                <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary">
                  {graph.provenance}
                </span>
              </div>
            </div>
            <Dialog.Close asChild>
              <button
                type="button"
                className="p-1.5 rounded-sm6 text-ink-secondary hover:bg-bg2"
                aria-label="Close causal drawer"
              >
                <X strokeWidth={1.5} className="w-4 h-4" />
              </button>
            </Dialog.Close>
          </div>

          <div className="p-5 flex-1 overflow-y-auto space-y-5">
            {/* Compact 8-node SVG graph */}
            <div className="rounded-lg10 bg-bg0 hairline p-3">
              <svg viewBox="0 0 510 230" className="w-full h-auto">
                {displayedEdges.map((edge, idx) => {
                  const s = nodeMap.get(edge.source);
                  const t = nodeMap.get(edge.target);
                  if (!s || !t) return null;
                  const meta = STATUS_META[edge.status];
                  const dashed =
                    edge.status === "UNVERIFIED_PRIOR" || edge.status === "FLAGGED_LATENT";
                  return (
                    <line
                      key={`${edge.source}-${edge.target}-${idx}`}
                      x1={s.x}
                      y1={s.y}
                      x2={t.x}
                      y2={t.y}
                      stroke={meta.color}
                      strokeOpacity={edge.status === "UNVERIFIED_PRIOR" ? 0.55 : 0.85}
                      strokeWidth={edge.status === "PHYSICS_FIXED" ? 1.75 : 1.25}
                      strokeDasharray={dashed ? "4 4" : undefined}
                    />
                  );
                })}

                {SELECTED_NODES.map((n) => (
                  <g key={n.id} transform={`translate(${n.x - 46}, ${n.y - 14})`}>
                    <rect
                      width="92"
                      height="28"
                      rx="6"
                      fill="var(--bg2)"
                      stroke={
                        n.id === "latent_moisture" && isCannotTell && !probePlayed
                          ? HEAT_AMBER
                          : "var(--border-strong)"
                      }
                      strokeWidth={1}
                    />
                    <text
                      x="46"
                      y="17"
                      textAnchor="middle"
                      fill="var(--text-primary)"
                      fontSize="11"
                      fontFamily="'Geist Variable', sans-serif"
                    >
                      {n.label}
                    </text>
                  </g>
                ))}
              </svg>
            </div>

            {/* Edge-status legend & provenance chips */}
            <div className="space-y-2">
              <div className="text-12 text-ink-tertiary">Evidence source</div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {(Object.keys(STATUS_META) as EdgeStatus[]).map((st) => {
                  const { Icon, chip, prov, color } = STATUS_META[st];
                  return (
                    <div
                      key={st}
                      title={st}
                      className="px-3 py-2 rounded-sm6 bg-bg0 hairline flex items-center justify-between gap-2"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <Icon strokeWidth={1.5} className="w-3.5 h-3.5 shrink-0" style={{ color }} />
                        <span className="text-12 text-ink-primary truncate">{chip}</span>
                      </div>
                      <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary shrink-0">
                        {prov}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Active edge details */}
            <div className="space-y-2">
              <div className="text-12 text-ink-tertiary">Heat & load links</div>
              <div className="space-y-1.5">
                {displayedEdges.map((edge, idx) => {
                  const meta = STATUS_META[edge.status];
                  const Icon = meta.Icon;
                  return (
                    <div
                      key={`${edge.source}-${edge.target}-row-${idx}`}
                      title={`${edge.source} -> ${edge.target}`}
                      className="px-3 py-2 rounded-sm6 bg-bg0 hairline flex items-center justify-between gap-2"
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        <Icon strokeWidth={1.5} className="w-3.5 h-3.5 shrink-0" style={{ color: meta.color }} />
                        <span className="text-12 text-ink-primary truncate">
                          {`${formatGraphNode(edge.source)} → ${formatGraphNode(edge.target)}`}
                        </span>
                      </div>
                      <span className="mono-num text-12 text-ink-secondary shrink-0 whitespace-nowrap">
                        {edge.bootstrap_freq > 0
                          ? `${Math.round(edge.bootstrap_freq * 100)}%`
                          : meta.prov}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
