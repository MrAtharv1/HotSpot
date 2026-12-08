import * as Dialog from "@radix-ui/react-dialog";
import { Command } from "cmdk";
import { ArrowRight, Check, CornerDownLeft, Search, ShieldAlert, X } from "lucide-react";
import { useState } from "react";
import { approveAgentProposal, askAgent } from "@/lib/api";
import { formatCurrencyInr, heatColorForTemp } from "@/lib/heatColor";
import { SCENARIO_LABELS } from "@/lib/labels";
import { useAppStore } from "@/store/useAppStore";
import type { AgentTurnResponse, FleetTransformer } from "@/types/api";

interface CommandPaletteProps {
  transformers: FleetTransformer[];
}

interface StarterChip {
  label: string;
  query: string;
}

const STARTER_CHIPS: readonly StarterChip[] = [
  {
    label: "Tonight's dispatch triage",
    query: "Which transformers need dispatch action tonight?",
  },
  {
    label: "16h plan (no curtailment)",
    query: "Plan tonight with 16 crew-hours without doing peak load curtailment.",
  },
  {
    label: "Check moisture uncertainty",
    query: "Investigate DT-SCEN-MOISTURE: does meter data prove wet paper insulation?",
  },
  {
    label: "Draft SHAP work order",
    query: "Draft a lineman work order for DT-SCEN-SHAP for my approval.",
  },
];

function isDirectUnitOrViewCommand(input: string): boolean {
  const q = input.trim();
  if (!q) return true;
  if (/^DT-(?:SCEN-[A-Z0-9]+|\d{1,4})$/i.test(q)) return true;
  return /^(view|overview|tonight|duel|proof|lab|theme|shortcuts?)$/i.test(q);
}

export function CommandPalette({ transformers }: CommandPaletteProps) {
  const commandOpen = useAppStore((s) => s.commandOpen);
  const setCommandOpen = useAppStore((s) => s.setCommandOpen);
  const navigate = useAppStore((s) => s.navigate);
  const toggleTheme = useAppStore((s) => s.toggleTheme);
  const setShortcutsOpen = useAppStore((s) => s.setShortcutsOpen);
  const applyAgentUiIntent = useAppStore((s) => s.applyAgentUiIntent);
  const clearAgentPlanOverrides = useAppStore((s) => s.clearAgentPlanOverrides);
  const hasQueueOverride = useAppStore((s) => s.agentQueueOverride !== null);

  const [queryText, setQueryText] = useState("");
  const [asking, setAsking] = useState(false);
  const [approving, setApproving] = useState(false);
  const [agentError, setAgentError] = useState<string | null>(null);
  const [turn, setTurn] = useState<AgentTurnResponse | null>(null);

  const priorityFirst = [...transformers].sort((a, b) => {
    const aScen = a.dt_id.startsWith("DT-SCEN-") ? 0 : 1;
    const bScen = b.dt_id.startsWith("DT-SCEN-") ? 0 : 1;
    if (aScen !== bScen) return aScen - bScen;
    return b.inferred_hotspot_c - a.inferred_hotspot_c;
  });

  async function submitAgentQuery(raw: string) {
    const q = raw.trim();
    if (!q || asking) return;
    setAsking(true);
    setAgentError(null);
    try {
      const { data } = await askAgent(q);
      setTurn(data);
      const hasProposal = data.proposed_action !== null;
      applyAgentUiIntent(data.ui_intent, { autoNavigate: !hasProposal });
    } catch {
      setAgentError("Dispatch agent request timed out or failed.");
    } finally {
      setAsking(false);
    }
  }

  async function handleApproval(approve: boolean) {
    if (!turn?.proposed_action || approving) return;
    setApproving(true);
    try {
      const { data } = await approveAgentProposal(turn.proposed_action.proposal_id, approve);
      setTurn((prev) => (prev ? { ...prev, proposed_action: data.proposal } : prev));
      if (approve) {
        navigate(`/workorder/${encodeURIComponent(data.proposal.dt_id)}`);
        setCommandOpen(false);
      }
    } catch {
      setAgentError("Failed to record work-order approval.");
    } finally {
      setApproving(false);
    }
  }

  const traceLabel = turn
    ? [
        turn.steps.length > 0
          ? turn.steps.map((s) => s.label).join(" -> ")
          : turn.status === "refused"
            ? "Out of scope"
            : "Ready",
        `${Math.round(turn.wall_ms)} ms`,
        turn.number_guard_fallback
          ? "Guard fallback"
          : turn.number_guard_passed
            ? "Guard OK"
            : "Guard hold",
      ].join(" · ")
    : "";

  const showNavList = queryText.trim().length === 0 || isDirectUnitOrViewCommand(queryText);

  return (
    <Dialog.Root open={commandOpen} onOpenChange={setCommandOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-bg0 opacity-80" />
        <Dialog.Content className="fixed left-1/2 top-[12%] z-50 w-[94vw] max-w-[600px] -translate-x-1/2 rounded-lg10 bg-bg1 hairline overflow-hidden">
          <Dialog.Title className="sr-only">Command and dispatch agent palette</Dialog.Title>
          <Command
            shouldFilter={showNavList}
            className="flex flex-col bg-bg1 text-ink-primary"
          >
            <div className="flex items-center gap-2 px-3 py-2.5 hairline-b">
              <Search strokeWidth={1.5} className="w-4 h-4 text-ink-secondary shrink-0" />
              <Command.Input
                autoFocus
                value={queryText}
                onValueChange={(v) => setQueryText(v)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !isDirectUnitOrViewCommand(queryText)) {
                    e.preventDefault();
                    void submitAgentQuery(queryText);
                  }
                }}
                placeholder="Ask fleet question, plan crew hours, simulate what-if, or jump..."
                className="w-full bg-transparent text-13 text-ink-primary placeholder:text-ink-tertiary outline-none"
              />
              {queryText.trim().length > 0 && !isDirectUnitOrViewCommand(queryText) && (
                <button
                  type="button"
                  onClick={() => void submitAgentQuery(queryText)}
                  disabled={asking}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm6 bg-bg2 hairline text-12 text-ink-primary hover:border-ink-secondary shrink-0 disabled:opacity-50"
                >
                  <CornerDownLeft strokeWidth={1.5} className="w-3.5 h-3.5" />
                  <span>{asking ? "Running" : "Ask"}</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => setCommandOpen(false)}
                className="p-1 rounded-sm6 text-ink-secondary hover:bg-bg2 shrink-0"
                aria-label="Close palette"
              >
                <X strokeWidth={1.5} className="w-4 h-4" />
              </button>
            </div>

            {/* Starter operator prompts */}
            <div className="px-3 py-2 hairline-b flex flex-wrap items-center gap-1.5 bg-bg1">
              {STARTER_CHIPS.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  onClick={() => {
                    setQueryText(chip.query);
                    void submitAgentQuery(chip.query);
                  }}
                  className="px-2 py-1 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary hover:text-ink-primary transition-colors"
                >
                  {chip.label}
                </button>
              ))}
              {hasQueueOverride && (
                <button
                  type="button"
                  onClick={() => {
                    clearAgentPlanOverrides();
                    setTurn(null);
                  }}
                  className="ml-auto px-2 py-1 rounded-sm6 bg-bg2 hairline text-12 text-heat-amber hover:text-ink-primary"
                >
                  Reset plan
                </button>
              )}
            </div>

            {/* Crisp inline Dispatch Agent response strip (zero chat bubbles) */}
            {(asking || agentError || turn) && (
              <div className="px-3 py-3 hairline-b bg-bg2 space-y-2.5">
                {asking && (
                  <div className="text-12 mono-num text-ink-secondary">
                    Running bounded dispatch tools...
                  </div>
                )}

                {agentError && (
                  <div className="text-12 text-heat-vermilion">{agentError}</div>
                )}

                {turn && !asking && (
                  <>
                    <div className="flex flex-wrap items-center justify-between gap-2 text-12">
                      <span className="mono-num text-ink-tertiary">{traceLabel}</span>
                      <div className="flex items-center gap-1.5">
                        {turn.untrusted_input_detected && (
                          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-sm6 bg-bg1 hairline text-heat-amber text-12">
                            <ShieldAlert strokeWidth={1.5} className="w-3 h-3" />
                            <span>Untrusted note isolated</span>
                          </span>
                        )}
                        <span className="px-1.5 py-0.5 rounded-sm6 bg-bg1 hairline mono-num text-ink-tertiary">
                          {turn.provenance}
                        </span>
                      </div>
                    </div>

                    <p className="text-13 leading-relaxed text-ink-primary">{turn.answer}</p>

                    {(turn.cited_dt_ids.length > 0 || turn.cited_claim_ids.length > 0) && (
                      <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                        {turn.cited_dt_ids.slice(0, 6).map((id) => (
                          <button
                            key={id}
                            type="button"
                            onClick={() => {
                              navigate(`/app/transformer/${encodeURIComponent(id)}`);
                              setCommandOpen(false);
                            }}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-sm6 bg-bg1 hairline mono-num text-12 text-ink-secondary hover:text-ink-primary"
                          >
                            <span>{id}</span>
                            <ArrowRight strokeWidth={1.5} className="w-3 h-3" />
                          </button>
                        ))}
                        {turn.cited_claim_ids.map((cid) => (
                          <button
                            key={cid}
                            type="button"
                            onClick={() => {
                              navigate("/app/proof");
                              setCommandOpen(false);
                            }}
                            className="px-2 py-0.5 rounded-sm6 bg-bg1 hairline mono-num text-12 text-safe-teal hover:text-ink-primary"
                          >
                            {cid}
                          </button>
                        ))}
                      </div>
                    )}

                    {/* HITL Work-Order Approval Card */}
                    {turn.proposed_action && (
                      <div className="p-2.5 rounded-sm6 bg-bg1 hairline space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-13 font-medium text-ink-primary">
                            {turn.proposed_action.title}
                          </span>
                          <span className="mono-num text-12 text-heat-amber">
                            {turn.proposed_action.status}
                          </span>
                        </div>
                        <div className="text-12 text-ink-secondary">
                          {turn.proposed_action.summary}
                        </div>
                        <div className="flex items-center justify-between gap-2 pt-1">
                          <span className="mono-num text-12 text-ink-tertiary">
                            {`${turn.proposed_action.crew_hours}h · ₹${formatCurrencyInr(turn.proposed_action.estimated_cost_inr)}`}
                          </span>
                          {turn.proposed_action.status === "PENDING_APPROVAL" && (
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                disabled={approving}
                                onClick={() => void handleApproval(false)}
                                className="px-2.5 py-1 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary hover:text-ink-primary"
                              >
                                Dismiss
                              </button>
                              <button
                                type="button"
                                disabled={approving}
                                onClick={() => void handleApproval(true)}
                                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm6 bg-bg2 border border-safe-teal text-12 text-safe-teal hover:bg-bg0"
                              >
                                <Check strokeWidth={1.5} className="w-3.5 h-3.5" />
                                <span>Approve &amp; open</span>
                              </button>
                            </div>
                          )}
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            <Command.List className="max-h-[300px] overflow-y-auto p-1.5">
              {showNavList && (
                <Command.Empty className="py-5 text-center text-12 text-ink-tertiary">
                  Press Enter to ask the dispatch agent, or refine transformer ID
                </Command.Empty>
              )}

              {showNavList && (
                <>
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
                </>
              )}
            </Command.List>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
