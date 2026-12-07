import { ArrowRight } from "lucide-react";
import { BRAND } from "@/brand";
import { Claim } from "@/components/Claim";
import { HEAT_AMBER, HEAT_VERMILION, SAFE_TEAL } from "@/lib/heatColor";
import { useAppStore } from "@/store/useAppStore";

export function LandingScreen() {
  const navigate = useAppStore((s) => s.navigate);

  return (
    <div className="min-h-screen bg-bg0 text-ink-primary">
      {/* Top minimal hairline bar */}
      <header className="h-[52px] px-6 flex items-center justify-between hairline-b">
        <span className="text-15 font-medium tracking-tight">{BRAND.name}</span>
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => navigate("/app/proof")}
            className="text-12 text-ink-secondary hover:text-ink-primary transition-colors"
          >
            Proof
          </button>
          <button
            type="button"
            onClick={() => navigate("/app")}
            className="h-8 px-3 rounded-sm6 bg-bg1 hairline text-12 text-ink-primary hover:bg-bg2 transition-colors"
          >
            Control room
          </button>
        </div>
      </header>

      <main className="max-w-[960px] mx-auto px-6 py-16 space-y-24">
        {/* Hero */}
        <section className="grid grid-cols-1 md:grid-cols-12 gap-10 items-center">
          <div className="md:col-span-7 space-y-5">
            <h1 className="text-32 md:text-64 font-medium tracking-tight text-ink-primary">
              See inside every transformer.
            </h1>
            <p className="text-20 text-ink-secondary">No new sensors.</p>
            <div className="pt-2 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => navigate("/app")}
                className="h-10 px-4 rounded-sm6 bg-bg2 border border-ink-primary inline-flex items-center gap-2 text-13 font-medium text-ink-primary hover:bg-bg1 transition-colors"
              >
                <span>Open control room</span>
                <ArrowRight strokeWidth={1.5} className="w-4 h-4 text-heat-amber" />
              </button>
              <button
                type="button"
                onClick={() => navigate("/app/duel")}
                className="h-10 px-4 rounded-sm6 bg-bg1 hairline inline-flex items-center gap-2 text-13 text-ink-primary hover:bg-bg2 transition-colors"
              >
                <span>Play the duel</span>
              </button>
            </div>
          </div>

          {/* Live miniature Heat Vision SVG */}
          <div className="md:col-span-5 rounded-lg10 bg-bg1 hairline p-6 flex items-center justify-center">
            <svg viewBox="0 0 260 180" className="w-full max-w-[260px] h-auto text-ink-secondary">
              <line x1="24" y1="24" x2="236" y2="24" stroke="currentColor" strokeWidth={1.25} opacity={0.4} />
              <line x1="24" y1="156" x2="236" y2="156" stroke="currentColor" strokeWidth={1.25} opacity={0.4} />
              <rect
                x="72"
                y="46"
                width="116"
                height="92"
                rx="4"
                fill={HEAT_VERMILION}
                fillOpacity={0.09}
                stroke="currentColor"
                strokeWidth={1.5}
              />
              {[98, 130, 162].map((bx, i) => (
                <g key={bx}>
                  <rect x={bx - 4} y="34" width="8" height="12" fill="none" stroke="currentColor" strokeWidth={1.25} />
                  <line
                    x1={bx}
                    y1="10"
                    x2={bx}
                    y2="34"
                    stroke={i === 0 ? HEAT_VERMILION : SAFE_TEAL}
                    strokeWidth={i === 0 ? 3 : 1.5}
                    strokeDasharray="4 4"
                    className="phase-pipe-flow"
                  />
                </g>
              ))}
              <circle cx="130" cy="94" r="34" fill={HEAT_AMBER} fillOpacity={0.14} stroke={HEAT_AMBER} strokeOpacity={0.45} strokeWidth={1} />
              <circle cx="130" cy="94" r="20" fill={HEAT_VERMILION} fillOpacity={0.28} />
              <circle cx="130" cy="94" r="6" fill={HEAT_VERMILION} />
            </svg>
          </div>
        </section>

        {/* Five Minimal Scroll Beats */}
        <section className="space-y-8 pt-8 hairline-t">
          {/* Beat 1: Can't see */}
          <div className="rounded-lg10 bg-bg1 hairline p-6 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-5 rounded-sm6 bg-bg0 hairline p-4">
              <svg viewBox="0 0 220 72" className="w-full h-16">
                <path
                  d="M 10 56 Q 55 52, 95 44 T 165 18 L 210 12"
                  fill="none"
                  stroke={HEAT_VERMILION}
                  strokeWidth={1.75}
                />
                <line x1="10" x2="210" y1="32" y2="32" stroke="var(--text-tertiary)" strokeDasharray="3 3" strokeWidth={1} />
              </svg>
            </div>
            <div className="md:col-span-7 space-y-2">
              <div className="text-20 font-medium text-ink-primary">Cannot see</div>
              <div className="text-13 text-ink-secondary">Meters sit outside; heat builds unseen inside.</div>
              <div className="pt-1 flex items-center gap-2 text-12 text-ink-secondary">
                <Claim id="scale_india_dt_failures_cadence" decimals={0} suffix="s cadence" />
                <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline">SC</span>
              </div>
            </div>
          </div>

          {/* Beat 2: We see */}
          <div className="rounded-lg10 bg-bg1 hairline p-6 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-5 rounded-sm6 bg-bg0 hairline p-4">
              <svg viewBox="0 0 220 72" className="w-full h-16">
                <path
                  d="M 10 52 C 60 44, 110 18, 160 22 C 185 24, 200 38, 210 42 L 210 58 C 180 50, 120 42, 10 64 Z"
                  fill={HEAT_AMBER}
                  fillOpacity={0.18}
                />
                <path
                  d="M 10 58 C 60 48, 110 26, 160 32 C 185 36, 200 46, 210 50"
                  fill="none"
                  stroke={HEAT_AMBER}
                  strokeWidth={1.75}
                />
              </svg>
            </div>
            <div className="md:col-span-7 space-y-2">
              <div className="text-20 font-medium text-ink-primary">We see</div>
              <div className="text-13 text-ink-secondary">Thermal physics turns smart-meter currents into oil bounds.</div>
              <div className="pt-1 flex items-center gap-2 text-12 text-ink-secondary">
                <Claim id="twin_kaggle_oil_rmse" decimals={2} suffix=" °C RMSE" />
                <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline">M</span>
              </div>
            </div>
          </div>

          {/* Beat 3: We fix */}
          <div className="rounded-lg10 bg-bg1 hairline p-6 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-5 rounded-sm6 bg-bg0 hairline p-4 flex items-end gap-4 h-24 justify-center">
              <div className="w-6 h-14 rounded-sm6 bg-bg2 hairline flex items-end p-0.5">
                <div className="w-full h-10 rounded-sm6" style={{ backgroundColor: HEAT_VERMILION }} />
              </div>
              <div className="w-6 h-14 rounded-sm6 bg-bg2 hairline flex items-end p-0.5">
                <div className="w-full h-4 rounded-sm6" style={{ backgroundColor: SAFE_TEAL }} />
              </div>
              <div className="w-6 h-14 rounded-sm6 bg-bg2 hairline flex items-end p-0.5">
                <div className="w-full h-7 rounded-sm6" style={{ backgroundColor: HEAT_AMBER }} />
              </div>
            </div>
            <div className="md:col-span-7 space-y-2">
              <div className="text-20 font-medium text-ink-primary">We fix</div>
              <div className="text-13 text-ink-secondary">Rank cheapest reversible rebalance per crew-hour.</div>
              <div className="pt-1 flex items-center gap-2 text-12 text-ink-secondary">
                <Claim id="bench_p4_per_lakh_inr" decimals={3} suffix=" / ₹1L" />
                <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline">M</span>
              </div>
            </div>
          </div>

          {/* Beat 4: We know when we don't know */}
          <div className="rounded-lg10 bg-bg1 hairline p-6 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-5 rounded-sm6 bg-bg0 hairline p-4">
              <svg viewBox="0 0 220 72" className="w-full h-16">
                <path d="M 10 48 Q 70 40, 120 38 T 210 14" fill="none" stroke={HEAT_VERMILION} strokeWidth={1.75} />
                <path d="M 10 48 Q 70 40, 120 38 T 210 56" fill="none" stroke={SAFE_TEAL} strokeWidth={1.75} strokeDasharray="3 3" />
                <circle cx="120" cy="38" r="4" fill={HEAT_AMBER} />
              </svg>
            </div>
            <div className="md:col-span-7 space-y-2">
              <div className="text-20 font-medium text-ink-primary">We know when we do not know</div>
              <div className="text-13 text-ink-secondary">When meters cannot tell wet paper apart, propose a quick field test.</div>
              <div className="pt-1 flex items-center gap-2 text-12 text-ink-secondary">
                <Claim id="causal_moisture_abstention" decimals={2} suffix=" post-test confidence" />
                <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline">M</span>
              </div>
            </div>
          </div>

          {/* Beat 5: Same engine, other machines */}
          <div className="rounded-lg10 bg-bg1 hairline p-6 grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
            <div className="md:col-span-5 rounded-sm6 bg-bg0 hairline p-4 flex items-center justify-around h-24">
              <div className="w-8 h-8 rounded-sm6 border border-ink-secondary" />
              <div className="w-8 h-8 rounded-sm6 border border-ink-secondary" />
              <div className="w-8 h-8 rounded-sm6 border border-safe-teal" />
            </div>
            <div className="md:col-span-7 space-y-2">
              <div className="flex items-center gap-2">
                <span className="text-20 font-medium text-ink-primary">Same engine, other machines</span>
                <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg2 hairline text-12 text-ink-secondary">
                  V
                </span>
              </div>
              <div className="text-13 text-ink-secondary">
                <Claim id="vision_adjacent_assets" field="statement" />
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
