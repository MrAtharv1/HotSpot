import { scaleLinear } from "d3-scale";

const amberToVermilion = scaleLinear<string>()
  .domain([0, 1])
  .range(["#F2B84B", "#FF5A36"])
  .clamp(true);

export const SAFE_TEAL = "#5FB8A6";
export const HEAT_AMBER = "#F2B84B";
export const HEAT_VERMILION = "#FF5A36";

/**
 * Strictly obeys the single chromatic system rule:
 * Safe -> #5FB8A6; elevated/hot -> #F2B84B -> #FF5A36.
 */
export function heatColorForTemp(hotspotC: number): string {
  if (hotspotC < 95) return SAFE_TEAL;
  const t = Math.max(0, Math.min(1, (hotspotC - 95) / 50));
  return amberToVermilion(t);
}

export function heatColorForRisk(riskProb: number, tau = 0.06): string {
  if (riskProb <= tau * 0.45) return SAFE_TEAL;
  const t = Math.max(0, Math.min(1, (riskProb - tau * 0.45) / Math.max(0.02, tau * 1.4)));
  return amberToVermilion(t);
}

export function formatCurrencyInr(inr: number): string {
  if (inr >= 100000) {
    return `${(inr / 100000).toFixed(2)} L`;
  }
  return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 }).format(Math.round(inr));
}
