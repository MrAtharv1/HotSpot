import * as Tooltip from "@radix-ui/react-tooltip";
import { useEffect, useState } from "react";
import { getClaims } from "@/lib/api";
import type { ClaimRecord } from "@/types/api";

interface ClaimProps {
  id: string;
  field?: "value" | "statement" | "summary";
  decimals?: number;
  suffix?: string;
  label?: string;
}

const claimsCache: { items: ClaimRecord[] | null; promise: Promise<ClaimRecord[]> | null } = {
  items: null,
  promise: null,
};

function loadClaimsOnce(): Promise<ClaimRecord[]> {
  if (claimsCache.items) return Promise.resolve(claimsCache.items);
  if (!claimsCache.promise) {
    claimsCache.promise = getClaims().then((res) => {
      claimsCache.items = res.claims;
      return res.claims;
    });
  }
  return claimsCache.promise;
}

export function Claim({ id, field = "value", decimals = 2, suffix = "", label }: ClaimProps) {
  const [claim, setClaim] = useState<ClaimRecord | null>(
    () => claimsCache.items?.find((c) => c.id === id) ?? null,
  );

  useEffect(() => {
    let active = true;
    loadClaimsOnce().then((list) => {
      if (!active) return;
      setClaim(list.find((c) => c.id === id) ?? null);
    });
    return () => {
      active = false;
    };
  }, [id]);

  if (!claim) {
    return <span className="mono-num text-ink-tertiary">{id}</span>;
  }

  let displayText: string;
  if (label) {
    displayText = label;
  } else if (field === "statement") {
    displayText = claim.statement;
  } else if (field === "summary") {
    displayText =
      typeof claim.value === "number"
        ? `${claim.value.toFixed(decimals)}${suffix}`
        : String(claim.value ?? claim.statement);
  } else if (typeof claim.value === "number") {
    displayText = `${claim.value.toFixed(decimals)}${suffix}`;
  } else {
    displayText = String(claim.value ?? claim.statement);
  }

  return (
    <Tooltip.Provider delayDuration={180}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <span
            data-claim-id={claim.id}
            data-provenance={claim.provenance}
            className="mono-num inline-flex items-baseline gap-1 cursor-help border-b border-line"
          >
            <span>{displayText}</span>
          </span>
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            sideOffset={6}
            className="z-50 max-w-[300px] rounded-sm6 bg-bg2 hairline p-2.5 text-12 text-ink-primary"
          >
            <div className="flex items-center justify-between gap-2 mb-1">
              <span className="mono-num text-12 text-ink-secondary">{claim.id}</span>
              <span className="mono-num px-1.5 py-0.5 rounded-sm6 bg-bg1 hairline text-12 text-ink-primary">
                {claim.provenance}
              </span>
            </div>
            <p className="text-12 text-ink-secondary mb-1">{claim.statement}</p>
            {claim.source_result_file && (
              <div className="mono-num text-12 text-ink-tertiary">
                {claim.source_result_file}
              </div>
            )}
            {claim.url && (
              <div className="mono-num text-12 text-ink-tertiary truncate">
                {claim.url}
              </div>
            )}
            {claim.assumptions.length > 0 && (
              <div className="mt-1 pt-1 hairline-t text-12 text-ink-tertiary">
                {claim.assumptions[0]}
              </div>
            )}
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}
