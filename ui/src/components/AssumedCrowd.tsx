import React from "react";
import { AlertTriangle } from "lucide-react";
import { usePoll } from "@/lib/api";

/** Shown on every simulation / RL page when `crowdrl calibrate --crowd assumed` was used. */
export function AssumedCrowdBanner() {
  const { data: cal } = usePoll<any>("/api/calibration", 15000);
  if (cal?.crowd?.holdings) {
    const k = cal.crowd.kappa0 || {};
    return (
      <div className="rounded-xl border border-cyan-400/30 bg-cyan-400/[0.07] p-4 text-sm text-cyan-100">
        <div className="font-semibold">Crowd capital measured from 13F institutional holdings</div>
        <p className="mt-1 text-cyan-100/80">
          Median quarterly capital reading per strategy over the calibration window (size-controlled, long leg), scaled to the
          simulated stocks: {Object.entries(k).map(([n, v]: any) => `${n} $${Math.round(v).toLocaleString()}M`).join(", ")}.
          Daily order flow is not used for crowd capital (it fails the index-fund positive control).
        </p>
      </div>
    );
  }
  if (!cal?.crowd?.assumed) return null;
  const k = cal.crowd.kappa0 || {};
  return (
    <div className="flex items-start gap-3 rounded-xl border border-amber-400/30 bg-amber-400/[0.07] p-4 text-sm text-amber-100">
      <AlertTriangle className="mt-0.5 shrink-0 text-amber-400" size={18} />
      <div>
        <div className="font-semibold">Scenario analysis: the crowd in this simulator is assumed, not measured</div>
        <p className="mt-1 text-amber-100/80">
          Gate A failed on public WRDS data, so crowd capital comes from the prior sizes in configs/wrds.yaml
          ({Object.entries(k).map(([n, v]: any) => `${n} $${Math.round(v).toLocaleString()}M`).join(", ")} in the simulated stocks).
          Everything else is calibrated to WRDS. Results here say what crowd-aware trading would be worth if a crowd of this size existed.
        </p>
      </div>
    </div>
  );
}
