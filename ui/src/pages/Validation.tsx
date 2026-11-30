import React from "react";
import { BentoCard, Code, Empty, Pill, Section } from "@/components/aceternity";
import { Bars } from "@/components/charts";
import { fmt, usePoll } from "@/lib/api";

export default function Validation() {
  const { data: v } = usePoll<any>("/api/validation", 0);
  const { data: ex } = usePoll<any>("/api/explain", 0);
  const fmtV = (x: number) => (Math.abs(x) > 0 && Math.abs(x) < 1e-3 ? x.toExponential(1) : Math.abs(x) >= 100 ? Math.round(x).toLocaleString() : fmt(x, 4));
  const codes = Object.entries(ex?.reason_code_counts || {}).map(([k, n]) => ({ code: k, n })).sort((a: any, b: any) => b.n - a.n);
  const sav = Object.entries(ex?.["saving_by_reason_code_$M"] || {}).map(([k, x]) => ({ code: k, saving: x }));
  return (
    <div className="space-y-10 pt-8">
      <Section title="Correctness gates" subtitle="Checks that must pass before any capacity result is trusted: the analytical oracle against the Riccati solver, oracle recovery, and the crowd pipeline on data with a planted crowd.">
        <BentoCard span="">
          {v?.checks?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-sm tabular-nums">
                <thead><tr className="text-left text-xs text-neutral-500"><th className="py-2 pr-3 font-medium">Check</th><th className="px-3 font-medium">Measure</th>
                  <th className="px-3 text-right font-medium">Value</th><th className="px-3 font-medium">Target</th><th className="pl-3 font-medium">Result</th></tr></thead>
                <tbody>
                  {v.checks.map((c: any) => (
                    <tr key={c.check + c.measure} className="border-t border-white/[0.05] align-top">
                      <td className="py-2 pr-3 text-neutral-200">{c.check}</td><td className="px-3 py-2 text-neutral-400">{c.measure}</td>
                      <td className="px-3 py-2 text-right">{fmtV(Number(c.value))}</td><td className="px-3 py-2 text-neutral-400">{c.target}</td>
                      <td className="py-2 pl-3"><Pill tone={c.result === "pass" ? "ok" : "bad"}>{c.result}</Pill></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : <Empty title="No validation table">Run the test suite and <Code>crowdrl oracle-recovery</Code>.</Empty>}
          {v?.oracle_recovery && (
            <p className="mt-4 text-sm text-neutral-400">Latest <Code>crowdrl oracle-recovery</Code>: mean |m − 1| = {fmt(v.oracle_recovery.mean_abs_m_minus_1, 4)},
              held-out gain {fmt(v.oracle_recovery.heldout_gain_vs_oracle_per_aum, 6)} ± {fmt(v.oracle_recovery.se, 6)}{" "}
              <Pill tone={v.oracle_recovery.passed ? "ok" : "bad"}>{v.oracle_recovery.passed ? "passed" : "failed"}</Pill></p>
          )}
        </BentoCard>
      </Section>

      <Section title="Why the RL policy deviates" subtitle={ex ? `Policy ${ex.policy} at AUM $${ex.aum}M: reason codes from integrated-gradient attribution, simulated saving by reason, and a 10-leaf distilled rule.` : "Run `crowdrl explain` to populate this section."}>
        {ex ? (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <BentoCard span="" title="Decisions by reason code">
              <Bars data={codes} x="code" layout="vertical" xWidth={250} height={Math.max(220, codes.length * 30)} series={[{ key: "n", name: "stock-days", color: "#22d3ee" }]} yFormat={(x) => x.toFixed(0)} />
            </BentoCard>
            <BentoCard span="" title="Simulated cost saving vs the oracle trade ($M)">
              <Bars data={sav} x="code" layout="vertical" xWidth={250} height={Math.max(220, sav.length * 30)} series={[{ key: "saving", name: "$M saved", color: "#f472b6" }]} yFormat={(x) => x.toFixed(1)} />
            </BentoCard>
            <BentoCard span="lg:col-span-2" title={`Distilled rule for the speed multiplier (fidelity R² ${fmt(ex.distilled_tree_r2)})`}>
              <pre className="max-h-[360px] overflow-auto rounded-xl border border-white/10 bg-black/40 p-4 font-mono text-[12px] leading-relaxed text-neutral-300">{ex.distilled_rules}</pre>
            </BentoCard>
          </div>
        ) : <Empty title="No explanation yet">Run <Code>crowdrl explain</Code>.</Empty>}
      </Section>
    </div>
  );
}
