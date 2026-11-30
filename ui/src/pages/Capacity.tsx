import { AssumedCrowdBanner } from "@/components/AssumedCrowd";
import React, { useMemo, useState } from "react";
import { AnimatedTabs, BentoCard, CardSpotlight, Empty, Pill, Section } from "@/components/aceternity";
import { Bars, Lines } from "@/components/charts";
import { cn, fmt, fmtAum, POLICY, usePoll } from "@/lib/api";

export default function Capacity() {
  const { data: ev, error } = usePoll<any>("/api/evaluation", 15000);
  const Ys: string[] = ev ? Object.keys(ev.by_Y) : [];
  const [Y, setY] = useState<string>("1.0");
  const y = Ys.includes(Y) ? Y : Ys[0];
  const [hidden, setHidden] = useState<Set<string>>(new Set(["P5"]));
  const r = ev?.by_Y?.[y];
  const policies: string[] = ev?.policies || [];
  const grid: number[] = ev?.aum_grid || [];

  const curve = useMemo(() => grid.map((a) => {
    const row: any = { aum: a };
    for (const p of policies) row[p] = r?.metrics?.[p]?.[String(a)]?.net_ir ?? r?.metrics?.[p]?.[a.toFixed(1)]?.net_ir;
    return row;
  }), [r, grid, policies]);
  const metricAt = (p: string, a: number, k: string) => r?.metrics?.[p]?.[a.toFixed(1)]?.[k] ?? r?.metrics?.[p]?.[String(a)]?.[k];
  const small = (k: string) => grid.map((a) => Object.fromEntries([["aum", a], ...policies.filter((p) => !hidden.has(p)).map((p) => [p, metricAt(p, a, k)])]));
  const mid = r?.tests_at_aum;
  const shortfall = policies.filter((p) => p !== "P5").map((p) => {
    const s = metricAt(p, mid, "shortfall_bp") || {};
    return { policy: p, Spread: s.spread, "Own impact": s.own_impact, "Crowd alignment": s.crowd_alignment, "Carried dislocation": s.carried };
  });

  if (error || (!ev && !error)) {
    return <div className="pt-10"><Empty title={error ? "No capacity results yet" : "Loading…"}>
      Run <code className="text-cyan-200">crowdrl train</code> then <code className="text-cyan-200">crowdrl evaluate</code>.</Empty></div>;
  }
  if (!ev) return <div className="pt-10"><Empty title="No capacity results yet">Run <code className="text-cyan-200">crowdrl evaluate</code>.</Empty></div>;
  const dec = ev.decision?.[y];
  const gmax = Math.max(...grid);

  return (
    <div className="space-y-10 pt-8">
      <AssumedCrowdBanner />
      <Section title="Capacity curves" subtitle="Net information ratio against AUM. Capacity is the AUM where a policy's net IR falls to half its value at the smallest AUM. All policies trade the same signals through the same constraint layer and impact simulator."
        right={<AnimatedTabs tabs={Ys.map((v) => ({ id: v, label: `Y = ${v}` }))} value={y} onChange={setY} layoutId="ytab" size="sm" />}>
        <CardSpotlight>
          <div className="mb-3 flex flex-wrap gap-2">
            {policies.map((p) => (
              <button key={p} onClick={() => setHidden((h) => { const n = new Set(h); n.has(p) ? n.delete(p) : n.add(p); return n; })}
                aria-pressed={!hidden.has(p)}
                className={cn("flex items-center gap-2 rounded-full border px-3 py-1 text-xs transition",
                  hidden.has(p) ? "border-white/5 text-neutral-500" : "border-white/15 bg-white/5 text-neutral-200")}>
                <span className="h-2 w-2 rounded-full" style={{ background: POLICY[p]?.color, opacity: hidden.has(p) ? 0.3 : 1 }} />
                {p} {POLICY[p]?.name}
              </button>
            ))}
          </div>
          <Lines data={curve} x="aum" logX height={360} xFormat={(v) => fmtAum(v)} yFormat={(v) => v.toFixed(2)} refY={0}
            series={policies.filter((p) => !hidden.has(p)).map((p) => ({ key: p, name: `${p} ${POLICY[p]?.name}`, color: POLICY[p]?.color, dashed: p === "P0" }))} />
        </CardSpotlight>
      </Section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
        <BentoCard span="lg:col-span-3" title="Capacity by policy" eyebrow={`Y = ${y} · bootstrap p10–p90 over episodes`}>
          <div className="overflow-x-auto">
            <table className="w-full text-sm tabular-nums">
              <thead><tr className="text-left text-xs text-neutral-500">
                <th className="py-2 pr-3 font-medium">Policy</th><th className="px-3 text-right font-medium">IR at {fmtAum(grid[0])}</th>
                <th className="px-3 text-right font-medium">IR at {fmtAum(gmax)}</th><th className="px-3 text-right font-medium">Capacity</th>
                <th className="pl-3 text-right font-medium">p10 – p90</th></tr></thead>
              <tbody>
                {policies.map((p) => {
                  const c = r.capacity?.[p]; const b = r.capacity_band?.[p] || {};
                  return (
                    <tr key={p} className="border-t border-white/[0.05]">
                      <td className="py-2 pr-3"><span className="flex items-center gap-2"><span className="h-2 w-2 rounded-full" style={{ background: POLICY[p]?.color }} />{p} <span className="text-neutral-500">{POLICY[p]?.name}</span></span></td>
                      <td className="px-3 text-right">{fmt(metricAt(p, grid[0], "net_ir"))}</td>
                      <td className="px-3 text-right">{fmt(metricAt(p, gmax, "net_ir"))}</td>
                      <td className="px-3 text-right font-medium text-neutral-100">{c == null ? `> ${fmtAum(gmax)}` : fmtAum(c)}</td>
                      <td className="pl-3 text-right text-neutral-400">{fmtAum(b.p10 > gmax ? null : b.p10)} – {b.p90 == null || b.p90 > gmax ? `> ${fmtAum(gmax)}` : fmtAum(b.p90)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {dec && dec.P2_share_of_P3_gain != null && (
            <div className="mt-4 flex flex-wrap items-center gap-2 text-sm text-neutral-400">
              <Pill tone={dec.rl_needed ? "ok" : "warn"}>{dec.rl_needed ? "RL needed" : "RL not needed"}</Pill>
              P2 captures {(dec.P2_share_of_P3_gain * 100).toFixed(0)}% of P3&rsquo;s log-capacity gain over P1 (threshold 90%).
            </div>
          )}
        </BentoCard>
        <BentoCard span="lg:col-span-2" title={`Where trading cost goes at ${fmtAum(mid)}`} eyebrow="Implementation shortfall, bp of traded value">
          <Bars data={shortfall} x="policy" layout="vertical" stacked height={280} xWidth={40}
            series={[{ key: "Spread", color: "#60a5fa" }, { key: "Own impact", color: "#f472b6" },
                     { key: "Crowd alignment", color: "#fbbf24" }, { key: "Carried dislocation", color: "#34d399" }]} yFormat={(v) => v.toFixed(0)} />
          <p className="mt-2 text-xs text-neutral-500">Negative carried dislocation is a gain: trading against the price push the crowd left behind.</p>
        </BentoCard>
      </div>

      <Section title="How the policies trade" subtitle="Across the AUM grid at the selected impact level.">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {[["cost_ann_bp", "Trading cost (bp of AUM / yr)", (v: number) => v.toFixed(0)],
            ["turnover_daily", "Daily turnover (× AUM)", (v: number) => v.toFixed(3)],
            ["gross_leverage", "Gross leverage (× AUM)", (v: number) => v.toFixed(2)]].map(([k, t, f]: any) => (
            <BentoCard key={k} span="" title={t}>
              <Lines data={small(k)} x="aum" logX height={200} xFormat={fmtAum} yFormat={f}
                series={policies.filter((p) => !hidden.has(p)).map((p) => ({ key: p, color: POLICY[p]?.color }))} />
            </BentoCard>
          ))}
        </div>
      </Section>

      <Section title="Statistical tests" subtitle={`Each policy against P2 at ${fmtAum(mid)}: paired stationary block bootstrap on daily net P&L, and a HAC Sharpe-difference test with Holm adjustment.`}>
        <CardSpotlight>
          <div className="overflow-x-auto">
            <table className="w-full text-sm tabular-nums">
              <thead><tr className="text-left text-xs text-neutral-500">
                <th className="py-2 pr-3 font-medium">Policy vs P2</th><th className="px-3 text-right font-medium">Mean daily diff (bp)</th>
                <th className="px-3 text-right font-medium">95% CI</th><th className="px-3 text-right font-medium">Bootstrap p</th>
                <th className="px-3 text-right font-medium">Sharpe diff z</th><th className="pl-3 text-right font-medium">Holm p</th></tr></thead>
              <tbody>
                {Object.entries(r.tests || {}).map(([p, t]: any) => (
                  <tr key={p} className="border-t border-white/[0.05]">
                    <td className="py-2 pr-3">{p} <span className="text-neutral-500">{POLICY[p]?.name}</span></td>
                    <td className="px-3 text-right">{fmt(t.mean_diff_vs_P2.mean_diff * 1e4, 2)}</td>
                    <td className="px-3 text-right text-neutral-400">[{fmt(t.mean_diff_vs_P2.ci95[0] * 1e4, 2)}, {fmt(t.mean_diff_vs_P2.ci95[1] * 1e4, 2)}]</td>
                    <td className="px-3 text-right">{fmt(t.mean_diff_vs_P2.p_value, 3)}</td>
                    <td className="px-3 text-right">{fmt(t.sharpe_vs_P2.z, 2)}</td>
                    <td className="pl-3 text-right">{fmt(t.sharpe_vs_P2.p_holm, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardSpotlight>
      </Section>
    </div>
  );
}
