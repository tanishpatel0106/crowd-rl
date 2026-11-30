import React, { useState } from "react";
import { AnimatedTabs, BentoCard, CardSpotlight, Code, Empty, Pill, Section } from "@/components/aceternity";
import { Bars, Lines } from "@/components/charts";
import { fmt, fmtAum, fmtInt, POLICY, usePoll } from "@/lib/api";

export default function Replay() {
  const { data: cal } = usePoll<any>("/api/calibration", 15000);
  const { data: rep } = usePoll<any>("/api/replay", 15000);
  const Ys: string[] = rep ? Object.keys(rep.by_Y || {}) : [];
  const [Y, setY] = useState("1.0");
  const y = Ys.includes(Y) ? Y : Ys[0];
  const r = rep?.by_Y?.[y];
  const pols: string[] = rep?.policies || [];
  const grid: number[] = rep?.aum_grid || [];
  const curve = grid.map((a) => Object.fromEntries([["aum", a], ...pols.map((p) => [p, r?.metrics?.[p]?.[a.toFixed(1)]?.net_ir])]));

  return (
    <div className="space-y-10 pt-8">
      <Section title="Calibration from WRDS" subtitle={<>Simulator parameters estimated from your panels with <Code>crowdrl calibrate</Code>: volatility, liquidity, spreads, risk model, signal persistence and strength, and crowd dynamics.</>}>
        {cal ? (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <BentoCard span="" title="Universe" eyebrow={`${cal.sample?.start} → ${cal.sample?.end}`}>
              <dl className="grid grid-cols-2 gap-3 text-sm tabular-nums">
                {[["Stocks", fmtInt(cal.universe?.N)], ["Median ADV", `$${fmt(cal.universe?.adv_median, 0)}M`], ["Median daily vol", `${fmt((cal.universe?.vol_median || 0) * 100, 2)}%`],
                  ["Median spread", `${fmt((cal.universe?.spread_median || 0) * 1e4, 1)} bp`], ["Risk factors", cal.risk_model?.n_factors], ["Explained var.", `${fmt((cal.risk_model?.explained || 0) * 100, 0)}%`]]
                  .map(([k, v]: any) => <div key={k}><dt className="text-xs text-neutral-500">{k}</dt><dd className="mt-0.5 text-neutral-100">{v}</dd></div>)}
              </dl>
            </BentoCard>
            <BentoCard span="" title="Signals" eyebrow="Half-life (days) and daily IC per unit signal">
              <Bars data={(cal.signals || []).map((s: any) => ({ signal: s.name, "half-life": s.half_life }))} x="signal" series={[{ key: "half-life", color: "#22d3ee" }]} height={180} yFormat={(v) => v.toFixed(0)} />
              <div className="mt-2 flex flex-wrap gap-2 text-xs">{(cal.signals || []).map((s: any) => <Pill key={s.name}>{s.name}: IC {fmt(s.loading, 4)} (t {fmt(s.t, 1)})</Pill>)}</div>
            </BentoCard>
            <BentoCard span="" title="Crowd dynamics" eyebrow="From the filtered capital paths">
              <dl className="grid grid-cols-2 gap-3 text-sm tabular-nums">
                {Object.entries(cal.crowd?.kappa0 || {}).map(([k, v]: any) => <div key={k}><dt className="text-xs text-neutral-500">{k}</dt><dd className="mt-0.5">${fmt(v, 0)}M</dd></div>)}
              </dl>
              <p className="mt-3 text-xs text-neutral-500">Random-walk vol {fmt((cal.crowd?.kappa_rw || 0) * 100, 2)}%/day · unwind entry {fmt(cal.crowd?.p_unwind, 4)}/day</p>
            </BentoCard>
          </div>
        ) : <Empty title="Not calibrated yet">Run <Code>crowdrl calibrate</Code> after <Code>crowdrl build-features</Code>.</Empty>}
      </Section>

      <Section title="Historical replay" subtitle="Policies traded through real 2003–2025 prices with only their incremental impact overlaid on the crowd's (already in prices). Capacity curves on history."
        right={Ys.length ? <AnimatedTabs tabs={Ys.map((v) => ({ id: v, label: `Y = ${v}` }))} value={y} onChange={setY} layoutId="rytab" size="sm" /> : null}>
        {rep ? (
          <div className="space-y-4">
            <CardSpotlight>
              <Lines data={curve} x="aum" logX height={340} xFormat={fmtAum} yFormat={(v) => v.toFixed(2)} refY={0}
                series={pols.map((p) => ({ key: p, name: `${p} ${POLICY[p]?.name}`, color: POLICY[p]?.color }))} />
            </CardSpotlight>
            <div className="flex flex-wrap gap-2 text-sm">
              {pols.map((p) => <Pill key={p}>{p} capacity {r?.capacity?.[p] == null ? "> grid" : fmtAum(r.capacity[p])}</Pill>)}
            </div>
            <p className="text-xs text-neutral-500">{rep.windows} replay windows · {rep.note}</p>
          </div>
        ) : <Empty title="No replay results yet">Run <Code>crowdrl replay</Code> after calibrating.</Empty>}
      </Section>
    </div>
  );
}
