import React from "react";
import { motion } from "framer-motion";
import { CheckCircle2, FlaskConical, Microscope, ShieldAlert, XCircle } from "lucide-react";
import { BentoCard, CardSpotlight, Code, Empty, GridBackground, Pill, Section, Spotlight } from "@/components/aceternity";
import { fmtInt, SERIES, usePoll } from "@/lib/api";
import { ShadedLines } from "@/components/charts";

/* Every number on this page is read from data/features/*.json (written by build-features and gate-a-index). */

const tStr = (t: any) => (t == null || !isFinite(t) ? "—" : Number(t).toFixed(2));
const fmtCap = (v: number) => {
  const a = Math.abs(v), s = v < 0 ? "−" : "";
  if (a >= 1e6) return `${s}$${(a / 1e6).toFixed(1)}T`;
  if (a >= 1e3) return `${s}$${(a / 1e3).toFixed(1)}B`;
  return `${s}$${a.toFixed(0)}M`;
};
const IDX: Record<string, string> = { sp500: "S&P 500", russell1000: "Russell 1000", russell2000: "Russell 2000", all_index_events: "All index events" };
const MEAS: Record<string, string> = { oi_dollar: "all trades, Lee–Ready", oi_dollar_inst: "institution-size trades", oi_dollar_wrds: "WRDS trade signing" };

type Row = { group: string; label: string; note?: string; lin?: any; sq?: any; fragile?: string | null };

const passed = (g: any) => !!g?.gate_A_passed && g?.valid !== false;
const oosT = (g: any) => g?.out_of_sample?.q_v?.t ?? g?.t;

function robustness(g: any): string | null {
  const inf = g?.influence;
  if (!inf) return null;
  const ok = inf.passes_every_leave_one_day_out && (inf.t_without_most_extreme_stock_day ?? -1) > 1.96;
  if (ok) return null;
  const o = inf.most_extreme_stock_days?.[0];
  return `driven by ${o ? `one stock-day (${o.date}, q/V ${Number(o.q_over_V).toPrecision(3)})` : "a few observations"}: t without it ${tStr(inf.t_without_most_extreme_stock_day)}, leaving out one event day min t ${tStr(inf.min_t_leaving_one_day_out)}`;
}

function Verdict({ g, fragile }: { g: any; fragile?: string | null }) {
  if (!g) return <span className="text-neutral-600">—</span>;
  const p = passed(g);
  return (
    <span className="inline-flex items-center gap-2">
      <span className="tabular-nums">{tStr(oosT(g))}</span>
      <Pill tone={p ? (fragile ? "warn" : "ok") : "bad"}>{p ? (fragile ? "fragile pass" : "passes") : "fails"}</Pill>
    </span>
  );
}

export default function Findings() {
  const { data: f, error } = usePoll<any>("/api/features", 15000);
  if (error) return <div className="pt-10"><Empty title="Cannot reach the API">{error}</Empty></div>;
  if (!f) return <div className="pt-10"><Empty title="No results yet">Run <Code>crowdrl build-features</Code> and <Code>crowdrl gate-a-index</Code>. This page fills in from their output.</Empty></div>;
  const m = f.meta || {};
  const cal: string[] = m.calendar_strategies || [];
  const factorsOnly: string[] = (m.factors || []).filter((k: string) => !cal.includes(k));

  // ---------------- scoreboard
  const rows: Row[] = [];
  rows.push({ group: "Design's Gate A", label: "Full crowd forecast q̂", note: (m.factors || []).join(", ") + " + forced fund flow", lin: f.gate_a?.linear, sq: f.gate_a?.sqrt });
  if (f.gate_components) {
    rows.push({ group: "Forecast split", label: "Index-event part", note: (f.gate_components.strategies?.index_events || []).join(", "), lin: f.gate_components.index_events?.linear, sq: f.gate_components.index_events?.sqrt });
    rows.push({ group: "Forecast split", label: "Factor + fund-flow part", note: (f.gate_components.strategies?.factors_and_fip || []).join(", "), lin: f.gate_components.factors_and_fip?.linear, sq: f.gate_components.factors_and_fip?.sqrt });
  }
  for (const [k, r] of Object.entries<any>(f.gate_known_index?.tests || {})) {
    const fr = robustness(r.linear) || robustness(r.sqrt);
    rows.push({ group: "Known index-fund capital", label: IDX[k] || k, note: `${fmtInt(r.event_days)} event days, ${fmtInt(r.oos_event_days)} out of sample`, lin: r.linear, sq: r.sqrt, fragile: fr });
  }
  for (const [meas, r] of Object.entries<any>(f.robustness || {})) {
    if (meas === (f.event_time?.measure || "oi_dollar")) continue;
    rows.push({ group: "Other imbalance measures", label: MEAS[meas] || meas, note: r.valid ? "full forecast" : "crowd estimates not valid",
      lin: { gate_A_passed: r.gate_a?.linear?.passed, t: r.gate_a?.linear?.t }, sq: { gate_A_passed: r.gate_a?.sqrt?.passed, t: r.gate_a?.sqrt?.t } });
  }
  const robustPasses = rows.filter((r) => (passed(r.lin) || passed(r.sq)) && !r.fragile);
  const fragilePasses = rows.filter((r) => (passed(r.lin) || passed(r.sq)) && r.fragile);
  const stop = robustPasses.length === 0;

  // ---------------- evidence
  const et = f.event_time?.factors || {};
  const sigReal = (k: string) => { const w = et[k]?.real?.window; return w?.t != null && w.t > 1.96; };
  const sigPlac = (k: string) => { const w = et[k]?.placebo?.window; return w?.t != null && Math.abs(w.t) > 1.96; };
  const factorSpikes = factorsOnly.filter((k) => sigReal(k) && !sigPlac(k));
  const idxRatio = cal.map((k) => ({ k, est: m.kappa_last?.[k], prior: m.kappa_prior?.[k], r: (m.kappa_last?.[k] ?? 0) / Math.max(m.kappa_prior?.[k] ?? 1, 1e-9) }));
  const controlFails = idxRatio.length > 0 && idxRatio.every((x) => x.r < 0.1);
  const groups = Array.from(new Set(rows.map((r) => r.group)));
  const knownRows = rows.filter((r) => r.group === "Known index-fund capital");
  const knownRobust = knownRows.some((r) => (passed(r.lin) || passed(r.sq)) && !r.fragile);
  const russellFragile = fragilePasses.some((r) => /Russell/.test(r.label));

  return (
    <div className="space-y-10">
      <GridBackground className="-mx-4 overflow-hidden px-4 sm:-mx-6 sm:px-6">
        <div className="relative pb-8 pt-12">
          <Spotlight className="-top-40 left-0 md:-top-20 md:left-40" fill={stop ? "#fbbf24" : "#34d399"} />
          <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }} className="relative max-w-3xl">
            <Pill tone="info">Findings · WRDS {m.n_days ? `${fmtInt(m.n_days)} trading days, ${fmtInt(m.n_permnos)} stocks` : ""}</Pill>
            <h1 className="mt-4 font-display text-3xl font-semibold tracking-tight text-transparent [text-wrap:balance] sm:text-4xl bg-clip-text bg-gradient-to-b from-white to-neutral-400">
              {stop ? "Crowd flow is not forecastable enough from public daily data to trade against" : `Gate A passes: ${robustPasses.map((r) => r.label).join(", ")}`}
            </h1>
            <p className="mt-4 text-[15px] leading-relaxed text-neutral-300">
              The design's decisive test (Gate A) asks whether a forecast of crowd flow explains open-to-close returns out of sample, beyond the stock's own order imbalance.
              {stop ? " No specification passes in a way that survives dropping a single day or stock-day. Under the pre-registered rule the project stops before reinforcement learning, and this negative result is the finding." : " The passing specifications are robust to dropping single days and stock-days."}
            </p>
          </motion.div>
        </div>
      </GridBackground>

      <Section title="Every Gate A test that was run" subtitle="Out-of-sample t-statistic of the crowd-forecast coefficient b₂; the premise survives only if b₂ > 0 with t > 1.96. Linear = the design's regressors; sqrt = square-root (concave) impact.">
        <div className="-mx-1 overflow-x-auto px-1">
          <table className="w-full min-w-[720px] text-sm">
            <thead><tr className="text-left text-xs text-neutral-500"><th className="py-2 font-medium">Test</th><th className="font-medium">Crowd forecast</th>
              <th className="text-right font-medium">Linear (OOS t)</th><th className="text-right font-medium">Sqrt (OOS t)</th></tr></thead>
            <tbody>
              {groups.map((gname) => (
                <React.Fragment key={gname}>
                  <tr><td colSpan={4} className="pb-1 pt-4 text-[11px] font-semibold uppercase tracking-wider text-neutral-500">{gname}</td></tr>
                  {rows.filter((r) => r.group === gname).map((r) => (
                    <React.Fragment key={gname + r.label}>
                      <tr className="border-t border-white/[0.05]">
                        <td className="py-2 pr-3 text-neutral-100">{r.label}</td>
                        <td className="pr-3 text-xs text-neutral-500">{r.note}</td>
                        <td className="text-right"><Verdict g={r.lin} fragile={passed(r.lin) ? r.fragile : null} /></td>
                        <td className="text-right"><Verdict g={r.sq} fragile={passed(r.sq) ? r.fragile : null} /></td>
                      </tr>
                      {r.fragile && <tr><td colSpan={4} className="pb-2 text-xs text-amber-300/90">↳ the pass is {r.fragile}</td></tr>}
                    </React.Fragment>
                  ))}
                </React.Fragment>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-3 flex flex-wrap gap-2 text-xs">
          <Pill tone={robustPasses.length ? "ok" : "bad"}>{robustPasses.length} robust pass{robustPasses.length === 1 ? "" : "es"}</Pill>
          {fragilePasses.length > 0 && <Pill tone="warn">{fragilePasses.length} pass{fragilePasses.length === 1 ? "" : "es"} driven by a single observation</Pill>}
          <Pill>out of sample from {f.gate_known_index?.split || "the last 40% of days"}</Pill>
        </div>
      </Section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <BentoCard span="" icon={<Microscope size={16} />} eyebrow="Result 1" title={factorSpikes.length === 0 ? "Factor crowds do not show up in daily order flow" : "Factor crowds in daily order flow"}>
          <p className="text-sm text-neutral-300">Filtered capital following each academic factor portfolio ends near zero:</p>
          <div className="mt-3 flex flex-wrap gap-1.5 text-xs">
            {factorsOnly.map((k) => <Pill key={k}>{k} {fmtCap(m.kappa_last?.[k] ?? 0)}</Pill>)}
          </div>
          <p className="mt-3 text-sm text-neutral-300">
            Event study around formation dates: {factorSpikes.length === 0 ? "no strategy" : factorSpikes.join(", ")} shows a significant imbalance spike at real dates without one at placebo dates
            {f.robustness && Object.keys(f.robustness).length > 1 ? ` (checked on ${Object.keys(f.robustness).length} imbalance measures).` : "."}
          </p>
        </BentoCard>
        <BentoCard span="" icon={<ShieldAlert size={16} />} eyebrow="Result 2" title={controlFails ? "The order-flow method fails its positive control" : "Index-fund capital from order flow"}>
          <p className="text-sm text-neutral-300">Index funds are a crowd whose capital is known to be large. The same filter, fed the index trades, estimates:</p>
          <div className="mt-3 space-y-1.5 text-sm tabular-nums">
            {idxRatio.map((x) => (
              <div key={x.k} className="flex items-baseline justify-between gap-3 border-t border-white/[0.05] pt-1.5">
                <span className="text-neutral-200">{IDX[x.k] || x.k}</span>
                <span className="text-neutral-400">{fmtCap(x.est ?? 0)} <span className="text-neutral-600">vs prior {fmtCap(x.prior ?? 0)}</span></span>
              </div>
            ))}
          </div>
          {controlFails && <p className="mt-3 text-sm text-neutral-300">Each is under 10% of its prior. Daily Lee–Ready-signed imbalance most likely misses closing-auction trading, where index funds execute, so the null on factor crowds says the method cannot see crowds, not that there are none.</p>}
        </BentoCard>
        <BentoCard span="" icon={<FlaskConical size={16} />} eyebrow="Result 3" title={knownRobust ? "Known index trades move returns" : "Known index trades: no robust return effect"}>
          <p className="text-sm text-neutral-300">With index-fund trades taken as known (no filtered capital; for one index the test does not depend on its size), {knownRobust ? "the forecast explains effective-day open-to-close returns beyond own order imbalance for:" : "the forecast still does not explain effective-day open-to-close returns beyond own order imbalance:"}</p>
          <div className="mt-3 flex flex-wrap gap-1.5 text-xs">
            {Object.entries<any>(f.gate_known_index?.tests || {}).map(([k, r]) => {
              const fr = robustness(r.linear) || robustness(r.sqrt);
              const p = passed(r.linear) || passed(r.sqrt);
              return <Pill key={k} tone={p ? (fr ? "warn" : "ok") : "bad"}>{IDX[k] || k}: {p ? (fr ? "fragile" : "passes") : "fails"}</Pill>;
            })}
            {!f.gate_known_index && <span className="text-neutral-500">run <Code>crowdrl gate-a-index</Code></span>}
          </div>
        </BentoCard>
      </div>

      {f.episodes && <Episodes ep={f.episodes} />}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <CardSpotlight color={stop ? "rgba(251,191,36,0.08)" : "rgba(52,211,153,0.08)"}>
          <div className="flex items-start gap-3">
            {stop ? <XCircle className="mt-0.5 shrink-0 text-amber-400" size={20} /> : <CheckCircle2 className="mt-0.5 shrink-0 text-emerald-400" size={20} />}
            <div>
              <div className="font-display text-base font-semibold">What this means</div>
              <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm text-neutral-300">
                {stop ? (<>
                  <li>The co-impact premise cannot be validated with public daily data: the design's stop rule applies, before any RL result is claimed on real data.</li>
                  {controlFails && <li>The binding constraint is measurement: the positive control shows daily order imbalance does not register even very large index crowds.</li>}
                  <li>Validated on synthetic data with planted crowds, the same pipeline recovers crowd capital and passes Gate A, so the null is not a pipeline failure.</li>
                </>) : (<li>The premise holds for the passing crowds; the RL stage can proceed for those.</li>)}
              </ul>
            </div>
          </div>
        </CardSpotlight>
        <CardSpotlight>
          <div className="font-display text-base font-semibold">What would change the answer</div>
          <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm text-neutral-300">
            <li>Data that sees auction and institutional flow: closing-auction imbalance feeds, or institutional execution records.</li>
            <li>Float-adjusted Russell membership: the total-cap approximation can assign a stock index trades far beyond its volume{russellFragile ? " (the source of the fragile pass flagged above)" : ""}.</li>
            <li>Higher-frequency returns around the close of effective days, where index trades actually execute.</li>
          </ul>
        </CardSpotlight>
      </div>

      <p className="text-xs text-neutral-500">
        Sample {m.n_days ? `${fmtInt(m.n_days)} trading days × ${fmtInt(m.n_permnos)} stocks` : ""}; crowd strategies: {(m.factors || []).join(", ")}; FIP partial scaling ψ estimated {m.fip_psi?.psi_estimated != null ? Number(m.fip_psi.psi_estimated).toPrecision(2) : "—"} (t {tStr(m.fip_psi?.t)}). Details on the Crowd (WRDS) page.
      </p>
    </div>
  );
}

function Episodes({ ep }: { ep: any }) {
  const facs: string[] = Object.keys(ep.series || {});
  const yrs = ep.dates?.length ? `${ep.dates[0].slice(0, 4)}–${ep.dates[ep.dates.length - 1].slice(0, 4)}` : "";
  const cell = (st: any) => {
    if (!st) return <td className="px-2 py-2 text-right text-neutral-600">—</td>;
    const neg = st.mean_z < 0;
    const tail = neg ? st.rank_low_pct : st.rank_high_pct;
    const extreme = tail != null && tail <= 0.05;
    return (
      <td className="px-2 py-2 text-right tabular-nums">
        <div className={extreme ? (neg ? "font-semibold text-rose-300" : "font-semibold text-emerald-300") : "text-neutral-300"}>{st.mean_z >= 0 ? "+" : ""}{st.mean_z.toFixed(1)}</div>
        <div className="text-[11px] text-neutral-500">{tail != null ? `${neg ? "lowest" : "highest"} ${(100 * tail).toFixed(tail < 0.01 ? 1 : 0)}%` : ""}{st.factor_return != null ? ` · ret ${(100 * st.factor_return).toFixed(1)}%` : ""}</div>
      </td>
    );
  };
  const nExtreme = (ep.episodes || []).filter((e: any) => Object.values<any>(e.factors || {}).some((st) => st.mean_z < 0 && st.rank_low_pct != null && st.rank_low_pct <= 0.05)).length;
  return (
    <Section title="Known crowding episodes in public order flow" subtitle="Gate A asks whether crowd flow can be forecast day by day. This asks whether crowding is visible when it unwinds: order imbalance lined up against each factor's existing holdings (negative = selling the longs and buying the shorts), scored against the factor's whole history. Each episode is ranked against every window of the same length.">
      <BentoCard span="" eyebrow={`${nExtreme} of ${(ep.episodes || []).length} episodes show an unwind among the most extreme 5% of windows for at least one factor`} title="Flow along factor holdings, by episode">
        <div className="-mx-1 overflow-x-auto px-1">
          <table className="w-full min-w-[720px] text-sm">
            <thead><tr className="text-left text-xs text-neutral-500"><th className="py-1 font-medium">Episode</th>
              {facs.map((k) => <th key={k} className="px-2 text-right font-medium">{k}</th>)}</tr></thead>
            <tbody>{(ep.episodes || []).map((e: any) => (
              <tr key={e.name} className="border-t border-white/[0.05]">
                <td className="py-2 pr-3"><div className="text-neutral-100">{e.name}</div><div className="text-[11px] text-neutral-500">{e.start} – {e.end}</div></td>
                {facs.map((k) => <React.Fragment key={k}>{cell(e.factors?.[k])}</React.Fragment>)}
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-neutral-500">{`Cells: mean daily score (median/MAD units) over the episode, its rank among all same-length windows ${yrs}, and the factor's long-short return. Bold = among the most extreme 5% of windows.`}</p>
      </BentoCard>
      <BentoCard span="" className="mt-4" eyebrow="Weekly mean score; shaded = episodes" title={`Order flow along factor holdings, ${yrs}`}>
        <ShadedLines dates={ep.dates || []} series={facs.map((k, i) => ({ key: k, values: ep.series[k], color: SERIES[i % SERIES.length] }))}
          windows={(ep.episodes || []).map((e: any) => ({ start: e.start, end: e.end, label: e.name }))} yFormat={(v) => v.toFixed(1)} />
      </BentoCard>
    </Section>
  );
}
