import React from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";
import { BentoCard, CardSpotlight, Code, Empty, Pill, Section } from "@/components/aceternity";
import { BandLine, Bars, EventChart, Lines } from "@/components/charts";
import { fmt, fmtInt, SERIES, usePoll } from "@/lib/api";

const fmtM = (v: number) => {
  const a = Math.abs(v), sgn = v < 0 && a >= 0.5 ? "−" : "";
  return a >= 1000 ? `${sgn}$${(a / 1000).toFixed(1)}B` : `${sgn}$${a.toFixed(0)}M`;
};

function GateCard({ name, g }: { name: string; g: any }) {
  const o = g?.out_of_sample?.q_v || {};
  const i = g?.in_sample?.q_v || {};
  const valid = g?.valid !== false;
  return (
    <BentoCard span="" eyebrow={name === "sqrt" ? "Square-root regressors" : "Linear regressors (spec)"} title={`Gate A · ${name}`}>
      <div className="flex flex-wrap items-center gap-2">
        <Pill tone={!valid ? "warn" : g?.gate_A_passed ? "ok" : "bad"}>{!valid ? "not valid" : g?.gate_A_passed ? "passes" : "fails"}</Pill>
        <span className="text-xs text-neutral-500">{fmtInt(g?.n_in)} in-sample · {fmtInt(g?.n_oos)} out-of-sample stock-days</span>
      </div>
      <table className="mt-4 w-full text-sm tabular-nums">
        <thead><tr className="text-left text-xs text-neutral-500"><th className="py-1 font-medium">Crowd-forecast coefficient b₂</th>
          <th className="text-right font-medium">coef</th><th className="text-right font-medium">s.e.</th><th className="text-right font-medium">t</th></tr></thead>
        <tbody>
          <tr className="border-t border-white/[0.05]"><td className="py-1.5 text-neutral-400">In sample</td><td className="text-right">{fmt(i.coef, 6)}</td><td className="text-right">{fmt(i.se, 6)}</td><td className="text-right">{fmt(i.t)}</td></tr>
          <tr className="border-t border-white/[0.05]"><td className="py-1.5 text-neutral-200">Out of sample</td><td className="text-right">{fmt(o.coef, 6)}</td><td className="text-right">{fmt(o.se, 6)}</td><td className="text-right font-semibold">{fmt(o.t)}</td></tr>
        </tbody>
      </table>
      <p className="mt-3 text-xs text-neutral-500">{g?.decision}</p>
    </BentoCard>
  );
}

const MEASURES: Record<string, string> = {
  oi_dollar: "All trades, Lee–Ready signed",
  oi_dollar_inst: "Institution-size trades (≥ $20k)",
  oi_dollar_wrds: "All trades, WRDS signing",
};
const tStr = (t: any) => (t == null || !isFinite(t) ? "—" : t.toFixed(2));
const sig = (t: any) => t != null && isFinite(t) && Math.abs(t) >= 1.96;

function TCell({ w }: { w: any }) {
  if (!w || w.mean == null) return <td className="px-2 py-1.5 text-right text-neutral-600">—</td>;
  return (
    <td className={`px-2 py-1.5 text-right ${sig(w.t) ? (w.mean > 0 ? "text-emerald-300" : "text-rose-300") : "text-neutral-400"}`}>
      {fmtM(w.mean)} <span className="text-[11px] text-neutral-500">(t {tStr(w.t)})</span>
    </td>
  );
}

function GateComponents({ c }: { c: any }) {
  const rows = [
    { key: "index_events", label: "Index events", note: (c.strategies?.index_events || []).join(", ") },
    { key: "factors_and_fip", label: "Factor strategies + forced fund flow", note: (c.strategies?.factors_and_fip || []).join(", ") },
  ];
  return (
    <BentoCard span="" eyebrow="Gate A re-run on each part of the crowd forecast q̂ separately (same split, same controls)" title="Where the forecastable crowd comes from">
      <div className="-mx-1 overflow-x-auto px-1">
        <table className="w-full min-w-[560px] text-sm tabular-nums">
          <thead><tr className="text-left text-xs text-neutral-500"><th className="py-1 font-medium">Part of q̂</th>
            <th className="text-right font-medium">Gate A linear (OOS t)</th><th className="text-right font-medium">Gate A sqrt (OOS t)</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.key} className="border-t border-white/[0.05]">
              <td className="py-2 pr-3 text-neutral-200">{r.label}<div className="text-[11px] text-neutral-500">{r.note}</div></td>
              {["linear", "sqrt"].map((tr) => {
                const g = c[r.key]?.[tr];
                return (
                  <td key={tr} className="text-right">
                    <span className="mr-2">{tStr(g?.out_of_sample?.q_v?.t)}</span>
                    <Pill tone={g?.gate_A_passed ? "ok" : "bad"}>{g?.gate_A_passed ? "passes" : "fails"}</Pill>
                  </td>
                );
              })}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-neutral-500">The design's Gate A (cards above) uses the whole forecast. This split shows which crowd carries it: index-fund rebalancing at S&amp;P 500 changes and Russell reconstitution, or capital following the academic factor portfolios plus flow-forced mutual-fund trades.</p>
    </BentoCard>
  );
}

const INDEX_LABEL: Record<string, string> = {
  sp500: "S&P 500 additions and deletions", russell1000: "Russell 1000 reconstitution",
  russell2000: "Russell 2000 reconstitution", all_index_events: "All index events together",
};

function KnownIndexGate({ g, m }: { g: any; m: any }) {
  const tests = Object.entries(g.tests || {}) as [string, any][];
  const cal: string[] = m.calendar_strategies || [];
  return (
    <BentoCard span="" eyebrow={`Index-fund trades are known ex ante; out of sample from ${g.split}`} title="Gate A with known index-fund capital (positive control)">
      <div className="-mx-1 overflow-x-auto px-1">
        <table className="w-full min-w-[620px] text-sm tabular-nums">
          <thead><tr className="text-left text-xs text-neutral-500"><th className="py-1 font-medium">Crowd</th>
            <th className="text-right font-medium">event days (OOS)</th>
            <th className="text-right font-medium">Gate A linear (OOS t)</th><th className="text-right font-medium">Gate A sqrt (OOS t)</th>
            <th className="text-right font-medium">sqrt in-sample t</th></tr></thead>
          <tbody>{tests.map(([k, r]) => (
            <tr key={k} className="border-t border-white/[0.05]">
              <td className="py-2 pr-3 text-neutral-200">{INDEX_LABEL[k] || k}</td>
              <td className="text-right text-neutral-400">{fmtInt(r.event_days)} ({fmtInt(r.oos_event_days)})</td>
              {["linear", "sqrt"].map((tr) => (
                <td key={tr} className="text-right">
                  <span className="mr-2">{tStr(r[tr]?.out_of_sample?.q_v?.t)}</span>
                  <Pill tone={r[tr]?.gate_A_passed ? "ok" : "bad"}>{r[tr]?.gate_A_passed ? "passes" : "fails"}</Pill>
                </td>
              ))}
              <td className="text-right text-neutral-400">{tStr(r.sqrt?.in_sample?.q_v?.t)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {tests.flatMap(([k, r]) => ["linear", "sqrt"].filter((tr) => r[tr]?.influence).map((tr) => {
        const inf = r[tr].influence;
        const robust = inf.passes_every_leave_one_day_out && (inf.t_without_most_extreme_stock_day ?? 0) > 1.96;
        return (
          <div key={`${k}-${tr}`} className="mt-3 rounded-lg border border-white/[0.06] p-3 text-xs text-neutral-300">
            <div className="mb-1 flex flex-wrap items-center gap-2">
              <span className="font-medium text-neutral-100">{INDEX_LABEL[k] || k} · {tr} pass:</span>
              <Pill tone={robust ? "ok" : "warn"}>{robust ? "robust to dropping single days / stock-days" : "driven by a few days or stock-days"}</Pill>
            </div>
            leave-one-event-day-out min t {tStr(inf.min_t_leaving_one_day_out)} · without the most extreme stock-day t {tStr(inf.t_without_most_extreme_stock_day)}
            {inf.most_extreme_stock_days?.[0] && <> · most extreme: {inf.most_extreme_stock_days[0].date}, permno {inf.most_extreme_stock_days[0].permno}, q/V {Number(inf.most_extreme_stock_days[0].q_over_V).toPrecision(3)}</>}
          </div>
        );
      }))}
      {cal.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-2 text-xs">
          {cal.map((k) => <Pill key={k} tone="warn">{k}: order-flow filter {fmtM(m.kappa_last?.[k] ?? 0)} vs prior {fmtM(m.kappa_prior?.[k] ?? 0)}</Pill>)}
        </div>
      )}
      <p className="mt-3 text-xs text-neutral-500">Index funds trade in the closing auction, which Lee–Ready-signed order imbalance does not see: the order-flow filter (amber) puts their capital orders of magnitude below public estimates, so it fails this positive control and its factor-capital estimates cannot be read as bounds. Here the index trades enter with constant capital instead; for a single index the t-statistic does not depend on that capital. The combined row uses the configured priors for relative sizes.</p>
    </BentoCard>
  );
}

function Robustness({ rob, factors }: { rob: Record<string, any>; factors: string[] }) {
  const ms = Object.keys(rob);
  return (
    <div className="grid grid-cols-1 gap-4">
      <BentoCard span="" eyebrow="Same crowd filter and Gate A, three ways of measuring order imbalance" title="Gate A by imbalance measure">
        <div className="-mx-1 overflow-x-auto px-1">
          <table className="w-full min-w-[560px] text-sm tabular-nums">
            <thead><tr className="text-left text-xs text-neutral-500">
              <th className="py-1 font-medium">Order imbalance</th><th className="font-medium">Crowd estimates</th>
              <th className="text-right font-medium">Gate A linear (OOS t)</th><th className="text-right font-medium">Gate A sqrt (OOS t)</th></tr></thead>
            <tbody>{ms.map((m) => {
              const r = rob[m];
              return (
                <tr key={m} className="border-t border-white/[0.05]">
                  <td className="py-2 pr-3 text-neutral-200">{MEASURES[m] || m}<div className="text-[11px] text-neutral-500">{m}</div></td>
                  <td><Pill tone={r.valid ? "ok" : "warn"}>{r.valid ? "valid" : "not valid"}</Pill></td>
                  {["linear", "sqrt"].map((tr) => (
                    <td key={tr} className="text-right">
                      <span className="mr-2">{tStr(r.gate_a?.[tr]?.t)}</span>
                      <Pill tone={r.gate_a?.[tr]?.passed ? "ok" : "bad"}>{r.gate_a?.[tr]?.passed ? "passes" : "fails"}</Pill>
                    </td>
                  ))}
                </tr>
              );
            })}</tbody>
          </table>
        </div>
      </BentoCard>
      <BentoCard span="" eyebrow="Imbalance on days 0–4 after formation, projected on the strategy's trade vector ($M of capital it implies)" title="Event study by imbalance measure: real vs placebo dates">
        <div className="-mx-1 overflow-x-auto px-1">
          <table className="w-full min-w-[640px] text-sm tabular-nums">
            <thead>
              <tr className="text-left text-xs text-neutral-500"><th className="py-1 font-medium">Strategy</th>
                {ms.map((m) => <th key={m} colSpan={2} className="px-2 text-center font-medium">{MEASURES[m] || m}</th>)}</tr>
              <tr className="text-xs text-neutral-500"><th />
                {ms.map((m) => <React.Fragment key={m}><th className="px-2 text-right font-normal">real</th><th className="px-2 text-right font-normal">placebo</th></React.Fragment>)}</tr>
            </thead>
            <tbody>{factors.map((k) => (
              <tr key={k} className="border-t border-white/[0.05]">
                <td className="py-1.5 pr-3 text-neutral-200">{k}</td>
                {ms.map((m) => <React.Fragment key={m}><TCell w={rob[m].event_window?.[k]?.real} /><TCell w={rob[m].event_window?.[k]?.placebo} /></React.Fragment>)}
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-neutral-500">Coloured cells are significant at 5% (Newey–West across events). A crowd that rebalances with the strategy shows up in the real column and not in the placebo column. Univariate per strategy, so strategies that trade at the same time leak into each other a little. Strategies formed on last week's returns (reversal) load negatively on whatever order flow moved those prices, so a negative reversal reading with a pre-formation trend is a mechanical effect, not a crowd: on synthetic data with zero reversal capital it reads about −1% of the momentum crowd.</p>
      </BentoCard>
    </div>
  );
}

function EventStudy({ et, factors }: { et: any; factors: string[] }) {
  return (
    <Section title="Event study around formation dates" subtitle={`Abnormal order imbalance (${MEASURES[et.measure] || et.measure}), projected on each strategy's own rebalancing trades, by day relative to formation. Placebo: the same trades ${et.factors?.[factors[0]]?.placebo_shift_days ?? 10} trading days later, when the strategy did not rebalance. A rebalancing crowd shows up as a bump in the shaded window at the real dates only.`}>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {factors.filter((k) => et.factors?.[k]?.real?.n_events).map((k, i) => {
          const v = et.factors[k];
          const rows = v.lags.map((s: number, j: number) => {
            const m = v.real.mean?.[j], se = v.real.se?.[j];
            return { lag: s, real: m, lo: m != null && se != null ? m - 2 * se : null, hi: m != null && se != null ? m + 2 * se : null,
                     placebo: v.placebo.mean?.[j] ?? null };
          });
          const w = v.real.window, pw = v.placebo.window;
          return (
            <BentoCard key={k} span="" title={k} eyebrow={`${fmtInt(v.real.n_events)} formations`}>
              <EventChart data={rows} color={SERIES[i % SERIES.length]} yFormat={fmtM} window={v.window} />
              <div className="mt-2 flex flex-wrap gap-2 text-xs">
                <Pill tone={sig(w?.t) ? (w.mean > 0 ? "ok" : "bad") : "neutral"}>days 0–4: {w ? fmtM(w.mean) : "—"} · t {tStr(w?.t)}</Pill>
                <Pill tone={sig(pw?.t) ? "warn" : "neutral"}>placebo: {pw ? fmtM(pw.mean) : "—"} · t {tStr(pw?.t)}</Pill>
              </div>
            </BentoCard>
          );
        })}
      </div>
    </Section>
  );
}

export default function Crowd() {
  const { data: f, error } = usePoll<any>("/api/features", 10000);
  if (error) return <div className="pt-10"><Empty title="Cannot reach the API">{error}</Empty></div>;
  if (!f) return <div className="pt-10"><Empty title="No real-data features yet">Run <Code>crowdrl build-features</Code> after extracting WRDS data. This page fills in automatically.</Empty></div>;
  const m = f.meta;
  const factors: string[] = m.factors || [];
  const cov = factors.map((k) => ({ factor: k, "days with readings": m.daily_readings?.[k], "days trades active": m.days_with_trade_vector_active?.[k] }));
  const omega = (m.omega || []).map((w: number, s: number) => ({ lag: `t+${s}`, share: w }));

  return (
    <div className="space-y-10 pt-8">
      <Section title="Crowd capital and the co-impact test" subtitle={`WRDS sample: ${fmtInt(m.n_days)} trading days, ${fmtInt(m.n_permnos)} stocks, ${factors.length} canonical factor strategies.`}>
        <CardSpotlight color={m.valid ? "rgba(52,211,153,0.10)" : "rgba(251,191,36,0.10)"}>
          <div className="flex items-start gap-3">
            {m.valid ? <CheckCircle2 className="mt-0.5 shrink-0 text-emerald-400" size={20} /> : <AlertTriangle className="mt-0.5 shrink-0 text-amber-400" size={20} />}
            <div className="min-w-0">
              <div className="font-display text-base font-semibold">{m.valid ? "Crowd estimates pass every check" : "Crowd estimates are not valid yet: Gate A is not a finding either way"}</div>
              {!m.valid && (
                <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-neutral-300">
                  {(m.validity_issues || []).map((s: string) => <li key={s}>{s}</li>)}
                </ul>
              )}
              <div className="mt-3 flex flex-wrap gap-2 text-xs">
                <Pill>filter innovation variance {fmt(m.filter_innovation_var)}</Pill>
                <Pill>measurement-noise scale {fmt(m.measurement_noise_scale)}</Pill>
                <Pill>13F anchors {m.anchors_13f}/{m.quarters_13f ?? "—"}</Pill>
                {m.fip_psi?.psi_estimated != null && <Pill>FIP ψ estimated {fmt(m.fip_psi.psi_estimated, 3)} (t {tStr(m.fip_psi.t)})</Pill>}
              </div>
            </div>
          </div>
        </CardSpotlight>
      </Section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {Object.entries(f.gate_a || {}).map(([k, g]: any) => <GateCard key={k} name={k} g={g} />)}
      </div>

      {f.gate_known_index && <KnownIndexGate g={f.gate_known_index} m={m} />}

      {f.gate_components && <GateComponents c={f.gate_components} />}

      {f.event_time && <EventStudy et={f.event_time} factors={factors} />}

      {f.robustness && Object.keys(f.robustness).length > 1 && (
        <Section title="Robustness across order-imbalance measures" subtitle="Everything above re-run with institution-size trades and with WRDS's own trade signing. A result that only shows up under one measure is fragile.">
          <Robustness rob={f.robustness} factors={factors} />
        </Section>
      )}

      <Section title="Filtered capital per strategy" subtitle="Posterior mean of the capital following each canonical factor ($M of gross exposure), with ±2 s.d. bands. Priors come from configs/wrds.yaml.">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {factors.map((k, i) => (
            <BentoCard key={k} span="" title={k} eyebrow={`prior ${fmtM(m.kappa_prior?.[k] ?? 0)} · last ${fmtM(m.kappa_last?.[k] ?? 0)}`}>
              <BandLine data={f.kappa || []} x="date" y={k} lo={`${k}__lo`} hi={`${k}__hi`} color={SERIES[i % SERIES.length]} yFormat={fmtM} height={200} name={k} />
              <div className="mt-2 flex flex-wrap gap-2 text-xs">
                <Pill>{m.formations_in_sample?.[k]} formations</Pill>
                <Pill tone={(m.kappa_share_days_significantly_negative?.[k] || 0) > 0.05 ? "warn" : "neutral"}>
                  {((m.kappa_share_days_significantly_negative?.[k] || 0) * 100).toFixed(0)}% days sig. negative</Pill>
              </div>
            </BentoCard>
          ))}
        </div>
      </Section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <BentoCard span="lg:col-span-2" title="Unwind probability and measurement-noise scale" eyebrow="IMM filter">
          <Lines data={f.regime || []} x="date" height={220}
            series={[{ key: "p_unwind", name: "P(unwind) (left)", color: "#fb7185" }, ...(f.regime?.[0]?.r_scale != null ? [{ key: "r_scale", name: "noise scale (right)", color: "#22d3ee", dashed: true, right: true }] : [])]}
            yFormat={(v) => v.toFixed(3)} yRightFormat={(v) => v.toFixed(1)} />
          <p className="mt-2 text-xs text-neutral-500">The noise scale multiplies the OLS variance of each daily reading, learned causally from past innovations (cross-stock correlation in order imbalance).</p>
        </BentoCard>
        <BentoCard span="" title="Execution profile ω" eyebrow="Share of a rebalance traded on each day">
          <Bars data={omega} x="lag" series={[{ key: "share", name: "share", color: "#a78bfa" }]} height={220} yFormat={(v) => v.toFixed(2)} />
        </BentoCard>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <BentoCard span="" title="Reading coverage" eyebrow="Daily regressions that produced a capital reading">
          <Bars data={cov} x="factor" layout="vertical" xWidth={96} height={Math.max(180, 44 * factors.length)}
            series={[{ key: "days trades active", color: "#475569" }, { key: "days with readings", color: "#22d3ee" }]} yFormat={(v) => v.toFixed(0)} />
          {m.daily_regressions_skipped && Object.keys(m.daily_regressions_skipped).length > 0 && (
            <p className="mt-2 text-xs text-neutral-500">Skipped: {Object.entries(m.daily_regressions_skipped).map(([k, v]) => `${k} (${v})`).join(", ")}</p>
          )}
        </BentoCard>
        <BentoCard span="" title="Daily capital readings" eyebrow="Raw regression coefficients before filtering ($M)">
          <Lines data={f.readings || []} x="date" height={Math.max(180, 44 * factors.length)} yFormat={fmtM}
            series={factors.map((k, i) => ({ key: k, color: SERIES[i % SERIES.length] }))} />
        </BentoCard>
      </div>
    </div>
  );
}
