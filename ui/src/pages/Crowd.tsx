import React from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";
import { BentoCard, CardSpotlight, Code, Empty, Pill, Section } from "@/components/aceternity";
import { BandLine, Bars, Lines } from "@/components/charts";
import { fmt, fmtInt, SERIES, usePoll } from "@/lib/api";

const fmtM = (v: number) => (Math.abs(v) >= 1000 ? `$${(v / 1000).toFixed(1)}B` : `$${v.toFixed(0)}M`);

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
              </div>
            </div>
          </div>
        </CardSpotlight>
      </Section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {Object.entries(f.gate_a || {}).map(([k, g]: any) => <GateCard key={k} name={k} g={g} />)}
      </div>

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
