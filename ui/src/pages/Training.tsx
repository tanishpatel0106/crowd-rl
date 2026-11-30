import { AssumedCrowdBanner } from "@/components/AssumedCrowd";
import React, { useEffect, useMemo, useState } from "react";
import { AnimatedTabs, BentoCard, CardSpotlight, Code, Empty, Pill, ProgressBar, Section } from "@/components/aceternity";
import { BandLine, Lines } from "@/components/charts";
import { cn, fmt, fmtDur, POLICY, usePoll } from "@/lib/api";

const ema = (rows: any[], keys: string[], a: number) => {
  if (!a) return rows;
  const out: any[] = []; const prev: any = {};
  for (const r of rows) {
    const o: any = { ...r };
    for (const k of keys) if (r[k] != null) { prev[k] = prev[k] == null ? r[k] : a * prev[k] + (1 - a) * r[k]; o[k] = prev[k]; }
    out.push(o);
  }
  return out;
};

const GROUPS: Record<string, { title: string; note: string; series: { key: string; name: string }[]; fmt?: (v: number) => string }[]> = {
  pathwise: [
    { title: "Objective", note: "Training loss = −(discounted reward + oracle continuation value) / AUM, per episode. Lower is better.",
      series: [{ key: "loss", name: "loss" }], fmt: (v) => v.toFixed(4) },
    { title: "P&L components (bp of AUM / yr)", note: "Training batch, expected P&L (Rao-Blackwellised).",
      series: [{ key: "net_pnl_bp", name: "net P&L" }, { key: "gross_pnl_bp", name: "gross P&L" }, { key: "cost_bp", name: "trading cost" }, { key: "risk_penalty_bp", name: "risk penalty" }],
      fmt: (v) => v.toFixed(0) },
    { title: "Deviation from the oracle", note: "Mean |m − 1| (speed multiplier) and mean |tilt| as a fraction of daily volume. The residual penalty keeps these small unless deviating pays.",
      series: [{ key: "mean_abs_m_minus_1", name: "|m − 1|" }, { key: "mean_abs_tilt_adv", name: "|tilt| / ADV" }], fmt: (v) => v.toFixed(4) },
    { title: "Constraints & trading", note: "Share of trades changed by the constraint layer, daily turnover and gross leverage (× AUM).",
      series: [{ key: "projection_pressure", name: "projection pressure" }, { key: "turnover_daily", name: "turnover" }, { key: "gross_leverage", name: "leverage" }],
      fmt: (v) => v.toFixed(3) },
    { title: "Optimisation", note: "Gradient norm before clipping at 1.0.", series: [{ key: "grad_norm", name: "‖∇‖" }], fmt: (v) => v.toFixed(4) },
  ],
  ppo: [
    { title: "Episode reward (per AUM)", note: "Sum of per-step rewards over the episode, including the oracle continuation value.",
      series: [{ key: "mean_episode_reward_per_aum", name: "reward" }], fmt: (v) => v.toFixed(4) },
    { title: "Losses", note: "Clipped surrogate policy loss and value loss.", series: [{ key: "policy_loss", name: "policy" }, { key: "value_loss", name: "value" }], fmt: (v) => v.toFixed(3) },
    { title: "Exploration & step size", note: "Entropy, policy std, approximate KL and clip fraction.",
      series: [{ key: "entropy", name: "entropy" }, { key: "policy_std", name: "std" }, { key: "approx_kl", name: "KL" }, { key: "clip_frac", name: "clip frac" }], fmt: (v) => v.toFixed(3) },
    { title: "P&L components (bp of AUM / yr)", note: "Sampled-policy batch.",
      series: [{ key: "net_pnl_bp", name: "net P&L" }, { key: "cost_bp", name: "trading cost" }, { key: "risk_penalty_bp", name: "risk penalty" }], fmt: (v) => v.toFixed(0) },
  ],
};

function MDPCard() {
  const rows: [string, React.ReactNode][] = [
    ["Step / episode", "1 trading day; 63-day episodes (one quarter). AUM, impact coefficient Y and decay β drawn per episode."],
    ["State", "Per stock (17): position, oracle trade & target, Markowitz aim (÷ ADV); 3 signals; crowd-flow forecast t…t+4 (÷ ADV); days to crowd rebalance; carried dislocation (÷ σ); σ; spread; Yσ. Global (11): crowd capital & uncertainty per strategy, unwind probability, log AUM, gross, risk use, days to month-end."],
    ["Action", <>Per stock speed multiplier <i>m</i> ∈ (0, 2) and tilt |<i>b</i>| ≤ 0.02·ADV; proposed trade ũ = m·Δx<sub>oracle</sub> + b, projected by a differentiable QP onto risk, position, turnover and neutrality limits.</>],
    ["Reward", <>xₜ·rₜ₊₁ − ½γ xₜᵀΣxₜ − costₜ − λ<sub>res</sub>·AUM·Σ[(m−1)² + (b/V)²]; cost = u·(D + ⅔I) + ½s|u|, I = Yσ·sign(z)√|z|, z = (u + q)/V (own + crowd flow).</>],
    ["Loss", <>P3/P4/P6: −mean[(Σ δᵗRₜ + δᵀ V<sub>oracle</sub>(s<sub>T</sub>)) / AUM], back-propagated through the simulated episode (pathwise). P5: PPO clipped surrogate + 0.5·value loss − 0.001·entropy.</>],
    ["Target", "None: no labels. The policy directly maximises risk-adjusted net P&L; the analytical oracle is the baseline it corrects, not a target."],
  ];
  return (
    <BentoCard span="" eyebrow="How the agent is trained" title="Markov decision process">
      <dl className="grid grid-cols-1 gap-x-6 gap-y-3 text-sm md:grid-cols-2">
        {rows.map(([k, v]) => (
          <div key={k} className="min-w-0"><dt className="text-xs uppercase tracking-[0.12em] text-neutral-500">{k}</dt>
            <dd className="mt-1 text-neutral-300">{v}</dd></div>
        ))}
      </dl>
      <p className="mt-4 text-xs text-neutral-500">Trained in the synthetic co-impact market (<Code>env/synthetic_env.py</Code>) until the calibrated replay is in place.</p>
    </BentoCard>
  );
}

export default function Training() {
  const { data: runs, error } = usePoll<any[]>("/api/runs", 4000);
  const [sel, setSel] = useState<string | null>(null);
  const [smooth, setSmooth] = useState<string>("0.6");
  useEffect(() => { if (!sel && runs?.length) setSel(runs[0].id); }, [runs, sel]);
  const cur = runs?.find((r) => r.id === sel);
  const { data: det } = usePoll<any>(sel ? `/api/runs/${encodeURIComponent(sel)}` : null, cur?.state === "running" ? 3000 : 0);
  const kind = cur?.kind === "P5" ? "ppo" : "pathwise";
  const metrics = det?.metrics || [];
  const evals = (det?.evals || []).map((e: any) => ({
    ...e,
    gain_bp: e.heldout_gain_vs_oracle_per_aum != null ? e.heldout_gain_vs_oracle_per_aum * 1e4 * 4 : null,
    lo: e.heldout_gain_se != null ? (e.heldout_gain_vs_oracle_per_aum - 2 * e.heldout_gain_se) * 1e4 * 4 : null,
    hi: e.heldout_gain_se != null ? (e.heldout_gain_vs_oracle_per_aum + 2 * e.heldout_gain_se) * 1e4 * 4 : null,
  }));
  const groups = GROUPS[kind];
  const smoothed = useMemo(() => ema(metrics, groups.flatMap((g) => g.series.map((s) => s.key)), Number(smooth)), [metrics, smooth, kind]);

  if (error) return <div className="pt-10"><Empty title="Cannot reach the API">{error}</Empty></div>;
  if (runs && !runs.length) return <div className="space-y-8 pt-10"><Empty title="No training runs yet">Start one with <Code>crowdrl train --policies P3</Code>; it appears here live.</Empty><MDPCard /></div>;

  return (
    <div className="space-y-6 pt-8">
    <AssumedCrowdBanner />
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[300px_minmax(0,1fr)]">
      <aside className="space-y-2 lg:sticky lg:top-20 lg:self-start">
        <div className="mb-2 text-xs uppercase tracking-[0.14em] text-neutral-500">Runs</div>
        <div className="max-h-[75vh] space-y-2 overflow-y-auto pr-1">
          {(runs || []).map((r) => (
            <button key={r.id} onClick={() => setSel(r.id)}
              className={cn("w-full rounded-xl border p-3 text-left transition",
                sel === r.id ? "border-cyan-400/40 bg-cyan-400/[0.06]" : "border-white/[0.06] bg-ink-900/60 hover:border-white/15")}>
              <div className="flex items-center justify-between gap-2">
                <span className="flex min-w-0 items-center gap-2 text-sm font-medium">
                  <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: POLICY[r.kind]?.color || "#94a3b8" }} />
                  <span className="truncate">{r.kind} · seed {r.seed}</span>
                </span>
                <Pill tone={r.state === "running" ? "live" : r.state === "failed" ? "bad" : "neutral"}>{r.state}</Pill>
              </div>
              <div className="mt-1 truncate text-xs text-neutral-500">{r.tag || POLICY[r.kind]?.name} · {r.started || r.id.slice(0, 15)}</div>
              {r.total_iters ? <ProgressBar className="mt-2" value={(r.iter || 0) / r.total_iters} /> : null}
            </button>
          ))}
        </div>
      </aside>

      <div className="min-w-0 space-y-6">
        {cur && (
          <CardSpotlight>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="min-w-0">
                <div className="text-xs uppercase tracking-[0.14em] text-neutral-500">{POLICY[cur.kind]?.name}</div>
                <div className="mt-1 font-display text-2xl font-semibold">{cur.kind} · seed {cur.seed}</div>
                <div className="mt-1 truncate text-xs text-neutral-500">{cur.id}</div>
              </div>
              <div className="grid grid-cols-3 gap-6 text-sm tabular-nums">
                <div><div className="text-xs text-neutral-500">Iteration</div><div className="mt-1 text-lg">{cur.iter ?? "—"}<span className="text-neutral-500">/{cur.total_iters ?? "—"}</span></div></div>
                <div><div className="text-xs text-neutral-500">Elapsed</div><div className="mt-1 text-lg">{fmtDur(cur.elapsed_sec)}</div></div>
                <div><div className="text-xs text-neutral-500">{cur.state === "running" ? "ETA" : "State"}</div>
                  <div className="mt-1 text-lg">{cur.state === "running" ? fmtDur(cur.eta_sec) : cur.state}</div></div>
              </div>
            </div>
            {cur.total_iters ? <ProgressBar className="mt-4" value={(cur.iter || 0) / cur.total_iters} /> : null}
            {cur.error && <p className="mt-3 text-sm text-rose-300">{cur.error}</p>}
          </CardSpotlight>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-display text-xl font-semibold">Metrics</h2>
          <div className="flex items-center gap-2 text-xs text-neutral-500">Smoothing
            <AnimatedTabs tabs={[{ id: "0", label: "off" }, { id: "0.6", label: "light" }, { id: "0.9", label: "heavy" }]} value={smooth} onChange={setSmooth} layoutId="smooth" size="sm" />
          </div>
        </div>

        {kind === "pathwise" && (
          <BentoCard span="" eyebrow="Held-out episodes (fixed paths, realised returns)" title="Gain over the analytical oracle (bp of AUM / yr, ±2 s.e.)">
            {evals.length ? (
              <>
                <BandLine data={evals} x="iter" y="gain_bp" lo="lo" hi="hi" color="#f472b6" name="gain vs oracle" yFormat={(v) => v.toFixed(0)} height={220} />
                <p className="mt-2 text-xs text-neutral-500">Above zero: the residual policy beats the oracle on paths it never trained on.</p>
              </>
            ) : <p className="text-sm text-neutral-400">No held-out evaluations logged for this run.</p>}
          </BentoCard>
        )}

        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          {groups.map((g) => {
            const present = g.series.filter((s) => smoothed.some((m: any) => m[s.key] != null));
            if (!present.length) return null;
            return (
              <BentoCard key={g.title} span="" title={g.title}>
                <Lines data={smoothed} x="iter" height={220} yFormat={g.fmt} series={present} />
                <p className="mt-2 text-xs text-neutral-500">{g.note}</p>
              </BentoCard>
            );
          })}
        </div>
        {!metrics.length && det && <Empty title="No metrics yet">This run has not logged an iteration yet.</Empty>}
        <MDPCard />
      </div>
    </div>
    </div>
  );
}
