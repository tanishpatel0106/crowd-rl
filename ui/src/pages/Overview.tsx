import React from "react";
import { motion } from "framer-motion";
import { Activity, ArrowRight, CheckCircle2, CircleDashed, Database, Scale, Users, XCircle } from "lucide-react";
import { BentoCard, BentoGrid, GridBackground, MovingBorderCard, NumberTicker, Pill, ProgressBar, Spotlight } from "@/components/aceternity";
import { fmt, fmtAum, fmtDur, fmtInt, POLICY, usePoll } from "@/lib/api";

const centralY = (o: any) => {
  const ys = Object.keys(o?.decision || {});
  return ys.includes("1.0") ? "1.0" : ys[Math.floor(ys.length / 2)];
};

export default function Overview({ go }: { go: (p: any) => void }) {
  const { data: o } = usePoll<any>("/api/overview", 5000);
  const Y = centralY(o);
  const dec = o?.decision?.[Y];
  const cap = o?.capacity?.[Y] || {};
  const share = dec?.P2_share_of_P3_gain;
  const gmax = o?.aum_grid ? Math.max(...o.aum_grid) : 20000;
  const feats = o?.features;
  const ext = o?.extract;
  const steps = [
    { label: "Extract WRDS", done: ext && ext.done > 0 && ext.missing + ext.stale === 0, partial: ext && ext.done > 0 },
    { label: "Build features", done: !!o?.has_features },
    { label: "Gate A valid", done: feats?.valid === true, bad: feats && feats.valid === false },
    { label: "Calibrate & replay", done: false },
    { label: "Train RL", done: (o?.runs?.total || 0) > 0 },
    { label: "Capacity curves", done: !!o?.has_evaluation },
  ];

  return (
    <div className="space-y-8">
      <GridBackground className="-mx-4 overflow-hidden px-4 sm:-mx-6 sm:px-6">
        <div className="relative pb-10 pt-14">
          <Spotlight className="-top-40 left-0 md:-top-20 md:left-40" />
          <Spotlight className="-top-10 right-0 hidden md:block" fill="#d946ef" />
          <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }} className="relative max-w-3xl">
            <Pill tone="info">Co-impact-aware reinforcement learning</Pill>
            <h1 className="mt-4 font-display text-4xl font-semibold tracking-tight text-transparent [text-wrap:balance] sm:text-5xl bg-clip-text bg-gradient-to-b from-white to-neutral-400">
              Trading against the crowd
            </h1>
            <p className="mt-4 max-w-[62ch] text-[15px] leading-relaxed text-neutral-400">
              {share != null ? (
                <>At the central impact setting the crowd-aware oracle captures{" "}
                  <span className="font-semibold text-neutral-100">{(share * 100).toFixed(0)}%</span> of the RL policy&rsquo;s capacity gain over
                  Gârleanu–Pedersen, so by the pre-registered rule <span className="font-semibold text-neutral-100">{dec?.rl_needed ? "RL adds capacity" : "RL is not needed"}</span>{" "}
                  in the synthetic market. Real-data features are{" "}
                  {feats ? <span className={feats.valid ? "text-emerald-300" : "text-amber-300"}>{feats.valid ? "valid" : "not yet valid"}</span> : "not built yet"}.</>
              ) : "Run `crowdrl evaluate` to produce capacity curves; results appear here automatically."}
            </p>
          </motion.div>
        </div>
      </GridBackground>

      <BentoGrid>
        <div className="md:col-span-3 min-w-0">
          <MovingBorderCard tone={dec ? (dec.rl_needed ? "emerald" : "amber") : "cyan"} className="h-full">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="text-[11px] uppercase tracking-[0.14em] text-neutral-500">Pre-registered kill criterion</div>
                <div className="mt-1 font-display text-[15px] font-semibold">Share of RL&rsquo;s capacity gain the oracle already captures</div>
              </div>
              <Scale size={18} className="text-neutral-500" />
            </div>
            <div className="mt-4 grid grid-cols-3 gap-3">
              {Object.entries(o?.decision || {}).map(([y, d]: any) => (
                <div key={y} className="rounded-xl border border-white/[0.06] bg-black/20 p-3">
                  <div className="text-xs text-neutral-500">Y = {y}</div>
                  <div className="mt-1 font-display text-2xl font-semibold tabular-nums">
                    {d.P2_share_of_P3_gain == null ? "—" : <NumberTicker value={d.P2_share_of_P3_gain * 100} format={(v) => `${v.toFixed(0)}%`} />}
                  </div>
                  <div className="mt-2"><Pill tone={d.rl_needed == null ? "neutral" : d.rl_needed ? "ok" : "warn"}>{d.rl_needed == null ? "undefined" : d.rl_needed ? "RL needed" : "RL not needed"}</Pill></div>
                </div>
              ))}
            </div>
            <p className="mt-3 text-xs text-neutral-500">Threshold 90%. Above it, the gain comes from crowd information and analytical control.
              Above 100% the oracle on its own gains more capacity than the RL policy built on it.</p>
          </MovingBorderCard>
        </div>

        <BentoCard span="md:col-span-3" eyebrow={`Synthetic market · Y = ${Y ?? "—"}`} title="Capacity (AUM where net IR halves)">
          <div className="grid grid-cols-3 gap-3">
            {["P1", "P2", "P3"].map((p) => (
              <div key={p} className="rounded-xl border border-white/[0.06] bg-black/20 p-3">
                <div className="flex items-center gap-2 text-xs text-neutral-400">
                  <span className="h-2 w-2 rounded-full" style={{ background: POLICY[p].color }} />{p} {POLICY[p].name}
                </div>
                <div className="mt-1 font-display text-2xl font-semibold tabular-nums">
                  {cap[p] == null ? `> ${fmtAum(gmax)}` : <NumberTicker value={cap[p]} format={fmtAum} />}
                </div>
              </div>
            ))}
          </div>
          <button onClick={() => go("capacity")} className="mt-4 inline-flex items-center gap-1 text-sm text-cyan-300 hover:text-cyan-200">
            Capacity curves <ArrowRight size={14} />
          </button>
        </BentoCard>

        <BentoCard span="md:col-span-2" eyebrow="Real data (WRDS)" title="Crowd features & Gate A" icon={<Users size={18} />}>
          {feats ? (
            <div className="space-y-3 text-sm">
              <div className="flex flex-wrap items-center gap-2">
                <Pill tone={feats.valid ? "ok" : "warn"}>{feats.valid ? "valid" : "not valid yet"}</Pill>
                <span className="text-neutral-400">{fmtInt(feats.n_days)} days · {feats.factors?.length} factors</span>
              </div>
              {Object.entries(o?.gate_a || {}).map(([k, g]: any) => (
                <div key={k} className="flex items-center justify-between rounded-lg bg-black/20 px-3 py-2">
                  <span className="text-neutral-300">Gate A ({k})</span>
                  <span className="tabular-nums text-neutral-400">t = {fmt(g.t)}</span>
                </div>
              ))}
              {!feats.valid && <p className="text-xs text-amber-200/80">{feats.validity_issues?.length} check(s) failing. See the Crowd page.</p>}
            </div>
          ) : <p className="text-sm text-neutral-400">Run <code className="text-cyan-200">crowdrl build-features</code> to see crowd capital and Gate A here.</p>}
          <button onClick={() => go("crowd")} className="mt-4 inline-flex items-center gap-1 text-sm text-cyan-300 hover:text-cyan-200">Crowd page <ArrowRight size={14} /></button>
        </BentoCard>

        <BentoCard span="md:col-span-2" eyebrow="Reinforcement learning" title="Training runs" icon={<Activity size={18} />}>
          <div className="space-y-2">
            {(o?.runs?.latest || []).map((r: any) => (
              <div key={r.id} className="rounded-lg bg-black/20 px-3 py-2">
                <div className="flex items-center justify-between gap-2 text-sm">
                  <span className="truncate text-neutral-200">{r.kind} <span className="text-neutral-500">seed {r.seed}{r.tag ? ` · ${r.tag}` : ""}</span></span>
                  <Pill tone={r.state === "running" ? "live" : r.state === "failed" ? "bad" : "neutral"}>{r.state}</Pill>
                </div>
                {r.total_iters ? <ProgressBar className="mt-2" value={(r.iter || 0) / r.total_iters} /> : null}
              </div>
            ))}
            {!o?.runs?.total && <p className="text-sm text-neutral-400">No runs yet. <code className="text-cyan-200">crowdrl train</code></p>}
          </div>
          <button onClick={() => go("training")} className="mt-4 inline-flex items-center gap-1 text-sm text-cyan-300 hover:text-cyan-200">Training metrics <ArrowRight size={14} /></button>
        </BentoCard>

        <BentoCard span="md:col-span-2" eyebrow="WRDS extraction" title="Downloaded data" icon={<Database size={18} />}>
          {ext ? (
            <div className="space-y-3">
              <div className="flex items-baseline justify-between">
                <span className="font-display text-3xl font-semibold tabular-nums">{ext.done}<span className="text-lg text-neutral-500">/{ext.done + ext.missing + ext.stale}</span></span>
                <span className="text-sm text-neutral-400">files</span>
              </div>
              <ProgressBar value={ext.done / Math.max(1, ext.done + ext.missing + ext.stale)} tone="emerald" />
              <div className="flex justify-between text-xs text-neutral-400">
                <span>{fmtInt(ext.rows)} rows</span>
                <span>{ext.eta_sec ? `~${fmtDur(ext.eta_sec)} left at past speed` : ext.missing + ext.stale ? "" : "complete"}</span>
              </div>
            </div>
          ) : <p className="text-sm text-neutral-400">No WRDS config found.</p>}
          <button onClick={() => go("data")} className="mt-4 inline-flex items-center gap-1 text-sm text-cyan-300 hover:text-cyan-200">Data status <ArrowRight size={14} /></button>
        </BentoCard>

        <BentoCard span="md:col-span-6" eyebrow="Pipeline" title="Where the project stands">
          <ol className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {steps.map((s, i) => (
              <li key={s.label} className="flex items-center gap-2 rounded-xl border border-white/[0.06] bg-black/20 px-3 py-2.5 text-sm">
                {s.done ? <CheckCircle2 size={16} className="shrink-0 text-emerald-400" /> : s.bad ? <XCircle size={16} className="shrink-0 text-amber-400" />
                  : <CircleDashed size={16} className="shrink-0 text-neutral-500" />}
                <span className="text-neutral-500 tabular-nums">{i + 1}</span>
                <span className="truncate text-neutral-200">{s.label}</span>
              </li>
            ))}
          </ol>
        </BentoCard>
      </BentoGrid>
    </div>
  );
}
