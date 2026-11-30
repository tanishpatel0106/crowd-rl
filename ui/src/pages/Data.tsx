import React, { useState } from "react";
import { ChevronDown } from "lucide-react";
import { BentoCard, CardSpotlight, Code, Empty, NumberTicker, Pill, ProgressBar, Section } from "@/components/aceternity";
import { cn, fmtBytes, fmtDur, fmtInt, usePoll } from "@/lib/api";

export default function DataPage() {
  const { data: s, error } = usePoll<any>("/api/extract", 5000);
  const [open, setOpen] = useState<string | null>(null);
  if (error) return <div className="pt-10"><Empty title="Cannot read extraction status">{error}</Empty></div>;
  if (!s) return <div className="pt-10"><Empty title="No WRDS configuration">configs/wrds.yaml not found.</Empty></div>;
  const t = s.total;
  const n = t.done + t.stale + t.missing;
  return (
    <div className="space-y-8 pt-8">
      <Section title="WRDS extraction" subtitle={<>Live view of <Code>data/raw</Code> against the plan in <Code>configs/wrds.yaml</Code> ({s.sample?.start_year}–{s.sample?.end_year}). Same numbers as <Code>crowdrl extract --status</Code>.</>}>
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          {[["Files done", <><NumberTicker value={t.done} /><span className="text-lg text-neutral-500">/{n}</span></>],
            ["Rows downloaded", <NumberTicker value={t.rows} format={(v) => fmtInt(v)} />],
            ["On disk", fmtBytes(t.bytes)],
            ["Time left (past speed)", t.eta_sec ? `~${fmtDur(t.eta_sec)}` : t.missing + t.stale ? "—" : "complete"]].map(([k, v]: any) => (
            <CardSpotlight key={k}><div className="text-xs text-neutral-500">{k}</div><div className="mt-1 font-display text-2xl font-semibold tabular-nums">{v}</div></CardSpotlight>
          ))}
        </div>
        <ProgressBar value={t.done / Math.max(1, n)} tone="emerald" />
      </Section>

      <BentoCard span="" title="By table">
        <div className="divide-y divide-white/[0.05]">
          {s.groups.map((g: any) => {
            const tot = g.done + g.stale + g.missing;
            return (
              <div key={g.group} className="py-3">
                <button onClick={() => setOpen(open === g.group ? null : g.group)} className="flex w-full flex-wrap items-center gap-x-4 gap-y-2 text-left">
                  <span className="w-40 shrink-0 font-mono text-[13px] text-neutral-200">{g.group}</span>
                  <span className="min-w-[120px] flex-1"><ProgressBar value={g.done / Math.max(1, tot)} tone={g.done === tot ? "emerald" : "cyan"} /></span>
                  <span className="w-20 text-right text-sm tabular-nums text-neutral-300">{g.done}/{tot}</span>
                  <span className="w-28 text-right text-sm tabular-nums text-neutral-400">{fmtInt(g.rows)} rows</span>
                  <span className="w-20 text-right text-sm tabular-nums text-neutral-500">{fmtBytes(g.bytes)}</span>
                  {g.stale > 0 && <Pill tone="warn">{g.stale} stale</Pill>}
                  <ChevronDown size={16} className={cn("text-neutral-500 transition", open === g.group && "rotate-180")} />
                </button>
                {open === g.group && (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {g.files.map((f: any) => (
                      <span key={f.label} title={f.rows != null ? `${fmtInt(f.rows)} rows` : f.status}
                        className={cn("rounded-md border px-2 py-0.5 font-mono text-[11px]",
                          f.status === "done" ? "border-emerald-400/30 bg-emerald-400/10 text-emerald-200"
                            : f.status === "stale" ? "border-amber-400/30 bg-amber-400/10 text-amber-200" : "border-white/10 text-neutral-500")}>
                        {f.label}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </BentoCard>
    </div>
  );
}
