/* Aceternity-style building blocks, written for this app (Tailwind + Framer Motion):
   Spotlight, GridBackground, BentoGrid/BentoCard, CardSpotlight, MovingBorderCard, AnimatedTabs,
   NumberTicker, Pill, ProgressBar, Section. */
import React, { useEffect, useRef, useState } from "react";
import { animate, motion, useMotionTemplate, useMotionValue, useReducedMotion } from "framer-motion";
import { cn } from "@/lib/api";

export function Spotlight({ className, fill = "#22d3ee" }: { className?: string; fill?: string }) {
  return (
    <svg
      className={cn("pointer-events-none absolute z-0 h-[169%] w-[138%] opacity-0 animate-spotlight lg:w-[84%]", className)}
      xmlns="http://www.w3.org/2000/svg" viewBox="0 0 3787 2842" fill="none" aria-hidden
    >
      <g filter="url(#spot)">
        <ellipse cx="1924.71" cy="273.501" rx="1924.71" ry="273.501"
          transform="matrix(-0.822377 -0.568943 -0.568943 0.822377 3631.88 2291.09)" fill={fill} fillOpacity="0.16" />
      </g>
      <defs>
        <filter id="spot" x="0.86" y="0.84" width="3785.16" height="2840.26" filterUnits="userSpaceOnUse" colorInterpolationFilters="sRGB">
          <feFlood floodOpacity="0" result="b" />
          <feBlend in="SourceGraphic" in2="b" result="s" />
          <feGaussianBlur stdDeviation="151" result="g" />
        </filter>
      </defs>
    </svg>
  );
}

export function GridBackground({ children, className }: { children?: React.ReactNode; className?: string }) {
  return (
    <div className={cn("relative w-full", className)}>
      <div
        className="pointer-events-none absolute inset-0 [background-size:44px_44px] [background-image:linear-gradient(to_right,rgba(148,163,184,0.07)_1px,transparent_1px),linear-gradient(to_bottom,rgba(148,163,184,0.07)_1px,transparent_1px)] [mask-image:radial-gradient(ellipse_at_top,black_30%,transparent_75%)]"
        aria-hidden
      />
      <div className="relative">{children}</div>
    </div>
  );
}

export function BentoGrid({ className, children }: { className?: string; children: React.ReactNode }) {
  return <div className={cn("grid grid-cols-1 gap-4 md:grid-cols-6", className)}>{children}</div>;
}

/** Card whose border glow and background highlight follow the pointer. */
export function CardSpotlight({ className, children, color = "rgba(34,211,238,0.10)", ...rest }:
  { className?: string; children: React.ReactNode; color?: string } & React.HTMLAttributes<HTMLDivElement>) {
  const x = useMotionValue(-300), y = useMotionValue(-300);
  const bg = useMotionTemplate`radial-gradient(420px circle at ${x}px ${y}px, ${color}, transparent 70%)`;
  return (
    <div
      {...rest}
      onMouseMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); x.set(e.clientX - r.left); y.set(e.clientY - r.top); }}
      onMouseLeave={() => { x.set(-300); y.set(-300); }}
      className={cn("group relative overflow-hidden rounded-2xl border border-white/[0.08] bg-ink-900/80 p-5 backdrop-blur",
        "transition-colors hover:border-white/[0.16]", className)}
    >
      <motion.div className="pointer-events-none absolute inset-0" style={{ background: bg }} aria-hidden />
      <div className="relative min-w-0">{children}</div>
    </div>
  );
}

export function BentoCard({ title, eyebrow, icon, className, children, span = "md:col-span-2" }:
  { title?: React.ReactNode; eyebrow?: string; icon?: React.ReactNode; className?: string; children?: React.ReactNode; span?: string }) {
  return (
    <motion.div className={cn(span, "min-w-0")} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, ease: "easeOut" }}>
      <CardSpotlight className={cn("h-full", className)}>
        {(title || eyebrow) && (
          <div className="mb-3 flex items-start justify-between gap-3">
            <div className="min-w-0">
              {eyebrow && <div className="text-[11px] uppercase tracking-[0.14em] text-neutral-500">{eyebrow}</div>}
              {title && <div className="font-display text-[15px] font-semibold text-neutral-100">{title}</div>}
            </div>
            {icon && <div className="text-neutral-500">{icon}</div>}
          </div>
        )}
        {children}
      </CardSpotlight>
    </motion.div>
  );
}

/** Card with a light travelling around its border (for the one thing that needs attention). */
export function MovingBorderCard({ children, className, duration = 5, tone = "cyan" }:
  { children: React.ReactNode; className?: string; duration?: number; tone?: "cyan" | "amber" | "rose" | "emerald" }) {
  const reduce = useReducedMotion();
  const c = { cyan: "#22d3ee", amber: "#fbbf24", rose: "#fb7185", emerald: "#34d399" }[tone];
  return (
    <div className={cn("relative overflow-hidden rounded-2xl p-[1px]", className)}>
      <motion.div
        className="absolute -inset-[150%]"
        style={{ background: `conic-gradient(from 0deg, transparent 0 300deg, ${c} 330deg, transparent 360deg)` }}
        animate={reduce ? {} : { rotate: 360 }}
        transition={{ duration, repeat: Infinity, ease: "linear" }}
        aria-hidden
      />
      <div className="relative h-full rounded-2xl bg-ink-900 p-5">{children}</div>
    </div>
  );
}

export function AnimatedTabs<T extends string>({ tabs, value, onChange, layoutId = "tab", size = "md", nowrap = false }:
  { tabs: { id: T; label: React.ReactNode }[]; value: T; onChange: (v: T) => void; layoutId?: string; size?: "sm" | "md"; nowrap?: boolean }) {
  return (
    <div className={cn("flex gap-1 rounded-full border border-white/[0.08] bg-ink-900/70 p-1", nowrap ? "w-max flex-nowrap" : "max-w-full flex-wrap")}>
      {tabs.map((t) => (
        <button key={t.id} onClick={() => onChange(t.id)}
          className={cn("relative rounded-full font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-cyan-400/60",
            size === "sm" ? "px-3 py-1 text-xs" : "px-4 py-1.5 text-sm",
            value === t.id ? "text-ink-950" : "text-neutral-400 hover:text-neutral-100")}>
          {value === t.id && (
            <motion.span layoutId={layoutId} className="absolute inset-0 rounded-full bg-neutral-100"
              transition={{ type: "spring", bounce: 0.18, duration: 0.5 }} />
          )}
          <span className="relative whitespace-nowrap">{t.label}</span>
        </button>
      ))}
    </div>
  );
}

export function NumberTicker({ value, format = (v: number) => v.toFixed(0), className }:
  { value: number | null | undefined; format?: (v: number) => string; className?: string }) {
  const [shown, setShown] = useState<number>(0);
  const prev = useRef(0);
  const reduce = useReducedMotion();
  useEffect(() => {
    if (value == null || !isFinite(value)) return;
    if (reduce) { setShown(value); return; }
    const c = animate(prev.current, value, { duration: 0.9, ease: "easeOut", onUpdate: (v) => setShown(v) });
    prev.current = value;
    return () => c.stop();
  }, [value, reduce]);
  return <span className={cn("tabular-nums", className)}>{value == null || !isFinite(value) ? "—" : format(shown)}</span>;
}

export function Pill({ tone = "neutral", children, className }:
  { tone?: "ok" | "warn" | "bad" | "info" | "neutral" | "live"; children: React.ReactNode; className?: string }) {
  const t = {
    ok: "border-emerald-400/30 bg-emerald-400/10 text-emerald-300",
    warn: "border-amber-400/30 bg-amber-400/10 text-amber-300",
    bad: "border-rose-400/30 bg-rose-400/10 text-rose-300",
    info: "border-cyan-400/30 bg-cyan-400/10 text-cyan-300",
    neutral: "border-white/10 bg-white/5 text-neutral-300",
    live: "border-cyan-400/40 bg-cyan-400/10 text-cyan-200",
  }[tone];
  return (
    <span className={cn("inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-xs font-medium", t, className)}>
      {tone === "live" && <span className="relative flex h-1.5 w-1.5"><span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-cyan-300 opacity-75" /><span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-cyan-300" /></span>}
      {children}
    </span>
  );
}

export function ProgressBar({ value, tone = "cyan", className }: { value: number; tone?: "cyan" | "emerald" | "amber"; className?: string }) {
  const c = { cyan: "from-cyan-400 to-sky-500", emerald: "from-emerald-400 to-teal-500", amber: "from-amber-300 to-orange-400" }[tone];
  return (
    <div className={cn("h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]", className)}>
      <motion.div className={cn("h-full rounded-full bg-gradient-to-r", c)} initial={{ width: 0 }}
        animate={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} transition={{ duration: 0.8, ease: "easeOut" }} />
    </div>
  );
}

export function Section({ title, subtitle, right, children, id }:
  { title: string; subtitle?: React.ReactNode; right?: React.ReactNode; children: React.ReactNode; id?: string }) {
  return (
    <section id={id} className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h2 className="font-display text-xl font-semibold tracking-tight text-neutral-50 [text-wrap:balance]">{title}</h2>
          {subtitle && <p className="mt-1 max-w-[72ch] text-sm text-neutral-400">{subtitle}</p>}
        </div>
        {right}
      </div>
      {children}
    </section>
  );
}

export function Empty({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="rounded-2xl border border-dashed border-white/10 bg-ink-900/40 p-8 text-center">
      <div className="font-display text-base font-semibold text-neutral-200">{title}</div>
      <div className="mx-auto mt-2 max-w-[60ch] text-sm text-neutral-400">{children}</div>
    </div>
  );
}

export function Code({ children }: { children: React.ReactNode }) {
  return <code className="rounded-md border border-white/10 bg-black/40 px-1.5 py-0.5 font-mono text-[12px] text-cyan-200">{children}</code>;
}
