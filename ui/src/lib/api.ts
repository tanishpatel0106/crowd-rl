import { useEffect, useRef, useState } from "react";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export const cn = (...c: ClassValue[]) => twMerge(clsx(c));

/** Fetch JSON from the local API; re-fetch every `interval` ms (0 = once). */
export function usePoll<T = any>(url: string | null, interval = 0) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    if (!url) return;
    let timer: any;
    const load = async () => {
      try {
        const r = await fetch(url);
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
        const j = await r.json();
        if (alive.current) { setData(j); setError(null); }
      } catch (e: any) {
        if (alive.current) setError(e.message || String(e));
      } finally {
        if (alive.current) setLoading(false);
        if (interval && alive.current) timer = setTimeout(load, interval);
      }
    };
    setLoading(true);
    load();
    return () => { alive.current = false; clearTimeout(timer); };
  }, [url, interval]);
  return { data, error, loading };
}

export const fmtAum = (v: number | null | undefined) => {
  if (v == null || !isFinite(v)) return "> grid";
  return v >= 1000 ? `$${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}B` : `$${v.toFixed(0)}M`;
};
export const fmt = (v: any, d = 2) => (v == null || (typeof v === "number" && !isFinite(v)) ? "—" : Number(v).toFixed(d));
export const fmtInt = (v: any) => (v == null ? "—" : Math.round(Number(v)).toLocaleString());
export const fmtPct = (v: any, d = 0) => (v == null ? "—" : `${(100 * Number(v)).toFixed(d)}%`);
export const fmtDur = (s: any) => {
  if (s == null) return "—";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : `${m}m ${String(r).padStart(2, "0")}s`;
};
export const fmtBytes = (n: any) => {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; let x = Number(n);
  while (x >= 1024 && i < u.length - 1) { x /= 1024; i++; }
  return `${x.toFixed(i ? 1 : 0)} ${u[i]}`;
};

export const POLICY = {
  P0: { name: "Naive rebalance", color: "#8b93a7" },
  P1: { name: "GP, own impact", color: "#60a5fa" },
  P2: { name: "Crowd-aware oracle", color: "#34d399" },
  P3: { name: "Residual RL on P2", color: "#f472b6" },
  P4: { name: "Residual RL, no crowd", color: "#fbbf24" },
  P5: { name: "End-to-end PPO", color: "#a78bfa" },
  P6: { name: "Learned GP params", color: "#fb923c" },
} as Record<string, { name: string; color: string }>;

export const SERIES = ["#22d3ee", "#f472b6", "#a3e635", "#fbbf24", "#a78bfa", "#fb7185", "#34d399", "#60a5fa"];
