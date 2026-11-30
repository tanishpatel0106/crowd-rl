import React, { useEffect, useState } from "react";
import { Activity, BarChart3, Database, FileText, FlaskConical, Gauge, History, Users } from "lucide-react";
import { AnimatedTabs, Pill } from "@/components/aceternity";
import { usePoll } from "@/lib/api";
import Overview from "@/pages/Overview";
import Findings from "@/pages/Findings";
import Capacity from "@/pages/Capacity";
import Training from "@/pages/Training";
import Crowd from "@/pages/Crowd";
import DataPage from "@/pages/Data";
import Validation from "@/pages/Validation";
import Replay from "@/pages/Replay";

const PAGES = [
  { id: "overview", label: <span className="flex items-center gap-1.5"><Gauge size={14} />Overview</span> },
  { id: "findings", label: <span className="flex items-center gap-1.5"><FileText size={14} />Findings</span> },
  { id: "capacity", label: <span className="flex items-center gap-1.5"><BarChart3 size={14} />Capacity</span> },
  { id: "training", label: <span className="flex items-center gap-1.5"><Activity size={14} />RL training</span> },
  { id: "crowd", label: <span className="flex items-center gap-1.5"><Users size={14} />Crowd (WRDS)</span> },
  { id: "replay", label: <span className="flex items-center gap-1.5"><History size={14} />Calibration &amp; replay</span> },
  { id: "data", label: <span className="flex items-center gap-1.5"><Database size={14} />Data</span> },
  { id: "validation", label: <span className="flex items-center gap-1.5"><FlaskConical size={14} />Validation</span> },
] as const;
type PageId = (typeof PAGES)[number]["id"];

const fromHash = (): PageId => {
  const h = window.location.hash.replace("#", "");
  return (PAGES.find((p) => p.id === h)?.id ?? "overview") as PageId;
};

export default function App() {
  const [page, setPage] = useState<PageId>(fromHash());
  useEffect(() => {
    const f = () => setPage(fromHash());
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  const go = (p: PageId) => { window.location.hash = p; setPage(p); window.scrollTo({ top: 0 }); };
  const { data: runs } = usePoll<any[]>("/api/runs", 5000);
  const running = (runs || []).filter((r) => r.state === "running").length;

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-30 border-b border-white/[0.06] bg-ink-950/80 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3 sm:px-6">
          <button onClick={() => go("overview")} className="flex items-center gap-2.5">
            <span className="grid h-7 w-7 place-items-center rounded-lg bg-gradient-to-br from-cyan-400 to-fuchsia-500 font-display text-sm font-bold text-ink-950">C</span>
            <span className="font-display text-[15px] font-semibold tracking-tight">Crowd-RL Lab</span>
          </button>
          {running > 0 && <span className="ml-auto lg:order-last"><Pill tone="live">{running} training run{running > 1 ? "s" : ""} live</Pill></span>}
          <nav className="order-last -mx-1 w-full min-w-0 overflow-x-auto px-1 pb-0.5 lg:order-none lg:w-auto lg:flex-1" aria-label="Pages">
            <AnimatedTabs tabs={PAGES as any} value={page} onChange={(v) => go(v as PageId)} layoutId="nav" size="sm" nowrap />
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-[1400px] px-4 pb-24 sm:px-6">
        {page === "overview" && <Overview go={go} />}
        {page === "findings" && <Findings />}
        {page === "capacity" && <Capacity />}
        {page === "training" && <Training />}
        {page === "crowd" && <Crowd />}
        {page === "replay" && <Replay />}
        {page === "data" && <DataPage />}
        {page === "validation" && <Validation />}
      </main>
      <footer className="border-t border-white/[0.06] py-6 text-center text-xs text-neutral-500">
        Reads local files under results/, runs/, data/features and data/raw. Refreshes automatically.
      </footer>
    </div>
  );
}
