import React from "react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ReferenceArea, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { SERIES } from "@/lib/api";

export const AXIS = { stroke: "rgba(148,163,184,0.35)", tick: { fill: "#94a3b8", fontSize: 11 }, tickLine: false };
export const GRID = <CartesianGrid stroke="rgba(148,163,184,0.08)" strokeDasharray="3 3" />;

export function ChartTooltip({ active, payload, label, labelFormatter, valueFormatter }: any) {
  if (!active || !payload?.length) return null;
  const rows = payload.filter((p: any) => p.value != null && !String(p.dataKey).includes("__"));
  return (
    <div className="rounded-xl border border-white/10 bg-ink-850/95 px-3 py-2 text-xs shadow-2xl backdrop-blur">
      <div className="mb-1 font-medium text-neutral-300">{labelFormatter ? labelFormatter(label) : label}</div>
      {rows.map((p: any) => (
        <div key={p.dataKey} className="flex items-center justify-between gap-6">
          <span className="flex items-center gap-2 text-neutral-400">
            <span className="h-2 w-2 rounded-full" style={{ background: p.color || p.stroke || p.fill }} />{p.name}
          </span>
          <span className="tabular-nums text-neutral-100">{valueFormatter ? valueFormatter(p.value, p.dataKey) : Number(p.value).toFixed(4)}</span>
        </div>
      ))}
    </div>
  );
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** "2021-07-01" -> "Jul 21" (compact axis ticks for date strings). */
export const shortDate = (v: any) => {
  if (typeof v !== "string" || v.length < 7 || v[4] !== "-") return v;
  return `${MONTHS[Number(v.slice(5, 7)) - 1]} ${v.slice(2, 4)}`;
};

export function SeriesLegend({ series }: { series: { name?: string; key: string; color?: string; dashed?: boolean }[] }) {
  if (series.length < 2) return null;
  return (
    <div className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-neutral-400">
      {series.map((s, i) => (
        <span key={s.key} className="flex items-center gap-1.5">
          <span className="h-[3px] w-3.5 rounded-full" style={{ background: s.color || SERIES[i % SERIES.length], opacity: s.dashed ? 0.7 : 1 }} />
          {s.name || s.key}
        </span>
      ))}
    </div>
  );
}

export function ChartFrame({ height = 260, children }: { height?: number; children: React.ReactElement }) {
  return (
    <div style={{ height }} className="w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
    </div>
  );
}

/** Multi-series line chart over `x`. Series with `right: true` use a second y-axis. */
export function Lines({ data, x, series, height = 240, yFormat, yRightFormat, xFormat, logX = false, refY, area = false }:
  { data: any[]; x: string; series: { key: string; name?: string; color?: string; dashed?: boolean; right?: boolean }[];
    height?: number; yFormat?: (v: number) => string; yRightFormat?: (v: number) => string; xFormat?: (v: any) => string;
    logX?: boolean; refY?: number; area?: boolean }) {
  const Chart: any = area ? AreaChart : LineChart;
  const xf = xFormat || (x === "date" ? shortDate : undefined);
  const hasRight = series.some((s) => s.right);
  const colored = series.map((s, i) => ({ ...s, color: s.color || SERIES[i % SERIES.length] }));
  return (
    <div className="min-w-0">
      <SeriesLegend series={colored} />
      <ChartFrame height={height}>
        <Chart data={data} margin={{ top: 8, right: hasRight ? 4 : logX ? 28 : 12, left: 0, bottom: 0 }}>
          {GRID}
          <XAxis dataKey={x} {...AXIS} scale={logX ? "log" : "auto"} domain={logX ? ["dataMin", "dataMax"] : ["dataMin", "dataMax"]}
            type={logX || typeof data?.[0]?.[x] === "number" ? "number" : "category"} tickFormatter={xf} minTickGap={32} />
          <YAxis yAxisId="l" {...AXIS} width={56} tickFormatter={yFormat} domain={["auto", "auto"]} />
          {hasRight && <YAxis yAxisId="r" orientation="right" {...AXIS} width={48} tickFormatter={yRightFormat || yFormat} domain={["auto", "auto"]} />}
          <Tooltip content={<ChartTooltip labelFormatter={xFormat || (x === "date" ? undefined : xf)} valueFormatter={(v: number) => (yFormat ? yFormat(v) : Number(v).toPrecision(4))} />} />
          {refY != null && <ReferenceLine yAxisId="l" y={refY} stroke="rgba(148,163,184,0.4)" strokeDasharray="4 4" />}
          {colored.map((s) => {
            const ax = s.right ? "r" : "l";
            return area ? (
              <Area key={s.key} yAxisId={ax} type="linear" dataKey={s.key} name={s.name || s.key} stroke={s.color} fill={s.color} fillOpacity={0.12}
                strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
            ) : (
              <Line key={s.key} yAxisId={ax} type="linear" dataKey={s.key} name={s.name || s.key} stroke={s.color} strokeWidth={2}
                strokeDasharray={s.dashed ? "5 4" : undefined} dot={data.length < 3} isAnimationActive={false} connectNulls />
            );
          })}
        </Chart>
      </ChartFrame>
    </div>
  );
}

/** Weekly series on a time axis with shaded windows (e.g. crowding episodes). */
export function ShadedLines({ dates, series, windows, height = 260, yFormat }:
  { dates: string[]; series: { key: string; values: (number | null)[]; color?: string }[];
    windows: { start: string; end: string; label: string }[]; height?: number; yFormat?: (v: number) => string }) {
  const rows = dates.map((d, i) => { const r: any = { t: Date.parse(d) }; series.forEach((s) => { r[s.key] = s.values[i]; }); return r; });
  const colored = series.map((s, i) => ({ ...s, color: s.color || SERIES[i % SERIES.length] }));
  return (
    <div className="min-w-0">
      <SeriesLegend series={colored} />
      <ChartFrame height={height}>
        <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
          {GRID}
          <XAxis dataKey="t" type="number" scale="time" domain={["dataMin", "dataMax"]} {...AXIS} minTickGap={40}
            tickFormatter={(v) => String(new Date(v).getUTCFullYear())} />
          <YAxis {...AXIS} width={44} tickFormatter={yFormat} domain={["auto", "auto"]} />
          <Tooltip content={<ChartTooltip labelFormatter={(v: any) => new Date(v).toISOString().slice(0, 10)} valueFormatter={(v: number) => (yFormat ? yFormat(v) : Number(v).toFixed(2))} />} />
          {windows.map((w) => (
            <ReferenceArea key={w.label} x1={Date.parse(w.start) - 4 * 864e5} x2={Date.parse(w.end) + 4 * 864e5} fill="rgba(251,191,36,0.16)" stroke="none" />
          ))}
          <ReferenceLine y={0} stroke="rgba(148,163,184,0.4)" />
          {colored.map((s) => <Line key={s.key} dataKey={s.key} stroke={s.color} strokeWidth={1.4} dot={false} isAnimationActive={false} connectNulls />)}
        </LineChart>
      </ChartFrame>
    </div>
  );
}

/** Event study: real-date mean with a ±2 s.e. band, placebo-date mean dashed, shaded execution window. */
export function EventChart({ data, color = SERIES[0], height = 220, yFormat, window }:
  { data: { lag: number; real: number | null; lo: number | null; hi: number | null; placebo: number | null }[];
    color?: string; height?: number; yFormat?: (v: number) => string; window?: [number, number] }) {
  const rows = data.map((d) => ({ ...d, __band: d.lo != null && d.hi != null ? [d.lo, d.hi] : null }));
  return (
    <div className="min-w-0">
      <SeriesLegend series={[{ key: "real", name: "real formation dates (±2 s.e.)", color }, { key: "placebo", name: "placebo dates", color: "#94a3b8", dashed: true }]} />
      <ChartFrame height={height}>
        <ComposedChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
          {GRID}
          <XAxis dataKey="lag" type="number" domain={["dataMin", "dataMax"]} {...AXIS} tickFormatter={(v) => (v === 0 ? "t₀" : v > 0 ? `+${v}` : `${v}`)} />
          <YAxis {...AXIS} width={64} tickFormatter={yFormat} domain={["auto", "auto"]} />
          <Tooltip content={<ChartTooltip labelFormatter={(v: any) => `day ${v > 0 ? "+" : ""}${v} from formation`} valueFormatter={(v: number) => (yFormat ? yFormat(v) : Number(v).toFixed(1))} />} />
          {window && <ReferenceArea x1={window[0] - 0.5} x2={window[1] + 0.5} fill="rgba(148,163,184,0.07)" stroke="none" />}
          <ReferenceLine y={0} stroke="rgba(148,163,184,0.4)" />
          <Area dataKey="__band" stroke="none" fill={color} fillOpacity={0.16} isAnimationActive={false} name="±2 s.e." />
          <Line dataKey="placebo" name="placebo" stroke="#94a3b8" strokeWidth={1.5} strokeDasharray="5 4" dot={false} isAnimationActive={false} connectNulls />
          <Line dataKey="real" name="real" stroke={color} strokeWidth={2} dot={{ r: 2.5, fill: color, strokeWidth: 0 }} isAnimationActive={false} connectNulls />
        </ComposedChart>
      </ChartFrame>
    </div>
  );
}

/** Line with a shaded band (lo/hi keys). */
export function BandLine({ data, x, y, lo, hi, color = SERIES[0], height = 220, yFormat, name }:
  { data: any[]; x: string; y: string; lo: string; hi: string; color?: string; height?: number; yFormat?: (v: number) => string; name?: string }) {
  const rows = data.map((d) => ({ ...d, __band: d[lo] != null && d[hi] != null ? [d[lo], d[hi]] : null }));
  return (
    <ChartFrame height={height}>
      <ComposedChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        {GRID}
        <XAxis dataKey={x} {...AXIS} minTickGap={48} tickFormatter={x === "date" ? shortDate : undefined} />
        <YAxis {...AXIS} width={64} tickFormatter={yFormat} domain={["auto", "auto"]} />
        <Tooltip content={<ChartTooltip valueFormatter={(v: number) => (yFormat ? yFormat(v) : Number(v).toFixed(1))} />} />
        <ReferenceLine y={0} stroke="rgba(148,163,184,0.4)" />
        <Area dataKey="__band" stroke="none" fill={color} fillOpacity={0.14} isAnimationActive={false} name="±2 s.d." />
        <Line dataKey={y} name={name || y} stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
      </ComposedChart>
    </ChartFrame>
  );
}

export function Bars({ data, x, series, height = 240, stacked = false, layout = "horizontal", yFormat, xWidth = 120 }:
  { data: any[]; x: string; series: { key: string; name?: string; color?: string }[]; height?: number; stacked?: boolean;
    layout?: "horizontal" | "vertical"; yFormat?: (v: number) => string; xWidth?: number }) {
  const vertical = layout === "vertical";
  return (
    <ChartFrame height={height}>
      <BarChart data={data} layout={layout} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
        {GRID}
        {vertical ? (
          <>
            <XAxis type="number" {...AXIS} tickFormatter={yFormat} />
            <YAxis type="category" dataKey={x} {...AXIS} width={xWidth} />
          </>
        ) : (
          <>
            <XAxis dataKey={x} {...AXIS} />
            <YAxis {...AXIS} width={56} tickFormatter={yFormat} />
          </>
        )}
        <Tooltip cursor={{ fill: "rgba(148,163,184,0.06)" }} content={<ChartTooltip valueFormatter={(v: number) => (yFormat ? yFormat(v) : Number(v).toFixed(2))} />} />
        {series.length > 1 && <Legend wrapperStyle={{ fontSize: 11, color: "#94a3b8" }} />}
        <ReferenceLine {...(vertical ? { x: 0 } : { y: 0 })} stroke="rgba(148,163,184,0.4)" />
        {series.map((s, i) => (
          <Bar key={s.key} dataKey={s.key} name={s.name || s.key} fill={s.color || SERIES[i % SERIES.length]}
            stackId={stacked ? "s" : undefined} radius={stacked ? 0 : [4, 4, 4, 4]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ChartFrame>
  );
}
