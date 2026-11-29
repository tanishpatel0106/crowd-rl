"""Capacity-curve figure and markdown summary from evaluation.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LABELS = {"P0": "P0 naive", "P1": "P1 GP (own impact)", "P2": "P2 crowd-aware oracle", "P3": "P3 residual RL on P2",
          "P4": "P4 residual RL on P1, no crowd", "P5": "P5 end-to-end PPO", "P6": "P6 learned GP parameters"}
COLORS = {"P0": "#9e9e9e", "P1": "#1f77b4", "P2": "#2ca02c", "P3": "#d62728", "P4": "#ff7f0e", "P5": "#9467bd",
          "P6": "#8c564b"}


def write_report(eval_path: Path, out: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(Path(eval_path).read_text())
    out.mkdir(parents=True, exist_ok=True)
    grid = res["aum_grid"]
    Ys = list(res["by_Y"])
    fig, axes = plt.subplots(1, len(Ys), figsize=(5.2 * len(Ys), 4.2), sharey=True, squeeze=False)
    for ax, Y in zip(axes[0], Ys):
        r = res["by_Y"][Y]
        for p in res["policies"]:
            irs = [r["metrics"][p][str(a)]["net_ir"] for a in grid]
            ax.plot(grid, irs, marker="o", ms=3, lw=2 if p in ("P2", "P3") else 1.2, color=COLORS.get(p),
                    label=LABELS.get(p, p))
        ax.set_xscale("log")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"Impact coefficient Y = {Y}")
        ax.set_xlabel("AUM ($M, log scale)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Net information ratio (annualised)")
    axes[0][-1].legend(fontsize=8, loc="lower left")
    fig.suptitle("Capacity curves (synthetic market)", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "capacity_curves.png", dpi=160, bbox_inches="tight")

    lines = ["# Evaluation summary (synthetic market)", "",
             "Capacity = AUM ($M) at which net IR falls to half its value at the smallest AUM.", ""]
    for Y in Ys:
        r = res["by_Y"][Y]
        lines += [f"## Y = {Y}", "", "| Policy | IR @ min AUM | IR @ max AUM | Capacity ($M) | bootstrap p10-p90 |",
                  "|---|---|---|---|---|"]
        for p in res["policies"]:
            m = r["metrics"][p]
            cap = r["capacity"][p]
            band = r["capacity_band"][p]
            fmt = lambda c: f">{max(grid):,.0f}" if not np.isfinite(c) else f"{c:,.0f}"
            lines.append(f"| {LABELS.get(p, p)} | {m[str(grid[0])]['net_ir']:.2f} | {m[str(grid[-1])]['net_ir']:.2f} | "
                         f"{fmt(cap)} | {fmt(band['p10'])} - {fmt(band['p90'])} |")
        a_mid = str(r["tests_at_aum"])
        lines += ["", f"Shortfall decomposition at AUM {float(a_mid):,.0f} (bp of traded value; negative = gain):", "",
                  "| Policy | spread | own impact | crowd alignment | carried dislocation | turnover/day |", "|---|---|---|---|---|---|"]
        for p in res["policies"]:
            m = r["metrics"][p][a_mid]
            s = m["shortfall_bp"]
            lines.append(f"| {p} | {s['spread']:.1f} | {s['own_impact']:.1f} | {s['crowd_alignment']:.1f} | "
                         f"{s['carried']:.1f} | {m['turnover_daily']:.3f} |")
        d = res["decision"][Y]
        lines += ["", f"Decision rules: `{json.dumps(d, default=str)}`", ""]
    (out / "summary.md").write_text("\n".join(lines))
    return "\n".join(lines)
