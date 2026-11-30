"""Build the list of extraction tasks from configs/wrds.yaml (shared by the CLI and the UI)."""
from __future__ import annotations

from pathlib import Path

from . import extract_13f, extract_compustat, extract_crsp, extract_mutual_funds, extract_taq_indicators

STEPS = ["crsp", "compustat", "13f", "mf", "taq"]


def build_tasks(cfg: dict, raw: Path, steps=None, years=None):
    s, e = cfg["sample"]["start_year"], cfg["sample"]["end_year"]
    t = cfg["tables"]
    steps = steps or STEPS
    tasks = []
    if "crsp" in steps:
        tasks += extract_crsp.tasks(raw / "crsp", s - 2, e, t)
    if "compustat" in steps:
        tasks += extract_compustat.tasks(raw / "compustat", s - 3, e, t)
    if "13f" in steps:
        tasks += extract_13f.tasks(raw / "tfn", s - 1, e, t)
    if "mf" in steps:
        tasks += extract_mutual_funds.tasks(raw, s - 1, e, t)
    if "taq" in steps:
        tasks += extract_taq_indicators.tasks(raw, s, e, cfg["taq_iid"])
    if years:
        keep = {str(y) for y in years}
        tasks = [x for x in tasks if x.label in keep]
    return tasks
