"""Run tracking: every training run gets runs/<id>/ with

    config.json    what was trained and with which settings
    status.json    state (running / finished / failed), progress, ETA, last metrics - rewritten each iteration
    metrics.jsonl  one JSON line per iteration (append-only, so the UI can follow a run live)
    evals.jsonl    periodic held-out evaluations (gain vs the oracle, etc.)
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path


def _clean(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        try:
            v = float(v) if not isinstance(v, (str, bool, int)) else v
        except (TypeError, ValueError):
            continue
        if isinstance(v, float) and not math.isfinite(v):
            v = None
        out[k] = v
    return out


class RunLogger:
    def __init__(self, root: str | Path, kind: str, seed: int, total_iters: int, config: dict | None = None,
                 tag: str = ""):
        self.root = Path(root)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.id = f"{stamp}_{kind}{('-' + tag) if tag else ''}_s{seed}"
        self.dir = self.root / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.kind, self.seed, self.total = kind, seed, total_iters
        self.t0 = time.time()
        (self.dir / "config.json").write_text(json.dumps({"id": self.id, "kind": kind, "seed": seed, "tag": tag,
                                                          "total_iters": total_iters, "started": stamp,
                                                          "config": config or {}}, indent=1, default=str))
        self._m = open(self.dir / "metrics.jsonl", "a", buffering=1)
        self._e = open(self.dir / "evals.jsonl", "a", buffering=1)
        self.last: dict = {}
        self._status("running", 0)

    def _status(self, state: str, it: int, extra: dict | None = None):
        el = time.time() - self.t0
        rate = it / el if el > 0 and it else None
        eta = (self.total - it) / rate if rate else None
        st = {"id": self.id, "kind": self.kind, "seed": self.seed, "state": state, "iter": it, "total_iters": self.total,
              "elapsed_sec": round(el, 1), "eta_sec": round(eta, 1) if eta is not None else None,
              "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "last": self.last, **(extra or {})}
        tmp = self.dir / "status.json.tmp"
        tmp.write_text(json.dumps(st, default=str))
        os.replace(tmp, self.dir / "status.json")

    def log(self, it: int, metrics: dict):
        row = {"iter": it, "sec": round(time.time() - self.t0, 2), **_clean(metrics)}
        self.last = row
        self._m.write(json.dumps(row) + "\n")
        self._status("running", it)

    def eval(self, it: int, metrics: dict):
        self._e.write(json.dumps({"iter": it, "sec": round(time.time() - self.t0, 2), **_clean(metrics)}) + "\n")

    def finish(self, checkpoint: str | None = None):
        self._status("finished", self.total, {"checkpoint": checkpoint})
        self._m.close()
        self._e.close()

    def fail(self, err: str):
        self._status("failed", self.last.get("iter", 0), {"error": err[:500]})
        self._m.close()
        self._e.close()
