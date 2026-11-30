# crowd-rl — Trading Against the Crowd

Co-impact-aware reinforcement learning for portfolio rebalancing: an implementation of the
research design *"Trading Against the Crowd: Co-Impact-Aware Reinforcement Learning for Portfolio
Rebalancing"* (Nov 2026). The RL policy learns a bounded residual on a crowd-aware Gârleanu–Pedersen
oracle and passes through a differentiable constraint layer, so every mandate limit holds by
construction. The headline output is a **capacity curve**: net IR against AUM for policies P0–P6.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[wrds,dev]"          # torch, cvxpylayers, pyarrow, sqlalchemy/psycopg2, pytest
pytest -q                             # 20 tests (~6 min; mostly the integration + recovery tests)
```

## Quick start (synthetic market — runs anywhere, no data needed)

```bash
crowdrl oracle-recovery                       # Experiment 1: residual must collapse to the oracle
crowdrl train --policies P3 P4 P6 P5          # pathwise (P3/P4/P6) + PPO (P5); --seeds 0 1 2 3 4
crowdrl evaluate --episodes 64                # P0-P6 x AUM grid x impact band -> results/evaluation.json
crowdrl report                                # results/capacity_curves.png + results/summary.md
crowdrl explain                               # reason codes, saving attribution, 10-leaf distilled rule
```

Useful flags: `--projection cvx` uses the exact cvxpylayers QP (the reference, about 10x slower) instead
of the fast closed-form layer; `--no-attention` is the set-attention ablation.

## Results UI

```bash
pip install -e ".[ui]"     # fastapi + uvicorn
crowdrl ui                 # opens http://127.0.0.1:8050
```

A local web app over the project's output folders: capacity curves, RL training metrics (live while
`crowdrl train` runs), crowd capital and Gate A from your WRDS features, calibration and replay, WRDS
extraction progress, validation and explainability. It only reads files and never contacts WRDS. The
built app is committed in `ui/dist`, so Node is only needed to change the UI (`cd ui && npm install &&
npm run dev`, which proxies `/api` to a running `crowdrl ui`).

## Real data (WRDS)

Credentials come only from the environment: `export WRDS_USERNAME=... WRDS_PASSWORD=...`.
WRDS serves Postgres on `wrds-pgdata.wharton.upenn.edu:9737`, so you need a machine with direct
outbound access to that port. A sandboxed container that only allows HTTPS through a proxy cannot reach it.

```bash
crowdrl wrds-check                            # confirms access to every table in configs/wrds.yaml
crowdrl wrds-describe taqmsec <iid_table>     # find the Intraday Indicator column names, edit configs/wrds.yaml
crowdrl extract --status                      # what is done / stale / missing, rows, sizes, time left (no download)
crowdrl extract                               # -> data/raw/** parquet (CRSP, Compustat, CCM, 13F, MF, IID)
crowdrl extract --only taq --years 2010 2011  # a subset; --force re-downloads files already done
crowdrl extract --workers 6                   # files pulled at the same time (default 4; WRDS caps connections per user)
crowdrl build-features                        # factors, trade vectors, IMM crowd filter, forecasts, Gate A
crowdrl calibrate --train-end 2015-12-31      # simulator calibrated to WRDS (data up to train-end only)
crowdrl train --config configs/calibrated.yaml   # RL trained in the calibrated simulator
crowdrl replay                                # P0-P6 on history after train-end, impact overlay -> capacity
```

Extraction is cached and resumable. Files already in `data/raw` are skipped. A file is pulled again
only when the query that produced it changes (for example after you edit a column mapping), or with
`--force`. Ctrl-C or a failed file loses nothing: run the same command again and it continues. Each
file has a `<file>.query.json` next to it with its query, row count and download time.

`crowdrl demo-real` runs `build-features` end to end on a **synthetic fake-WRDS dataset** (same
schemas, planted momentum crowd), so you can see the real-data path work before you have access.

**Confirm before extracting:** the Intraday Indicators table and column names in
`configs/wrds.yaml → taq_iid` are placeholders marked `CONFIRM`. They vary across WRDS releases. The
CRSP tables default to the legacy SIZ names; for CIZ (`*_v2`), change `tables:`.

## What maps to the spec

| Spec component | Code |
|---|---|
| Crowd-aware GP closed form (crowd flow as an extra signal) | `oracle/gp_closed_form.py`, verified against `oracle/riccati.py` to 1e-15 |
| General Λ, transient impact state D, sector neutrality (Riccati) | `oracle/riccati.py` (null-space substitution for S'x = 0) |
| Canonical factor trade vectors, execution profile ω | `factors/` (one `long_short_weights` shared by simulator and real pipeline) |
| Forced fund flow (FIP), cross-sectional κ readings, IMM filter, crowd forecast | `crowd/` |
| Square-root co-impact, power-law propagator, linearisation, Gate A | `impact/` |
| Synthetic env (LQ and realistic modes), historical replay overlay | `env/synthetic_env.py`, `env/market.py`, `env/replay_env.py` |
| Encoder + set-attention + residual head (m ∈ (0,2), \|b\| ≤ εV), QP layer | `policy/` |
| Pathwise BPTT (primary), PPO (P5), learned-GP (P6), walk-forward | `train/` |
| Capacity, shortfall decomposition, block bootstrap, Ledoit–Wolf, Holm, decision rules | `evaluate/` |
| Integrated gradients, group Shapley, reason codes, distillation, saving attribution | `explain/` |
| Filter health, projection pressure, deviation drift, kill switch | `monitor/` |
| No look-ahead and missing-data rules | `tests/test_no_lookahead.py`, `tests/test_missing_data.py` |

## Findings from building it (read before pre-registering)

1. **The linear Gate-A regression can miss real co-impact.** On fake data with a planted crowd that does
   move prices, the spec's linear regression gives b2 ≈ 0 (t = −0.03). With concave impact and lumpy
   crowd flow (about 7% of ADV when the crowd trades), the large crowd trades sit on the flat part of
   the square-root curve. The `sqrt` version (sign·√|z| regressors) detects it (t ≈ 10). The pipeline
   reports both. Decide which one is pre-registered.
2. **13F is long-only.** Regressing 13F holdings on full long–short weights halves κ. The anchor
   regresses on the long leg only.
3. **Quantile-sort trade vectors are fragile.** A 0.2σ difference in the returns the crowd and the
   econometrician use attenuates κ readings by about 40% (membership flips at the cut-offs). Expect
   attenuation on real data if the crowd's formula differs from the canonical one.
4. **The training objective uses x'E_t[r_{t+1}]** instead of realized P&L. This is unbiased because x_t
   is known at t, and it cuts gradient variance sharply. Evaluation always uses realized P&L.

## Not implemented / simplified

SAC; deterministic calendar Riccati recursion (the oracle treats crowd flow as AR(1));
13F holdings-*change* readings (level anchors are implemented); Russell reconstitution; the intraday
timing-bucket output; quote-midpoint robustness for Lee–Ready. The 13F anchor enters as a current-κ
reading with variance inflated for the 45-day lag, not by retrodiction.
