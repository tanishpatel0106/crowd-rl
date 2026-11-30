"""Command-line interface:  crowdrl <command> [options]

Synthetic (runs anywhere):
  oracle-recovery   Experiment 1: train P3 in the LQ world, check it collapses to the oracle
  train             Train P3/P4/P6 (pathwise) or P5 (PPO) in the synthetic market
  evaluate          Capacity curves, shortfall decomposition, tests and decision rules for P0-P6
  report            Plot capacity curves / write a markdown summary from evaluation.json
  explain           Attribution, reason codes, distillation and saving attribution for a P3 checkpoint
  ui                Results UI in the browser (capacity, RL training metrics, crowd features, data status)
WRDS (needs WRDS_USERNAME / WRDS_PASSWORD and direct network access to WRDS):
  wrds-check        Confirm access to every table in configs/wrds.yaml
  wrds-describe     List the columns of a WRDS table
  extract           Pull CRSP, Compustat, CCM, 13F, mutual funds, Intraday Indicators -> data/raw
  build-features    Factors, trade vectors, crowd filter, crowd forecasts, Gate A -> data/features
  gate-a-index      Gate A on index-fund rebalancing (S&P 500, Russell) with known capital
  crowding-episodes Order flow along factor holdings in known crowding episodes (2007, 2009, 2020, ...)
  calibrate         Calibrate the simulator to WRDS panels -> configs/calibrated.yaml, results/calibration.json
  replay            Historical replay of P0-P6 with the impact overlay -> results/replay_evaluation.json
  demo-real         Run build-features on a synthetic fake-WRDS dataset (no WRDS needed)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_yaml(path):
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _sim_config(args) -> dict:
    cfg = _load_yaml(args.config)
    band = Path(args.config).parent / "impact_band.yaml"
    if band.exists() and not getattr(args, "no_band", False):
        cfg = _merge(cfg, {"env": _load_yaml(band).get("env", {})})
    return cfg


def cmd_oracle_recovery(args):
    import numpy as np
    import torch

    from .env.factory import build_world
    from .env.synthetic_env import sample_params
    from .policy.policies import OraclePolicy
    from .train.pathwise import train_pathwise

    cfg = _load_yaml(args.config)
    env = build_world(cfg)
    tr = cfg.get("train", {})
    pol, log = train_pathwise(env, "P3", iters=args.iters or tr.get("iters", 200), batch=tr.get("batch", 16),
                              pool=tr.get("pool", 128), lr=tr.get("lr", 1e-3), seed=args.seed,
                              init_scale=tr.get("init_scale", 1.0), log_every=20,
                              runs_dir=str(ROOT / "runs"), tag="oracle-recovery", config=cfg)
    rng = np.random.default_rng(10_000 + args.seed)
    diffs, m, b = [], [], []
    for _ in range(args.eval_batches):
        data, _ = env.sample(16, rng)
        p = sample_params(env.ecfg, 16, rng)
        with torch.no_grad():
            a = env.rollout(data, p, pol, "P2", record=True)
            o = env.rollout(data, p, OraclePolicy(), "P2")
        diffs.append(((a["objective"] - o["objective"]) / a["aum"]).numpy())
        m.append(np.abs(a["rec"]["m"] - 1).mean())
        b.append((np.abs(a["rec"]["b"]) / env.uni.V).mean())
    d = np.concatenate(diffs)
    tol = cfg.get("tolerance", {"m": 0.02, "b_adv": 0.001})
    res = {"heldout_gain_vs_oracle_per_aum": float(d.mean()), "se": float(d.std() / np.sqrt(len(d))),
           "mean_abs_m_minus_1": float(np.mean(m)), "mean_abs_tilt_over_adv": float(np.mean(b))}
    res["passed"] = bool(res["mean_abs_m_minus_1"] < tol["m"] and res["mean_abs_tilt_over_adv"] < tol["b_adv"]
                         and res["heldout_gain_vs_oracle_per_aum"] < 3 * res["se"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "oracle_recovery.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not res["passed"]:
        print("ORACLE RECOVERY FAILED - treat as a bug, not a finding (spec, Simulator and training).")
        sys.exit(1)


def cmd_train(args):
    import torch

    from .env.factory import build_world
    from .train.pathwise import train_pathwise

    cfg = _sim_config(args)
    env = build_world(cfg, projection=args.projection)
    tr = cfg.get("train", {})
    out = Path(args.out)
    for seed in args.seeds:
        for kind in args.policies:
            print(f"=== training {kind} seed {seed} ({env.ecfg.projection} projection) ===", flush=True)
            if kind == "P5":
                from .train.ppo import train_ppo

                net, log = train_ppo(env, iters=args.iters or tr.get("ppo_iters", 100), batch=tr.get("batch", 16),
                                     pool=tr.get("pool", 128), seed=seed, runs_dir=args.runs, config=cfg)
                out.mkdir(parents=True, exist_ok=True)
                torch.save({"kind": "P5", "state_dict": net.state_dict()}, out / f"P5_seed{seed}.pt")
                (out / f"P5_seed{seed}_log.json").write_text(json.dumps(log, indent=1))
            else:
                train_pathwise(env, kind, iters=args.iters or tr.get("iters", 300), batch=tr.get("batch", 16),
                               pool=tr.get("pool", 128), lr=tr.get("lr", 1e-3) if kind != "P6" else tr.get("lr_p6", 2e-2),
                               seed=seed, out_dir=out, hidden=tr.get("hidden", 64),
                               attention=not args.no_attention, log_every=tr.get("log_every", 10),
                               runs_dir=args.runs, config=cfg)


def _load_checkpoints(ckpt_dir: Path, env, seed: int):
    import torch

    from .train.pathwise import load_policy
    from .train.ppo import PPOActorCritic, PPOPolicy
    from .env.factory import n_features

    pols = {}
    for kind in ["P3", "P4", "P5", "P6"]:
        p = ckpt_dir / f"{kind}_seed{seed}.pt"
        if not p.exists():
            continue
        if kind == "P5":
            ns, ng = n_features(env)
            net = PPOActorCritic(ns, ng)
            net.load_state_dict(torch.load(p, weights_only=False)["state_dict"])
            pols["P5"] = PPOPolicy(net.eval())
        else:
            _, pol = load_policy(p, env)
            pols[kind] = pol
    return pols


def cmd_evaluate(args):
    from .env.factory import build_world
    from .evaluate.backtest import evaluate

    cfg = _sim_config(args)
    env = build_world(cfg, projection=args.projection)
    pols = _load_checkpoints(Path(args.checkpoints), env, args.seed)
    print("policies:", ["P0", "P1", "P2"] + sorted(pols), "| projection:", env.ecfg.projection, flush=True)
    res = evaluate(env, pols, n_episodes=args.episodes, out_dir=args.out,
                   Y_band=args.Y or None, aum_grid=args.aum or None)
    print(json.dumps(res["decision"], indent=1, default=str))


def cmd_report(args):
    from .evaluate.report import write_report

    print(write_report(Path(args.evaluation), Path(args.out)))


def cmd_explain(args):
    from .env.factory import build_world
    from .explain.run import explain_checkpoint

    cfg = _sim_config(args)
    env = build_world(cfg, projection="fast")
    res = explain_checkpoint(env, Path(args.checkpoint), Path(args.out), aum=args.aum)
    print(json.dumps(res, indent=1, default=str)[:4000])


def _wrds_sample(cfg):
    return _merge(cfg, {"sample": {"start": cfg["sample"].get("start", f"{cfg['sample']['start_year']}-01-01"),
                                   "end": cfg["sample"].get("end", f"{cfg['sample']['end_year']}-12-31")}})


def cmd_calibrate(args):
    from .calibrate import calibrate

    wcfg = _wrds_sample(_wrds_cfg(args.config))
    tcfg = _load_yaml(args.train_config)
    band = Path(args.train_config).parent / "impact_band.yaml"
    if band.exists():
        tcfg = _merge(tcfg, {"env": _load_yaml(band).get("env", {})})
    calibrate(wcfg, tcfg, Path(args.raw), Path(args.features), Path(args.out), Path(args.config_out),
              n_stocks=args.stocks, signals=tuple(args.signals), train_end=args.train_end,
              crowd_source=args.crowd, crowd_scale=args.crowd_scale)
    print(f"Next: crowdrl train --config {args.config_out}   then   crowdrl replay")


def cmd_replay(args):
    from .replay import run_replay

    res = run_replay(_wrds_sample(_wrds_cfg(args.config)), Path(args.raw), Path(args.features), Path(args.out),
                     Path(args.checkpoints), test_start=args.test_start, aum_grid=args.aum or None, Y_band=args.Y or None)
    print(json.dumps(res["decision"], indent=1, default=str))


def cmd_ui(args):
    from .ui.server import serve

    serve(args.host, args.port, open_browser=not args.no_browser)


def _wrds_cfg(path):
    return _load_yaml(path)


def cmd_wrds_check(args):
    from .wrds_io.connect import check_access

    cfg = _wrds_cfg(args.config)
    tables = list(cfg["tables"].values())
    pat = cfg.get("taq_iid", {}).get("table_pattern")
    if pat:
        tables.append(pat.format(year=cfg["sample"]["start_year"]))
    from .wrds_io.plan import connection_hint, err_text

    try:
        print(check_access(tables).to_string(index=False))
    except Exception as e:  # noqa: BLE001
        print(f"Cannot log in to WRDS: {err_text(e)}\n{connection_hint(e)}")
        sys.exit(1)


def cmd_wrds_describe(args):
    from .wrds_io.connect import describe_table

    print(describe_table(args.library, args.table).to_string(index=False))


def cmd_extract(args):
    from .wrds_io import plan
    from .wrds_io.tasks import build_tasks

    cfg = _wrds_cfg(args.config)
    tasks = build_tasks(cfg, Path(args.raw), args.only, args.years)
    if args.status:
        plan.print_status(tasks)
        return
    res = plan.run(tasks, force=args.force, workers=args.workers)
    if res["failed"]:
        sys.exit(1)


def cmd_build_features(args):
    from .pipeline_real import build_features

    cfg = _wrds_cfg(args.config)
    cfg = _merge(cfg, {"sample": {"start": cfg["sample"].get("start", f"{cfg['sample']['start_year']}-01-01"),
                                  "end": cfg["sample"].get("end", f"{cfg['sample']['end_year']}-12-31")}})
    if args.oi_measure:
        cfg["oi_measure"] = args.oi_measure
    res = build_features(cfg, Path(args.raw), Path(args.out), robustness=not args.no_robustness)
    print(json.dumps(res["meta"], indent=1))


def cmd_gate_a_index(args):
    from .gate_a_index import gate_a_known_index

    cfg = _wrds_cfg(args.config)
    cfg = _merge(cfg, {"sample": {"start": cfg["sample"].get("start", f"{cfg['sample']['start_year']}-01-01"),
                                  "end": cfg["sample"].get("end", f"{cfg['sample']['end_year']}-12-31")}})
    gate_a_known_index(cfg, Path(args.raw), Path(args.features))


def cmd_crowding_episodes(args):
    from .crowding_episodes import crowding_episodes

    cfg = _wrds_cfg(args.config)
    cfg = _merge(cfg, {"sample": {"start": cfg["sample"].get("start", f"{cfg['sample']['start_year']}-01-01"),
                                  "end": cfg["sample"].get("end", f"{cfg['sample']['end_year']}-12-31")}})
    crowding_episodes(cfg, Path(args.raw), Path(args.features))


def cmd_demo_real(args):
    from .pipeline_real import build_features
    from .testing.fake_wrds import make_fake_wrds

    raw, out = Path(args.out) / "fake_raw", Path(args.out) / "fake_features"
    info = make_fake_wrds(raw, n_stocks=args.stocks)
    print(f"fake WRDS written to {raw} (NOT real data); planted momentum capital = {info['kappa_mom']}")
    cfg = {"sample": {"start": "2010-06-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "reversal", "low_risk"],      # value has too few June formations in 3.5 years
           "kappa0": {"momentum": 1500, "reversal": 500, "low_risk": 500}}
    build_features(cfg, raw, out)
    import pandas as pd

    k = pd.read_parquet(out / "kappa_mean.parquet")
    print("filtered capital (last day):", k.iloc[-1].round(0).to_dict())


def main(argv=None):
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    ap = argparse.ArgumentParser(prog="crowdrl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cfg_default = str(ROOT / "configs" / "train.yaml")

    s = sub.add_parser("oracle-recovery")
    s.add_argument("--config", default=str(ROOT / "configs" / "oracle_recovery.yaml"))
    s.add_argument("--iters", type=int)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--eval-batches", type=int, default=8)
    s.add_argument("--out", default=str(ROOT / "results"))
    s.set_defaults(fn=cmd_oracle_recovery)

    s = sub.add_parser("train")
    s.add_argument("--config", default=cfg_default)
    s.add_argument("--policies", nargs="+", default=["P3", "P4", "P6"])
    s.add_argument("--seeds", nargs="+", type=int, default=[0])
    s.add_argument("--iters", type=int)
    s.add_argument("--projection", choices=["cvx", "fast"])
    s.add_argument("--no-attention", action="store_true")
    s.add_argument("--out", default=str(ROOT / "checkpoints"))
    s.add_argument("--runs", default=str(ROOT / "runs"), help="per-run metrics for the UI")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("evaluate")
    s.add_argument("--config", default=cfg_default)
    s.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--episodes", type=int, default=64)
    s.add_argument("--projection", choices=["cvx", "fast"])
    s.add_argument("--Y", nargs="*", type=float)
    s.add_argument("--aum", nargs="*", type=float)
    s.add_argument("--out", default=str(ROOT / "results"))
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("report")
    s.add_argument("--evaluation", default=str(ROOT / "results" / "evaluation.json"))
    s.add_argument("--out", default=str(ROOT / "results"))
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("explain")
    s.add_argument("--config", default=cfg_default)
    s.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "P3_seed0.pt"))
    s.add_argument("--aum", type=float, default=2500.0)
    s.add_argument("--out", default=str(ROOT / "results"))
    s.set_defaults(fn=cmd_explain)

    s = sub.add_parser("ui", help="open the results UI in the browser")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8050)
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=cmd_ui)

    wcfg = str(ROOT / "configs" / "wrds.yaml")
    s = sub.add_parser("wrds-check")
    s.add_argument("--config", default=wcfg)
    s.set_defaults(fn=cmd_wrds_check)
    s = sub.add_parser("wrds-describe")
    s.add_argument("library")
    s.add_argument("table")
    s.set_defaults(fn=cmd_wrds_describe)
    s = sub.add_parser("extract")
    s.add_argument("--config", default=wcfg)
    s.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    s.add_argument("--only", nargs="*", choices=["crsp", "compustat", "13f", "mf", "taq"])
    s.add_argument("--years", nargs="*", type=int, help="limit yearly files to these years")
    s.add_argument("--status", action="store_true", help="show what is done / stale / missing; downloads nothing")
    s.add_argument("--force", action="store_true", help="re-download even files that are already done")
    s.add_argument("--workers", type=int, default=4, help="files pulled at the same time (one WRDS connection each)")
    s.set_defaults(fn=cmd_extract)
    s = sub.add_parser("build-features")
    s.add_argument("--config", default=wcfg)
    s.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    s.add_argument("--out", default=str(ROOT / "data" / "features"))
    s.add_argument("--oi-measure", default=None,
                   help="imbalance column the main run uses (default oi_dollar = all Lee-Ready-signed trades)")
    s.add_argument("--no-robustness", action="store_true",
                   help="skip re-running the crowd filter, Gate A and event study on the other imbalance measures")
    s.set_defaults(fn=cmd_build_features)
    s = sub.add_parser("gate-a-index", help="Gate A on index-fund rebalancing with known capital (after build-features)")
    s.add_argument("--config", default=wcfg)
    s.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    s.add_argument("--features", default=str(ROOT / "data" / "features"))
    s.set_defaults(fn=cmd_gate_a_index)
    s = sub.add_parser("crowding-episodes", help="order flow along factor holdings in known crowding episodes")
    s.add_argument("--config", default=wcfg)
    s.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    s.add_argument("--features", default=str(ROOT / "data" / "features"))
    s.set_defaults(fn=cmd_crowding_episodes)
    s = sub.add_parser("calibrate", help="calibrate the simulator to WRDS panels (writes configs/calibrated.yaml)")
    s.add_argument("--config", default=wcfg)
    s.add_argument("--train-config", default=str(ROOT / "configs" / "train.yaml"))
    s.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    s.add_argument("--features", default=str(ROOT / "data" / "features"))
    s.add_argument("--out", default=str(ROOT / "results"))
    s.add_argument("--config-out", default=str(ROOT / "configs" / "calibrated.yaml"))
    s.add_argument("--stocks", type=int, default=60, help="largest stocks that stay in the universe throughout")
    s.add_argument("--signals", nargs="+", default=["value", "momentum", "reversal"])
    s.add_argument("--train-end", help="use data up to this date only (replay tests after it)")
    s.add_argument("--crowd", choices=["filtered", "holdings", "assumed"], default="filtered",
                   help="crowd capital in the simulator: filtered from daily order flow; MEASURED from 13F "
                        "institutional holdings; or ASSUMED (prior sizes in configs/wrds.yaml, labelled as a scenario)")
    s.add_argument("--crowd-scale", type=float, default=1.0, help="multiply the assumed crowd (scenario analysis)")
    s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("replay", help="historical replay of P0-P6 with the impact overlay; capacity on history")
    s.add_argument("--config", default=wcfg)
    s.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    s.add_argument("--features", default=str(ROOT / "data" / "features"))
    s.add_argument("--out", default=str(ROOT / "results"))
    s.add_argument("--checkpoints", default=str(ROOT / "checkpoints"))
    s.add_argument("--test-start", help="first replay date (default: day after the calibration window)")
    s.add_argument("--Y", nargs="*", type=float)
    s.add_argument("--aum", nargs="*", type=float)
    s.set_defaults(fn=cmd_replay)
    s = sub.add_parser("demo-real")
    s.add_argument("--out", default=str(ROOT / "data" / "interim"))
    s.add_argument("--stocks", type=int, default=120)
    s.set_defaults(fn=cmd_demo_real)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
