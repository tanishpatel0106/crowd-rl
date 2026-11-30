"""Known crowding episodes: a planted momentum-crowd unwind is found; a quiet week is not."""
from crowdrl.crowding_episodes import crowding_episodes
from crowdrl.pipeline_real import build_features
from crowdrl.testing.fake_wrds import make_fake_wrds


def test_planted_unwind_is_visible_and_quiet_week_is_not(tmp_path):
    make_fake_wrds(tmp_path / "raw", n_stocks=150, kappa_mom=3000.0, unwind=("2012-08-06", "2012-08-10"), unwind_frac=0.5)
    cfg = {"sample": {"start": "2010-06-01", "end": "2013-12-31"},
           "universe": {"top_n": 3000, "min_price": 1.0, "min_age_days": 100},
           "factors": ["momentum", "reversal", "low_risk"], "kappa0": {"momentum": 1500, "reversal": 300, "low_risk": 300},
           "crowding_episodes": [{"name": "unwind", "start": "2012-08-06", "end": "2012-08-10"},
                                 {"name": "quiet", "start": "2011-03-07", "end": "2011-03-11"}]}
    build_features(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False, robustness=False)
    out = crowding_episodes(cfg, tmp_path / "raw", tmp_path / "feat", verbose=False)
    uw, quiet = out["episodes"][0]["factors"]["momentum"], out["episodes"][1]["factors"]["momentum"]
    assert uw["mean_z"] < -3 and uw["rank_low_pct"] <= 0.01
    assert abs(uw["flow_sum_musd"] / -1500 - 1) < 0.3            # 50% of a $3bn book sold
    assert uw["factor_return"] < 0
    assert abs(quiet["mean_z"]) < 2
    assert len(out["dates"]) == len(out["series"]["momentum"])
