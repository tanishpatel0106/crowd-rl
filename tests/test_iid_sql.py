import yaml
from pathlib import Path

from crowdrl.wrds_io.extract_taq_indicators import build_iid_sql


def test_iid_sql_from_config():
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "wrds.yaml").read_text())["taq_iid"]
    sql = build_iid_sql(cfg, 2010)
    assert "from taqmsec.wrds_iid_2010 a join wrdsapps_link_crsp_taqm.taqmclink b" in sql
    assert "a.buy_dv_lr - a.sell_dv_lr as oi_dollar" in sql
    assert "a.date as date" in sql and "b.permno as permno" in sql
    assert "coalesce(a.sym_suffix, '') = coalesce(b.sym_suffix, '')" in sql
    assert "(b.match_lvl <= 2)" in sql
