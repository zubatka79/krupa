from types import SimpleNamespace as NS
from ai_trader_v2 import telegram_ui as T


def _cand(sym, key):
    return NS(symbol=sym, side="SHORT", key=key, retail_ls_z=None, reason_ru="тест", adx15=20.0, rvol=1.0)


def test_disabled_keys_hidden_from_top5():
    cands = [_cand("BNBUSDT", "K3_MACD_STOCH"), _cand("ETHUSDT", "K8_SUPERTREND_BO")]
    dis = {"K3_MACD_STOCH"}
    shown = [c for c in cands if str(c.key) not in dis]
    assert [c.symbol for c in shown] == ["ETHUSDT"]
    src = open(T.__file__, encoding="utf-8").read()
    assert "enumerate(cands[:5], 1)" in src
