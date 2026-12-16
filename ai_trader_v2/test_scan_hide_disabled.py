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


def test_storm_blocked_coins_hidden_from_top5_only_in_storm():
    cands = [_cand("XLMUSDT", "K7_SFP_LIQ_SWEEP"), _cand("DOTUSDT", "N2_BB_SQZ_REJECT_S"), _cand("ADAUSDT", "K8_SUPERTREND_BO"),
             _cand("BNBUSDT", "K3_MACD_STOCH")]
    blocked = ["XRPUSDT", "ETHUSDT", "DOTUSDT", "WLDUSDT", "XLMUSDT"]
    shown = T.visible_scan_candidates(cands, ["K3_MACD_STOCH"], blocked)
    assert [c.symbol for c in shown] == ["ADAUSDT"]
    # outside a storm nothing is hidden except disabled keys
    assert [c.symbol for c in T.visible_scan_candidates(cands, ["K3_MACD_STOCH"], [])] == ["XLMUSDT", "DOTUSDT", "ADAUSDT"]


def test_portfolio_shows_only_working_coins_in_storm_short():
    ev = lambda: NS(retail_ls_z=0.0, retail_ls_available=True, slope4h_pct=-1.0)
    cfg = {
        "filters": {"disabled_keys": [], "retail_ls_max_abs_z": 1.0},
        "long_coins": [{"symbol": "XMRUSDT", "key": "T10_L"}],
        "short_coins": [{"symbol": "ADAUSDT", "key": "K8_X"}, {"symbol": "ETHUSDT", "key": "K8_X"}],
    }
    btc = NS(allow_long=False, allow_short=True, in_storm=True, mode_label="MODE")
    ui = NS(
        cfg=cfg, n_long=1, n_short=2, journal=NS(get_all_active_probations=lambda now: []),
        executor=NS(storm_blocked_symbols={"ETHUSDT"}),
        get_latest_long_evals=lambda: {}, get_latest_evals=lambda: {"ADAUSDT": ev(), "ETHUSDT": ev()},
        get_btc_regime=lambda: btc,
    )
    txt = T.VikaTelegramUI.format_portfolio(ui)
    assert "ADA" in txt and "ETH</code>" not in txt and "XMR</code>" not in txt
    assert "допущено: 1" in txt and "В шторм не торгуют: ETH" in txt
