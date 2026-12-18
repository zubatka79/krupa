"""Mechanics tests exercise Q4, BNB long, etc. The live config switched them off on 2026-12-18 (honest variant),
so these tests re-enable them on their own copy of the config. The live config itself is checked elsewhere."""


def mech(cfg):
    q = cfg.get("q4_idle_fill")
    if isinstance(q, dict):
        q["enabled"] = True
    f = cfg.get("filters") or {}
    if "disabled_keys" in f:
        f["disabled_keys"] = [k for k in f["disabled_keys"] if k != "Q4_QUIET_SWING_TRAP"]
    if isinstance(cfg.get("long_coins"), list) and not any(c.get("symbol") == "BNBUSDT" for c in cfg["long_coins"]):
        cfg["long_coins"].append({"symbol": "BNBUSDT", "key": "T9_LIQ_SWEEP_HAMMER"})
    if isinstance(cfg.get("btc_oversold_long"), dict):
        cfg["btc_oversold_long"]["enabled"] = False
    return cfg
