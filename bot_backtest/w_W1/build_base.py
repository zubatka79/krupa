"""ЕДИНСТВЕННАЯ база бэктеста = боевой бот.
Берёт конфиг и код из свежей копии main (/home/claude/krupa_main), генерирует сигналы,
оставляет только боевые пары монета/сторона/ключ (+Q4), убирает disabled_keys, применяет R3.
Результат: BASE_LIVE.pkl + BASE_LIVE.json (коммит, настройки, число сигналов)."""
import json, os, pickle, subprocess, sys
sys.path.insert(0, "/home/claude/w_W1")
REPO = "/home/claude/krupa_main"
pass  # без сети: берём локальную копию main (ce18fa5)
commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
C = json.load(open(f"{REPO}/ai_trader_v2/config_ai_trader.json"))
F = C["filters"]; R3 = C["r3_btc_rsi_filter"]
LM = {c["symbol"]: c["key"] for c in C["long_coins"]}; SM = {c["symbol"]: c["key"] for c in C["short_coins"]}
dis = set(F.get("disabled_keys") or [])
syms = ",".join(sorted(set(LM) | set(SM)))
env = dict(os.environ, LS="1" if F.get("retail_ls_enabled", True) else "", LSZ=str(F["retail_ls_max_abs_z"]),
           OVR=json.dumps({"long": LM, "short": SM}), OUT="/home/claude/w_W1/_gen_live.pkl")
subprocess.run([sys.executable, "-W", "ignore", "/home/claude/w_W1/btsignals_k.py", "0", syms], env=env, check=True)
import pandas as pd
from btsim import START_MS, M15
from ta_feat import feats_for
d = pickle.load(open("/home/claude/w_W1/_gen_live.pkl", "rb"))["rows"]
d = d[d.final.isin(["LONG", "SHORT"])].copy()
ok = [((r.final == "LONG" and r.symbol in LM and (r.key == LM[r.symbol] or r.key.startswith("Q4"))) or
       (r.final == "SHORT" and r.symbol in SM and (r.key == SM[r.symbol] or r.key.startswith("Q4")))) and r.key not in dis
      for r in d.itertuples()]
d = d[ok]
d["g"] = ((d.bar_ts.astype("int64") - START_MS) // M15).astype(int)
if R3.get("enabled"):
    v = feats_for("BTCUSDT").rsi1h.to_numpy()[d.g.values]; t = float(R3["threshold"])
    d = d[~(((d.final == "LONG") & (v <= t)) | ((d.final == "SHORT") & ((100 - v) <= t)))]
d.to_pickle("/home/claude/w_W1/BASE_LIVE.pkl")
meta = dict(commit=commit, ls_z=F["retail_ls_max_abs_z"], disabled_removed=sorted(dis), r3=R3.get("enabled"),
            signals=d.final.value_counts().to_dict())
json.dump(meta, open("/home/claude/w_W1/BASE_LIVE.json", "w"), ensure_ascii=False, indent=1)
print(meta)
