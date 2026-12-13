# Выгрузка 15-минутных свечей и фандинга с Bybit (USDT-фьючерсы) за 2022-01-01 … сегодня.
# Запуск:  python3 download_bybit.py
# Результат: папка bybit_data/ с файлами <МОНЕТА>_15m.npz и funding_<МОНЕТА>.csv
# Ключи API не нужны (только публичные данные). Нужен только пакет numpy и requests.
import os, time, csv
import numpy as np, requests

OLD_COINS = """
1000PEPEUSDT AAVEUSDT ADAUSDT ALGOUSDT APTUSDT ARBUSDT ATOMUSDT AVAXUSDT AXSUSDT BCHUSDT BNBUSDT BTCUSDT DOGEUSDT DOTUSDT ENAUSDT ETCUSDT ETHUSDT FILUSDT GALAUSDT HBARUSDT ICPUSDT LINKUSDT LTCUSDT MNTUSDT NEARUSDT OPUSDT PENGUUSDT PUMPFUNUSDT SANDUSDT SHIB1000USDT SOLUSDT SUIUSDT TAOUSDT TRXUSDT UNIUSDT WLDUSDT XLMUSDT XMRUSDT XRPUSDT
""".split()  # уже проверенные (нужны как база и для BTC-фильтров)

NEW_COINS = """
EOSUSDT ZECUSDT DASHUSDT XTZUSDT NEOUSDT IOTAUSDT QTUMUSDT ONTUSDT ZILUSDT VETUSDT
THETAUSDT EGLDUSDT KSMUSDT COMPUSDT MKRUSDT SNXUSDT SUSHIUSDT YFIUSDT 1INCHUSDT ENJUSDT
CHZUSDT MANAUSDT GRTUSDT RUNEUSDT KAVAUSDT ICXUSDT ZRXUSDT BATUSDT ANKRUSDT CELRUSDT
RSRUSDT STORJUSDT SKLUSDT LRCUSDT FLOWUSDT ROSEUSDT KNCUSDT MASKUSDT GMTUSDT APEUSDT
LDOUSDT INJUSDT IMXUSDT ARUSDT RVNUSDT ONEUSDT CELOUSDT BANDUSDT ALICEUSDT IOSTUSDT
HOTUSDT CRVUSDT DYDXUSDT C98USDT WOOUSDT AUDIOUSDT JASMYUSDT LPTUSDT ENSUSDT PEOPLEUSDT
""".split()  # новые, ещё не проверенные

COINS = OLD_COINS + [c for c in NEW_COINS if c not in OLD_COINS]

START_MS = 1640995200000          # 2022-01-01 00:00 UTC
END_MS = int(time.time() * 1000)
URL = "https://api.bybit.com/v5/market"
OUT = "bybit_data"
os.makedirs(OUT, exist_ok=True)
S = requests.Session()


def get(path, **params):
    for attempt in range(6):
        try:
            r = S.get(f"{URL}/{path}", params=params, timeout=20).json()
            if r.get("retCode") == 0:
                return r["result"]
            print("  ответ Bybit:", r.get("retMsg"))
        except Exception as e:
            print("  ошибка сети:", e)
        time.sleep(2 + attempt * 2)
    return None


def candles(sym):
    rows = {}
    end = END_MS
    while end > START_MS:
        res = get("kline", category="linear", symbol=sym, interval="15", end=end, limit=1000)
        if not res or not res["list"]:
            break
        for k in res["list"]:
            t = int(k[0])
            if t >= START_MS:
                rows[t] = [float(x) for x in k[1:7]]
        first = min(int(k[0]) for k in res["list"])
        if first >= end:
            break
        end = first - 1
        time.sleep(0.12)
    return rows


def funding(sym):
    out = []
    end = END_MS
    while end > START_MS:
        res = get("funding/history", category="linear", symbol=sym, endTime=end, limit=200)
        if not res or not res["list"]:
            break
        for f in res["list"]:
            out.append((int(f["fundingRateTimestamp"]), float(f["fundingRate"])))
        first = min(int(f["fundingRateTimestamp"]) for f in res["list"])
        if first >= end:
            break
        end = first - 1
        time.sleep(0.12)
    return sorted(set(out))


for sym in COINS:
    if os.path.exists(f"{OUT}/{sym}_15m.npz"):
        print(sym, "уже есть, пропуск")
        continue
    print(sym, "свечи…", flush=True)
    rows = candles(sym)
    if len(rows) < 1000:
        print(f"  {sym}: мало данных ({len(rows)} свечей) — пропуск")
        continue
    ts = np.array(sorted(rows), dtype=np.int64)
    a = np.array([rows[t] for t in ts])
    np.savez_compressed(f"{OUT}/{sym}_15m.npz", timestamp=ts, open=a[:, 0], high=a[:, 1], low=a[:, 2],
                        close=a[:, 3], volume=a[:, 4], turnover=a[:, 5])
    fr = funding(sym)
    with open(f"{OUT}/funding_{sym}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["symbol", "timestamp_ms", "funding_rate"])
        for t, r in fr:
            w.writerow([sym, t, r])
    d0 = time.strftime("%Y-%m-%d", time.gmtime(ts[0] / 1000))
    print(f"  {sym}: {len(ts)} свечей с {d0}, фандинг {len(fr)} записей", flush=True)

print("Готово. Заархивируй папку bybit_data (zip) и пришли один файл.")
