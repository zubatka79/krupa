# Данные по монетам (Bybit USDT-фьючерсы) — для исследований, НЕ для боевого бота

Эта ветка отдельная, к `main` и к серверу отношения не имеет.

- `coins_data/candles_15m/<МОНЕТА>_15m.npz` — 15-минутные свечи 41 монеты, 2022-01-01 … 2026-12-01 (у молодых монет — с их листинга). Поля: timestamp (мс UTC), open, high, low, close, volume, turnover, spot_close.
- `coins_data/funding_history.csv` — фандинг (symbol, timestamp_ms, funding_rate).
- `coins_data/macro_events_history_2025_2026.json` — даты FOMC/CPI/NFP.
- `coins_data/ls_history/` — история соотношения лонг/шорт.
- `zadanie/` — задание (`ЗАДАНИЕ.md`), код исследования и скрипт `download_bybit.py` для докачки новых монет.

Чтение в Python: `z = np.load('coins_data/candles_15m/ETHUSDT_15m.npz'); z['close']`
