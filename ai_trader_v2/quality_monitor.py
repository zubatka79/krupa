"""Live quality monitor: rolling win rate and hard-stop rate vs the backtest (display/alerts only, no trading effect)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class QualityConfig:
    enabled: bool = True
    window: int = 50
    min_trades: int = 20
    bt_winrate: float = 88.5
    bt_sl_rate: float = 11.4
    alert_winrate: float = 82.0
    recover_margin: float = 1.0
    weekly_report: bool = True
    weekly_hour_utc: int = 7  # Monday 07:00 UTC = 08:00 Warsaw (winter)

    @staticmethod
    def from_cfg(cfg: Optional[Dict[str, Any]]) -> "QualityConfig":
        c = dict(cfg or {})
        d = QualityConfig()
        return QualityConfig(
            enabled=bool(c.get("enabled", d.enabled)),
            window=int(c.get("window", d.window)),
            min_trades=int(c.get("min_trades", d.min_trades)),
            bt_winrate=float(c.get("bt_winrate", d.bt_winrate)),
            bt_sl_rate=float(c.get("bt_sl_rate", d.bt_sl_rate)),
            alert_winrate=float(c.get("alert_winrate", d.alert_winrate)),
            recover_margin=float(c.get("recover_margin", d.recover_margin)),
            weekly_report=bool(c.get("weekly_report", d.weekly_report)),
            weekly_hour_utc=int(c.get("weekly_hour_utc", d.weekly_hour_utc)),
        )


def format_line(q: Dict[str, Any], cfg: QualityConfig) -> str:
    """One status line, e.g. '📈 Качество (последние 50): WR 90.0% (тест 88.5%) | стопы 8.0% (тест 11.4%) 🟢'."""
    n = int(q.get("trades", 0))
    if n < cfg.min_trades:
        return f"📈 Качество: набирается статистика (<code>{n}/{cfg.min_trades}</code> сделок)"
    wr = float(q["wr"])
    sl = float(q["sl_rate"])
    icon = "🟢" if wr >= cfg.alert_winrate else "🔴"
    return (
        f"📈 Качество (последние {n}): WR <code>{wr:.1f}%</code> (тест {cfg.bt_winrate:g}%) | "
        f"стопы <code>{sl:.1f}%</code> (тест {cfg.bt_sl_rate:g}%) {icon}"
    )


def evaluate_alert(q: Dict[str, Any], cfg: QualityConfig, alert_active: bool) -> Tuple[bool, Optional[str]]:
    """Return (new_alert_active, message_or_None). Alerts once on a drop below the threshold and once on recovery."""
    if not cfg.enabled or int(q.get("trades", 0)) < cfg.min_trades:
        return alert_active, None
    wr = float(q["wr"])
    if (not alert_active) and wr < cfg.alert_winrate:
        return True, (
            f"🔴 <b>КАЧЕСТВО СДЕЛОК УПАЛО</b>\n"
            f"Винрейт за последние <code>{q['trades']}</code> сделок: <b>{wr:.1f}%</b> "
            f"(порог {cfg.alert_winrate:g}%, в тесте {cfg.bt_winrate:g}%)\n"
            f"Доля жёстких стопов: <code>{float(q['sl_rate']):.1f}%</code> (в тесте {cfg.bt_sl_rate:g}%)\n"
            f"<i>Рынок может вести себя не так, как в бэктесте. Бот продолжает работать — стоит посмотреть статистику.</i>"
        )
    if alert_active and wr >= cfg.alert_winrate + cfg.recover_margin:
        return False, (
            f"🟢 <b>Качество сделок восстановилось</b>\n"
            f"Винрейт за последние <code>{q['trades']}</code> сделок: <b>{wr:.1f}%</b> (порог {cfg.alert_winrate:g}%)"
        )
    return alert_active, None


def week_key(now_ms: int) -> str:
    y, w, _ = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).isocalendar()
    return f"{y}-W{w:02d}"


def weekly_due(now_ms: int, last_key: str, cfg: QualityConfig) -> Tuple[bool, str]:
    """Weekly report due on Monday at/after weekly_hour_utc, once per ISO week (also catches up later in the week)."""
    key = week_key(now_ms)
    if not cfg.enabled or not cfg.weekly_report or key == last_key:
        return False, key
    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
    if dt.isoweekday() == 1 and dt.hour < cfg.weekly_hour_utc:
        return False, key
    return True, key


def format_weekly(q: Dict[str, Any], cfg: QualityConfig) -> str:
    return "📊 <b>НЕДЕЛЬНАЯ СВЕРКА С БЭКТЕСТОМ | Vika Hybrid</b>\n" + format_line(q, cfg) + (
        f"\n<i>Тревога, если винрейт ниже {cfg.alert_winrate:g}% (при безубыточности ~76%).</i>"
    )
