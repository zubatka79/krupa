import json

from ai_trader_v2 import paper_book as PB
from ai_trader_v2 import reversal_scanner as RS

CUT = 1_798_376_992_000


class Journal(dict):
    def get_kv(self, k, d=""):
        return self.get(k, d)

    def set_kv(self, k, v):
        self[k] = v


def test_old_trades_are_kept_but_not_counted(monkeypatch):
    monkeypatch.setattr(PB, "SINCE_MS", CUT)
    old = {"s": "OLDUSDT", "side": 1, "tf": 60, "t": CUT - 900_000, "tp": 1.2, "sl": 2.0, "win": 0, "end": CUT}
    new = {**old, "s": "NEWUSDT", "t": CUT + 900_000, "win": 1}
    journal = Journal()
    journal.set_kv("done", json.dumps([old, new]))
    book = PB.PaperBook(journal, "open", "done")
    assert [r["s"] for r in PB.current(book.done())] == ["NEWUSDT"]
    assert len(book.done()) == 2   # nothing is erased

    class Scanner:
        cfg = type("C", (), {"tf_min": 60})

        def paper(self):
            return PB.current(book.open()), PB.current(book.done())

    assert "10.0 из 10, сделок 1" in RS.paper_stats([Scanner()])
