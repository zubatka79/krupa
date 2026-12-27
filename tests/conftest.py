import pytest

from ai_trader_v2 import paper_book


@pytest.fixture(autouse=True)
def _count_every_paper_trade(monkeypatch):
    """The test trades have made-up times; test_paper_since checks the real cutoff."""
    monkeypatch.setattr(paper_book, "SINCE_MS", 0)
