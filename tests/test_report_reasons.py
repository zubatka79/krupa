import unittest
from ai_trader_v2.diagnostics import classify_and_humanize_reason as c, _split_reasons


class TestReasons(unittest.TestCase):
    def test_engine_strings_are_classified(self):
        cases = {
            "Direction Mode (only_short)": "Режим направления",
            "Low ADX15 (15.4 < 18)": "ADX15 < 18",
            "Retail L/S crowded (z=-1.50 < -1)": "Retail L/S",
            "BTC 4H+1D Regime (LONG off)": "Режим BTC",
            "N2 Anti-Climax (ADX15=40>=35, ATR15=1.2%>=1)": "N2 Антиклимакс / ATR",
            "Low RVOL (0.9 < 1.1)": "RVOL < 1.1",
        }
        for tok, cat in cases.items():
            self.assertEqual(c(tok, side="SHORT")[0], cat, tok)

    def test_split_keeps_parentheses(self):
        self.assertEqual(len(_split_reasons("N2 (a, b), Low RVOL (x)")), 2)


if __name__ == "__main__":
    unittest.main()
