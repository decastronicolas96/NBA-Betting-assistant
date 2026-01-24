"""
Unit tests for Quick Wins features.
Tests math functions for odds conversion, arbitrage detection, and dispersion metrics.
"""
import unittest
from app import (
    american_to_implied_prob,
    implied_prob_to_american,
    compute_dispersion_metrics,
    OutcomeOdds,
    NormalizedMarket,
    select_best_odds
)


class TestOddsConversion(unittest.TestCase):
    """Test American odds to implied probability conversion."""
    
    def test_positive_odds(self):
        """Test positive American odds."""
        self.assertAlmostEqual(american_to_implied_prob(100), 0.5, places=3)
        self.assertAlmostEqual(american_to_implied_prob(200), 0.333, places=3)
        self.assertAlmostEqual(american_to_implied_prob(150), 0.4, places=3)
    
    def test_negative_odds(self):
        """Test negative American odds."""
        self.assertAlmostEqual(american_to_implied_prob(-100), 0.5, places=3)
        self.assertAlmostEqual(american_to_implied_prob(-200), 0.667, places=3)
        self.assertAlmostEqual(american_to_implied_prob(-150), 0.6, places=3)
    
    def test_round_trip(self):
        """Test round-trip conversion."""
        test_odds = [100, -100, 200, -200, 150, -150, 110, -110]
        for odds in test_odds:
            prob = american_to_implied_prob(odds)
            converted_back = implied_prob_to_american(prob)
            # Allow some rounding tolerance
            self.assertAlmostEqual(odds, converted_back, delta=1)


class TestDispersionMetrics(unittest.TestCase):
    """Test dispersion metric calculations."""
    
    def test_single_odds(self):
        """Test with single odds value."""
        odds_list = [OutcomeOdds("Book1", -110)]
        metrics = compute_dispersion_metrics(odds_list)
        self.assertEqual(metrics["range"], 0.0)
        self.assertEqual(metrics["std"], 0.0)
        self.assertEqual(metrics["num_books"], 1)
    
    def test_multiple_odds(self):
        """Test with multiple odds values."""
        odds_list = [
            OutcomeOdds("Book1", -110),  # ~0.524
            OutcomeOdds("Book2", -105),  # ~0.512
            OutcomeOdds("Book3", -115),  # ~0.535
        ]
        metrics = compute_dispersion_metrics(odds_list)
        self.assertGreater(metrics["range"], 0.0)
        self.assertGreater(metrics["std"], 0.0)
        self.assertEqual(metrics["num_books"], 3)
    
    def test_empty_list(self):
        """Test with empty list."""
        metrics = compute_dispersion_metrics([])
        self.assertEqual(metrics["range"], 0.0)
        self.assertEqual(metrics["num_books"], 0)


class TestBestOddsSelection(unittest.TestCase):
    """Test best odds selection logic."""
    
    def test_moneyline_best_odds(self):
        """Test selecting best odds for moneyline."""
        market = NormalizedMarket(
            market_type="moneyline",
            home_team="Lakers",
            away_team="Celtics",
            outcomes={
                "home": [
                    OutcomeOdds("Book1", -110),
                    OutcomeOdds("Book2", -105),  # Best (lower implied prob)
                    OutcomeOdds("Book3", -115),
                ],
                "away": [
                    OutcomeOdds("Book1", +100),
                    OutcomeOdds("Book2", +105),  # Best (lower implied prob)
                    OutcomeOdds("Book3", +95),
                ]
            }
        )
        best = select_best_odds(market)
        self.assertEqual(best["home"].bookmaker, "Book2")
        self.assertEqual(best["home"].odds, -105)
        self.assertEqual(best["away"].bookmaker, "Book2")
        self.assertEqual(best["away"].odds, +105)


class TestArbitrageDetection(unittest.TestCase):
    """Test arbitrage detection logic."""
    
    def test_arbitrage_exists(self):
        """Test when arbitrage opportunity exists."""
        # Best odds that create arbitrage
        home_odds = OutcomeOdds("Book1", -100)  # 50% implied
        away_odds = OutcomeOdds("Book2", -100)  # 50% implied
        # Total = 100%, no arb
        
        # But if we have better odds:
        home_odds_better = OutcomeOdds("Book1", -105)  # ~51.2% implied
        away_odds_better = OutcomeOdds("Book2", -105)  # ~51.2% implied
        # Total = 102.4%, no arb (over 100%)
        
        # True arb case:
        home_odds_arb = OutcomeOdds("Book1", -110)  # ~52.4% implied
        away_odds_arb = OutcomeOdds("Book2", +120)  # ~45.5% implied
        # Total = 97.9%, arb exists!
        total_prob = home_odds_arb.implied_prob + away_odds_arb.implied_prob
        self.assertLess(total_prob, 1.0)
        arb_margin = 1.0 - total_prob
        self.assertGreater(arb_margin, 0.0)


if __name__ == "__main__":
    unittest.main()
