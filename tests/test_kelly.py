import numpy as np, pytest
from kelly import kelly_fraction, growth_rate, zero_growth_fraction, simulate

def test_kelly_is_ten_percent_for_55_coin():
    assert kelly_fraction(0.55) == pytest.approx(0.10)

def test_no_edge_means_no_bet():
    assert kelly_fraction(0.5) == 0 and kelly_fraction(0.4) == 0

def test_kelly_maximises_growth():
    f = np.linspace(0, 0.5, 5001)
    assert f[np.argmax(growth_rate(f, 0.55))] == pytest.approx(0.10, abs=1e-3)

def test_double_kelly_kills_growth():
    z = zero_growth_fraction(0.55)
    assert z == pytest.approx(0.20, abs=0.005)
    assert growth_rate(z, 0.55) == pytest.approx(0, abs=1e-10)
    assert growth_rate(0.25, 0.55) < 0

def test_simulation_matches_formula():
    r = simulate(0.10, 0.55, flips=1000, paths=4000, seed=3)
    assert r["mean_growth"] == pytest.approx(growth_rate(0.10, 0.55), abs=2e-4)

def test_drawdown_counts_the_starting_bankroll():
    # A coin that always loses: 10% bets, 10 flips -> 1 - 0.9**10 below the start.
    r = simulate(0.10, 0.0, flips=10, paths=5, seed=1)
    assert r["median_max_drawdown"] == pytest.approx(1 - 0.9**10)
