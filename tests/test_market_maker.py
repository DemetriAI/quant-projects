import numpy as np, pytest
from market_maker import reservation_price, total_spread, simulate

def test_formulas():
    assert reservation_price(100, 5, 0.1, 2, 0.5) == pytest.approx(100 - 5 * .1 * 4 * .5)
    assert total_spread(0.1, 2, 1.5, 0.5) == pytest.approx(.1 * 4 * .5 + 20 * np.log(1 + .1 / 1.5))

def test_long_inventory_lowers_quotes():
    assert reservation_price(100, 3, .1, 2, 1) < 100 < reservation_price(100, -3, .1, 2, 1)

def test_leaning_cuts_risk_versus_symmetric():
    lean, sym = simulate(runs=4000, seed=1), simulate(runs=4000, seed=1, lean=False)
    assert lean["pnl"].std() < .7 * sym["pnl"].std() and lean["q"].std() < .6 * sym["q"].std()
    assert lean["pnl"].mean() < sym["pnl"].mean()

def test_wealth_identity_without_price_moves():
    r = simulate(runs=200, seed=2, sigma=0)        # no price risk: profit = half-spread per fill
    assert np.allclose(r["pnl"], r["fills"] * total_spread(.1, 0, 1.5, 0) / 2)

def test_adverse_moves_cost_money():
    assert simulate(runs=2000, seed=3, adverse=.5)["pnl"].mean() < simulate(runs=2000, seed=3)["pnl"].mean()

def test_tick_rounds_quotes_outward():
    r = simulate(runs=200, seed=4, sigma=0, tick=1.0)
    assert np.allclose(r["pnl"], r["fills"] * 1.0)

def test_reproduces_table_1_of_the_2008_paper():
    # Printed for 1,000 runs: profit 65.0 (sd 6.6), final inventory sd 2.9 leaning; 68.4 (12.7), 8.4 plain.
    for lean, profit, sd, q_sd in ((True, 65.0, 6.6, 2.9), (False, 68.4, 12.7, 8.4)):
        r = simulate(runs=10_000, seed=5, lean=lean)
        assert r["pnl"].mean() == pytest.approx(profit, abs=1.5)
        assert r["pnl"].std() == pytest.approx(sd, rel=.1) and r["q"].std() == pytest.approx(q_sd, rel=.1)
