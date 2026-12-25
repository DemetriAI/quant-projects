import math, pytest
from options import bs_delta, bs_price, hedge_profit, mc_price, implied_vol
P = dict(S=100, K=100, T=1, r=0.05, sigma=0.2)

def test_textbook_value():
    assert bs_price(**P) == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(**P, kind="put") == pytest.approx(5.5735, abs=1e-4)

def test_put_call_parity():
    for K in (70, 100, 140):
        q = {**P, "K": K}
        assert bs_price(**q) - bs_price(**q, kind="put") == pytest.approx(100 - K * math.exp(-0.05), abs=1e-10)

@pytest.mark.parametrize("K,kind", [(80, "call"), (100, "call"), (120, "put")])
def test_simulation_lands_on_formula(K, kind):
    q = {**P, "K": K}
    price, se = mc_price(**q, kind=kind, n=100_000, seed=1)
    assert abs(price - bs_price(**q, kind=kind)) < 4 * se

def test_standard_error_shrinks_as_root_n():
    a, b = mc_price(**P, n=10_000, seed=2)[1], mc_price(**P, n=160_000, seed=2)[1]
    assert a / b == pytest.approx(4, rel=0.1)

def test_implied_vol_round_trip():
    assert implied_vol(bs_price(**P), 100, 100, 1, 0.05) == pytest.approx(0.2, abs=1e-8)

def test_implied_vol_rejects_impossible_price():
    with pytest.raises(ValueError):
        implied_vol(101, 100, 100, 1, 0.05)

def test_delta_is_the_slope_of_the_price():
    up, down = bs_price(**{**P, "S": 100.01}), bs_price(**{**P, "S": 99.99})
    assert bs_delta(**P) == pytest.approx((up - down) / .02, abs=1e-6)

def test_hedging_breaks_even_only_when_the_volatility_guess_is_right():
    right, calm, wild = (hedge_profit(v, paths=4000, seed=1) for v in (.2, .1, .3))
    assert abs(right.mean()) < 4 * right.std() / math.sqrt(4000)
    # Roughly the price gap between the two volatilities, by theory.
    assert calm.mean() == pytest.approx(bs_price(**P) - bs_price(**{**P, "sigma": .1}), abs=.1)
    assert wild.mean() == pytest.approx(bs_price(**P) - bs_price(**{**P, "sigma": .3}), abs=.15)
