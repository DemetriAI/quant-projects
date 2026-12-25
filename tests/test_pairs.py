import numpy as np, pytest
from pairs import hedge_ratio, positions, walk_forward, adf_stat

def test_hedge_ratio_recovers_known_beta():
    rng = np.random.default_rng(0); b = np.cumsum(rng.normal(0, .01, 2000))
    a0, b0 = hedge_ratio(0.3 + 1.7 * b + rng.normal(0, .001, 2000), b)
    assert (a0, b0) == (pytest.approx(0.3, abs=.01), pytest.approx(1.7, abs=.02))

def test_position_rules():
    z = np.array([0, 2.1, 1.0, -0.1, -2.5, -1, 0.2, 0])
    assert positions(z, 2, 0).tolist() == [0, -1, -1, 0, 1, 1, 0, 0]

def _pair(n=3000, seed=0, tied=True):
    rng = np.random.default_rng(seed); lb = np.cumsum(rng.normal(0, .01, n)); s = np.zeros(n)
    for t in range(1, n): s[t] = (0.9 if tied else 1.0) * s[t-1] + rng.normal(0, .01)
    return np.exp(4 + lb + s), np.exp(4 + lb)

def test_makes_money_on_a_truly_tied_pair_and_costs_reduce_it():
    a, b = _pair()
    free, paid = walk_forward(a, b, cost=0)["ret"], walk_forward(a, b, cost=.001)["ret"]
    assert free.sum() > 0.5 and paid.sum() < free.sum()

def test_no_lookahead():
    # Changing prices after day t must not change any return up to day t.
    a, b = _pair(); full = walk_forward(a, b)["ret"]
    a2, b2 = a.copy(), b.copy(); a2[1501:] *= np.linspace(1, 3, len(a2) - 1501)
    assert np.allclose(walk_forward(a2, b2)["ret"][:1501], full[:1501])

def test_no_edge_on_unrelated_walks():
    sums = [walk_forward(*_pair(1500, s, tied=False), cost=0)["ret"].mean() for s in range(40)]
    assert abs(np.mean(sums)) < 3 * np.std(sums, ddof=1) / np.sqrt(40)

def test_costs_charged_twice_per_trade():
    a, b = _pair(); f, p = walk_forward(a, b, cost=0), walk_forward(a, b, cost=.001)
    assert f["ret"].sum() - p["ret"].sum() == pytest.approx(2 * .001 * len(p["trades"]))

def test_adf_separates_tied_from_untied():
    rng = np.random.default_rng(5); e = rng.normal(size=1000); s = np.zeros(1000)
    for t in range(1, 1000): s[t] = .8 * s[t-1] + e[t]
    assert adf_stat(s) < -3.34 < adf_stat(np.cumsum(e))

def test_one_trade_worked_by_hand():
    # 60 days to fit, then 20 to trade. A jumps on day 5 (signal), so we short A at the close of day 6 and first earn on day 7.
    # A falls back on day 8 (exit signal), so we are out at the close of day 9 and earn nothing on day 10.
    rng = np.random.default_rng(9); lb = np.cumsum(rng.normal(0, .02, 60)); la = 2 * lb + rng.normal(0, .002, 60)
    h = np.polyfit(lb, la, 1)[0]
    ra, rb = np.zeros(20), np.zeros(20); ra[5:11] = .10, .03, -.04, -.15, -.01, .05; rb[7] = .01
    a = np.concatenate([np.exp(la), np.exp(2 * lb[-1]) * np.cumprod(1 + ra)])
    b = np.concatenate([np.exp(lb), np.exp(lb[-1]) * np.cumprod(1 + rb)])
    r = walk_forward(a, b, cost=.001, FORM=60, TRADE=20)["ret"][60:]
    want = np.zeros(20)
    want[6] = -.001                                 # entry cost only
    want[7] = (.04 + h * .01) / (1 + h)             # short A gains 4%, long h of B gains 1%
    want[8] = .15 / (1 + h); want[9] = .01 / (1 + h) - .001
    assert np.allclose(r[:10], want[:10])           # later days may hold a new trade in the other direction
