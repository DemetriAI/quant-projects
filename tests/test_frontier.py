import itertools
import numpy as np, pytest
from frontier import min_variance, frontier, random_portfolios, tangency, walk_forward
MU = np.array([.06, .08, .10, .12, .14])
C = np.full((5, 5), .3); np.fill_diagonal(C, 1); SD = np.array([.12, .15, .20, .25, .32]); COV = C * np.outer(SD, SD)

def test_two_asset_closed_form():
    cov = np.array([[.04, .006], [.006, .09]]); w = min_variance(np.array([.1, .1]), cov)
    assert w[0] == pytest.approx((.09 - .006) / (.04 + .09 - .012), abs=1e-5)

def test_constraints_hold():
    for t in (.07, .10, .13):
        w = min_variance(MU, COV, t)
        assert w.sum() == pytest.approx(1) and w @ MU == pytest.approx(t, abs=1e-7) and w.min() >= -1e-9

def test_no_random_portfolio_beats_the_curve():
    f = frontier(MU, COV, 60); W = random_portfolios(5, 10_000, seed=1)
    r, v = W @ MU, np.sqrt(np.einsum("ij,jk,ik->i", W, COV, W))
    assert W.shape == (10_000, 5) and np.allclose(W.sum(1), 1)
    best = np.interp(r, f["ret"], f["vol"])   # chord of a convex curve: sits on or above it
    exact = np.array([np.sqrt((w := min_variance(MU, COV, x)) @ COV @ w) for x in r[np.argsort(v - best)[:25]]])
    assert (v[np.argsort(v - best)[:25]] >= exact - 1e-6).all()

def test_tangency_has_best_sharpe():
    w = tangency(MU, COV); s = lambda x: x @ MU / np.sqrt(x @ COV @ x)
    assert w.sum() == pytest.approx(1)
    assert all(s(w) >= s(x) - 1e-9 for x in random_portfolios(5, 500, seed=2))

def test_same_returns_with_a_target_is_refused():
    with pytest.raises(ValueError):
        min_variance(np.array([.1, .1]), np.eye(2), .1)

def exact_min_variance(mu, cov, target):
    """Independent answer: solve the equations for every subset of stocks, keep the best one with no negative weight."""
    best = np.inf
    for size in range(1, 6):
        for idx in map(list, itertools.combinations(range(5), size)):
            A = np.vstack([np.ones(size), mu[idx]]); c = cov[np.ix_(idx, idx)]
            sol = np.linalg.lstsq(np.block([[c, A.T], [A, np.zeros((2, 2))]]), np.r_[np.zeros(size), 1, target], rcond=None)[0][:size]
            if sol.min() >= -1e-10 and np.allclose(A @ sol, [1, target], atol=1e-9): best = min(best, sol @ c @ sol)
    return best

def test_solver_matches_exact_answer():
    for t in np.linspace(.062, .138, 20):
        w = min_variance(MU, COV, t)
        assert w @ COV @ w == pytest.approx(exact_min_variance(MU, COV, t), rel=1e-6)

def test_walk_forward_sees_only_the_past_and_lets_weights_drift():
    R = np.random.default_rng(3).normal(.0005, .01, (400, 2)); seen = []
    def choose(m, c):
        seen.append(m); return np.array([.5, .5])
    out, biggest = walk_forward(R, choose, look=100, hold=150)
    assert np.allclose(seen, [R[0:100].mean(0), R[150:250].mean(0)]) and len(out) == 300 and biggest == .5
    # By hand: half in each on day 100, untouched for 150 days.
    assert np.prod(1 + out[:150]) == pytest.approx(.5 * np.prod(1 + R[100:250, 0]) + .5 * np.prod(1 + R[100:250, 1]))

def test_shorting_mix_refuses_to_flip_into_the_worst_one():
    with pytest.raises(ValueError):
        tangency(np.array([.02, -.10]), np.diag([.04, .04]), long_only=False)
