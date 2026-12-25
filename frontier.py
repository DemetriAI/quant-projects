"""Lowest-risk mix at every level of return, and how badly it trusts the return guesses you feed it."""
import numpy as np
from scipy.optimize import minimize

TICKERS = ["AAPL", "JPM", "XOM", "JNJ", "PG"]


def min_variance(mu, cov, target=None):
    """Long-only weights with the least variance (optionally at a target return)."""
    n, k = len(mu), 1 / np.trace(cov)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
    if target is not None:
        if np.ptp(mu) < 1e-12:
            raise ValueError("every asset has the same return, so a return target means nothing")
        cons.append({"type": "eq", "fun": lambda w: (w @ mu - target), "jac": lambda w: mu})
    r = minimize(lambda w: k * (w @ cov @ w), np.full(n, 1 / n), jac=lambda w: 2 * k * (cov @ w), bounds=[(0, 1)] * n,
                 constraints=cons, method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    if not r.success:
        raise RuntimeError(r.message)
    return r.x


def frontier(mu, cov, points=60):
    rets = np.linspace(mu.min(), mu.max(), points)
    W = np.array([min_variance(mu, cov, t) for t in rets])
    return {"ret": rets, "vol": np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W)), "weights": W}


def random_portfolios(n, count, seed=0):
    return np.random.default_rng(seed).dirichlet(np.ones(n), count)


def tangency(mu, cov, long_only=True):
    """Best return per unit of risk, cash at 0%. Without the long-only rule it may borrow and short freely."""
    if not long_only:
        w = np.linalg.solve(cov, mu)
        if w.sum() <= 0:
            raise ValueError("no best mix exists: rescaling these weights would flip them into the worst one")
        return w / w.sum()
    if mu.max() <= 0:
        raise ValueError("no asset has a positive expected return")
    # Solve on y = w / (w @ mu): minimise risk at one unit of return, then rescale to sum to 1.
    n, k = len(mu), 1 / np.trace(cov); s = 1 / np.abs(mu).max(); m = mu * s
    r = minimize(lambda y: k * (y @ cov @ y), np.eye(n)[mu.argmax()] / m.max(), jac=lambda y: 2 * k * (cov @ y), bounds=[(0, None)] * n,
                 constraints=[{"type": "eq", "fun": lambda y: y @ m - 1, "jac": lambda y: m}], method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    if not r.success:
        raise RuntimeError(r.message)
    return r.x / r.x.sum()


def walk_forward(R, choose, look=756, hold=252):
    """Once a year pick weights from the past `look` days only, then hold: weights drift with prices until the next pick."""
    out, biggest = [], 0.0
    for s in range(look, len(R), hold):
        past, ahead = R[s - look:s], R[s:s + hold]
        w = choose(past.mean(0), np.cov(past.T)); biggest = max(biggest, float(np.abs(w).max()))
        value = np.concatenate([[1], 1 + (np.cumprod(1 + ahead, axis=0) - 1) @ w])
        out.append(value[1:] / value[:-1] - 1)
    return np.concatenate(out), biggest


def sharpe(x):
    return x.mean(-1) / x.std(-1, ddof=1) * np.sqrt(252)


def sharpe_gap_range(a, b, seed=0, block=21, draws=2000):
    """95% range for Sharpe(a) - Sharpe(b), resampling the same 21-day blocks from both."""
    rng, n = np.random.default_rng(seed), len(a); gaps = []
    for _ in range(draws):
        i = (rng.integers(0, n - block + 1, n // block)[:, None] + np.arange(block)).ravel()
        gaps.append(sharpe(a[i]) - sharpe(b[i]))
    return [round(float(x), 2) for x in np.percentile(gaps, [2.5, 97.5])]


def main():
    import matplotlib.ticker
    from common import BLUE, INK, MUTED, ORANGE, chart, load_prices, save, save_chart
    days, px = load_prices(TICKERS)
    R = px[1:] / px[:-1] - 1
    mu, cov = R.mean(0) * 252, np.cov(R.T) * 252
    f = frontier(mu, cov); W = random_portfolios(5, 10_000, seed=1)
    r, v = W @ mu, np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    gap = v - np.interp(r, f["ret"], f["vol"]); near = np.argsort(gap)[:200]
    exact = np.array([np.sqrt((w := min_variance(mu, cov, x)) @ cov @ w) for x in r[near]])

    named = lambda w: {t: round(float(x), 3) for t, x in zip(TICKERS, w)}
    # The catch, part 1: move one return guess by its own margin of error and watch the "best" mix move.
    i = TICKERS.index("JPM"); se = R.std(0, ddof=1) * 252 / np.sqrt(len(R))
    bumped = {k: named(tangency(mu + x * se[i] * np.eye(5)[i], cov)) for k, x in (("lower", -1), ("higher", 1))}
    # Part 2: choose the mix every year on the past 3 years, hold it for the next year, against a plain equal split.
    look = 756
    rules = {"optimized_long_only": tangency, "optimized_with_shorting": lambda m, c: tangency(m, c, False), "lowest_risk_ignoring_returns": lambda m, c: min_variance(m, c), "equal_split": lambda m, c: np.full(5, .2)}
    runs = {k: walk_forward(R, rule, look) for k, rule in rules.items()}
    live, big = {k: x[0] for k, x in runs.items()}, runs["optimized_with_shorting"][1]
    save("frontier", {
        "tickers": TICKERS, "first_day": str(days[0]), "last_day": str(days[-1]), "yearly_return_estimate": named(mu), "plus_or_minus_one_se": named(se),
        "random_portfolios": len(W), "random_portfolios_that_beat_the_curve": int((v[near] < exact - 1e-6).sum()),
        "best_mix_long_only": named(tangency(mu, cov)), "best_mix_with_shorting": named(tangency(mu, cov, False)),
        "best_mix_if_JPM_guess_moves_one_standard_error": bumped,
        "out_of_sample_from": str(days[look + 1]), "out_of_sample_sharpe": {k: round(float(sharpe(x)), 2) for k, x in live.items()},
        "sharpe_assumes_cash_pays": 0, "out_of_sample_sharpe_if_cash_pays_2_percent": {k: round(float(sharpe(x - .02 / 252)), 2) for k, x in live.items()}, "equal_split_lead_95_range": {k: sharpe_gap_range(live["equal_split"], live[k]) for k in rules if k != "equal_split"},
        "out_of_sample_yearly_return": {k: round(float(x.mean() * 252), 4) for k, x in live.items()},
        "out_of_sample_yearly_vol": {k: round(float(x.std(ddof=1) * np.sqrt(252)), 4) for k, x in live.items()}, "biggest_single_weight_with_shorting": round(big, 2)})
    fig, ax = chart("The lowest-risk curve, and 10,000 random mixes sitting inside it", "Risk (yearly volatility)", "Average yearly return, 2010 to 2026")
    ax.scatter(v, r, s=4, color="#84b9f3", alpha=.5, lw=0, label="Random mix")
    j = int(f["vol"].argmin())   # below this point more return costs no extra risk, so nobody would choose it
    ax.plot(f["vol"][j:], f["ret"][j:], color=ORANGE, lw=2.5, label="Lowest risk at each return")
    ax.plot(f["vol"][:j + 1], f["ret"][:j + 1], color=ORANGE, lw=1.5, ls=":")
    sd = np.sqrt(np.diag(cov)); ax.scatter(sd, mu, s=60, color=BLUE, ec="white", lw=2, zorder=5, label="Single stock")
    for t, x, y in zip(TICKERS, sd, mu):
        ax.annotate(t, (x, y), (6, 5), textcoords="offset points", color=INK)
    for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(lambda z, _: f"{z:.0%}")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.05))
    ax.legend(frameon=False, loc="upper left", markerscale=1.5); save_chart(fig, "frontier")


if __name__ == "__main__":
    main()
