"""Price one option two ways, then test the assumption both ways share: volatility never changes."""
import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(S, K, T, r, sigma, kind="call"):
    d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    sign = 1 if kind == "call" else -1
    return float(sign * (S * norm.cdf(sign * d1) - K * math.exp(-r * T) * norm.cdf(sign * d2)))


def mc_payoffs(S, K, T, r, sigma, kind="call", n=100_000, steps=50, seed=0):
    """Discounted payoffs of n random daily-style price paths under the same model."""
    rng, dt, log_s = np.random.default_rng(seed), T / steps, np.full(n, math.log(S))
    for _ in range(steps):
        log_s += (r - sigma**2 / 2) * dt + sigma * math.sqrt(dt) * rng.standard_normal(n)
    sign = 1 if kind == "call" else -1
    return math.exp(-r * T) * np.maximum(sign * (np.exp(log_s) - K), 0)


def mc_price(*a, **k):
    x = mc_payoffs(*a, **k)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def implied_vol(price, S, K, T, r, kind="call"):
    """The volatility that makes the formula match a price."""
    return brentq(lambda v: bs_price(S, K, T, r, v, kind) - price, 1e-6, 5)  # ValueError if no volatility fits


def main():
    from common import BLUE, MUTED, ORANGE, chart, load_prices, save, save_chart
    p = dict(S=100, K=100, T=1, r=0.05, sigma=0.2)
    exact, x = bs_price(**p), mc_payoffs(**p, seed=42)
    n = np.unique(np.geomspace(100, len(x), 300).astype(int))
    mean = np.cumsum(x)[n - 1] / n
    se = np.sqrt(np.maximum(np.cumsum(x**2)[n - 1] / n - mean**2, 0) / n)
    # One run can miss by luck, so repeat it 40 times and count how often the 95% range holds the formula price.
    runs = np.array([mc_price(**p, seed=1000 + i) for i in range(40)])
    inside = int((np.abs(runs[:, 0] - exact) < 1.96 * runs[:, 1]).sum())

    days, px = load_prices(["SPY"], "2005-01-01")
    ret = np.diff(np.log(px[:, 0]))
    roll = np.lib.stride_tricks.sliding_window_view(ret, 21).std(axis=1, ddof=1) * math.sqrt(252)
    z = np.abs(ret - ret.mean()) / ret.std(ddof=1)
    save("options", {
        "formula_call": round(exact, 4), "formula_put": round(bs_price(**p, kind="put"), 4),
        "simulated_call": round(float(mean[-1]), 4), "standard_error": round(float(se[-1]), 4), "paths": len(x),
        "forty_run_average": round(float(runs[:, 0].mean()), 4), "forty_run_standard_error": round(float(np.sqrt((runs[:, 1]**2).sum()) / 40), 4),
        "forty_runs_whose_95_range_holds_the_formula": inside,
        "spy_first_day": str(days[0]), "spy_last_day": str(days[-1]), "spy_days": len(ret),
        "spy_vol_whole_period": round(float(ret.std(ddof=1) * math.sqrt(252)), 4),
        "spy_21d_vol_min": round(float(roll.min()), 4), "spy_21d_vol_median": round(float(np.median(roll)), 4),
        "spy_21d_vol_max": round(float(roll.max()), 4),
        "spy_days_beyond_5_sd": int((z > 5).sum()), "expected_beyond_5_sd_if_normal": round(float(2 * norm.sf(5) * len(ret)), 4),
        "same_option_at_min_vol": round(bs_price(**{**p, "sigma": float(roll.min())}), 2),
        "same_option_at_max_vol": round(bs_price(**{**p, "sigma": float(roll.max())}), 2)})

    fig, ax = chart(f"One simulation closing in on the formula price of ${exact:.2f}", "Simulated price paths (log scale)", "Option price ($)")
    ax.fill_between(n, mean - 1.96 * se, mean + 1.96 * se, color=BLUE, alpha=.15, lw=0, label="95% range")
    ax.plot(n, mean, color=BLUE, lw=2, label="Simulation average")
    ax.axhline(exact, color=ORANGE, lw=2, label="Black-Scholes formula")
    ax.set_xscale("log"); ax.legend(frameon=False); save_chart(fig, "options_convergence")
    fig, ax = chart("The assumption that breaks: real volatility never sits still", "", "S&P 500 fund (SPY) volatility, last 21 days, yearly")
    ax.plot(days[21:], roll, color=BLUE, lw=1.3); ax.axhline(.2, color=ORANGE, lw=2)
    ax.annotate("Orange line: the 20% the textbook example assumes forever", (.3, .93), xycoords="axes fraction", color=MUTED)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); save_chart(fig, "options_volatility")


if __name__ == "__main__":
    main()
