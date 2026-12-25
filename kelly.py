"""How much to bet with a known edge, and what happens when the edge is smaller than you think."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom


def kelly_fraction(p):
    """Even-money bets only."""
    return max(0.0, 2 * p - 1)


def growth_rate(f, p):
    """Expected log growth per even-money flip when betting fraction f of the bankroll."""
    return p * np.log1p(f) + (1 - p) * np.log1p(-f)


def zero_growth_fraction(p):
    if p <= 0.5:
        return 0.0
    return brentq(growth_rate, kelly_fraction(p) + 1e-9, 1 - 1e-9, args=(p,))


def growth_kept_when_edge_is_estimated(p, past_flips, scale=1.0):
    """Share of the best possible growth you keep if you guess p from `past_flips` results, then bet `scale` x Kelly on the guess. Exact, not simulated."""
    wins = np.arange(past_flips + 1)
    bet = np.clip(scale * (2 * wins / past_flips - 1), 0, .99)   # capped at 99%: an all-wins history would say bet everything
    return float(binom.pmf(wins, past_flips, p) @ growth_rate(bet, p) / growth_rate(kelly_fraction(p), p))


def simulate(f, p, flips=1000, paths=10_000, seed=0):
    rng = np.random.default_rng(seed)
    log_w = np.zeros(paths); peak = np.zeros(paths); dd = np.zeros(paths)
    for _ in range(flips):
        log_w += np.where(rng.random(paths) < p, np.log1p(f), np.log1p(-f))
        np.maximum(peak, log_w, out=peak); np.maximum(dd, peak - log_w, out=dd)
    return {"mean_growth": float(log_w.mean() / flips), "median_final": float(np.exp(np.median(log_w))),
            "chance_of_ending_down": float((log_w < 0).mean()), "median_max_drawdown": float(1 - np.exp(-np.median(dd)))}


def main():
    from common import BLUE, MUTED, ORANGE, chart, save, save_chart
    p, bets = 0.55, [0.05, 0.10, 0.20, 0.30]
    sims = {f"{f:.0%}": {k: float(f"{v:.4g}") for k, v in simulate(f, p, seed=7).items()} for f in bets}
    wrong = {f"true_{q:.0%}_bet_{f:.0%}": float(f"{growth_rate(f, q):.4g}") for q in (.55, .53, .52) for f in (.05, .10)}
    save("kelly", {"win_chance": p, "kelly_fraction": round(kelly_fraction(p), 4), "zero_growth_fraction": round(zero_growth_fraction(p), 4),
                   "half_kelly_share_of_max_growth": round(float(growth_rate(.05, p) / growth_rate(.10, p)), 4),
                   "flips": 1000, "bankrolls_simulated": 10_000, "start_1_dollar": sims, "growth_per_flip_if_edge_is_misjudged": wrong,
                   "share_of_best_growth_kept_when_edge_is_estimated": {str(n): {"full_kelly": round(growth_kept_when_edge_is_estimated(p, n), 2),
                       "half_kelly": round(growth_kept_when_edge_is_estimated(p, n, .5), 2)} for n in (50, 100, 200, 400, 1000)}})
    f = np.linspace(0, .3, 301)
    fig, ax = chart("A 55% coin: bet past about 20% and the growth is gone", "Share of bankroll bet each flip", "Long-run growth per flip")
    for q, c in ((.55, BLUE), (.52, ORANGE)):
        ax.plot(f, growth_rate(f, q), color=c, lw=2, label=f"Coin wins {q:.0%}")
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.plot([.1], [growth_rate(.1, p)], "o", color=BLUE, ms=9, mec="white", mew=2)
    ax.annotate("Kelly bet: 10%", (.1, growth_rate(.1, p)), (.092, growth_rate(.1, p) - .003), color=MUTED)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
    ax.legend(frameon=False); save_chart(fig, "kelly_growth")


if __name__ == "__main__":
    main()
