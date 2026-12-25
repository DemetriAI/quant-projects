"""A simulated market maker (Avellaneda and Stoikov, 2008): lean your quotes against the inventory you hold."""
import numpy as np


def reservation_price(s, q, gamma, sigma, t_left):
    return s - q * gamma * sigma**2 * t_left


def total_spread(gamma, sigma, k, t_left):
    return gamma * sigma**2 * t_left + 2 / gamma * np.log1p(gamma / k)


def simulate(runs=1000, seed=0, lean=True, s0=100.0, T=1.0, sigma=2.0, dt=.005, gamma=.1, k=1.5, A=140.0, tick=0.0, adverse=0.0):
    """Random orders arrive at rate A*exp(-k*distance from mid). lean=False quotes the same average spread, centred on the mid.
    tick rounds quotes outward to the price grid. adverse is how far each unexpected fill moves the price against you for good (better-informed traders). Fills your own
    quotes made likely are not news, so only the surprise moves the price."""
    rng = np.random.default_rng(seed)
    s, q, cash, fills = np.full(runs, s0), np.zeros(runs), np.zeros(runs), np.zeros(runs, int)
    steps = round(T / dt)
    average_half = np.mean([total_spread(gamma, sigma, k, T - i * dt) for i in range(steps)]) / 2
    for i in range(steps):
        left = T - i * dt
        half = total_spread(gamma, sigma, k, left) / 2 if lean else average_half
        mid = reservation_price(s, q, gamma, sigma, left) if lean else s
        bid, ask = mid - half, mid + half
        if tick:
            bid, ask = np.floor(bid / tick + 1e-9) * tick, np.ceil(ask / tick - 1e-9) * tick
        p_buy, p_sell = (np.minimum(1, A * np.exp(-k * d) * dt) for d in (s - bid, ask - s))
        bought = rng.random(runs) < p_buy
        sold = rng.random(runs) < p_sell
        cash += sold * ask - bought * bid
        q += bought.astype(int) - sold.astype(int); fills += bought.astype(int) + sold
        s = s + sigma * np.sqrt(dt) * rng.choice([-1, 1], runs) + adverse * ((sold - p_sell) - (bought - p_buy))
    return {"pnl": cash + q * s, "q": q, "fills": fills}


def summary(r):
    return {"average_profit": round(float(r["pnl"].mean()), 2), "profit_sd": round(float(r["pnl"].std(ddof=1)), 2),
            "final_inventory_sd": round(float(r["q"].std(ddof=1)), 2), "losing_runs": round(float((r["pnl"] < 0).mean()), 4),
            "fills_per_run": round(float(r["fills"].mean()), 1)}


def main():
    from common import AQUA, BLUE, ORANGE, chart, save, save_chart
    n, hits = 10_000, np.round(np.arange(0, 1.01, .1), 2)
    lean, sym = simulate(n, 11), simulate(n, 11, lean=False)
    adv = {f"{a:g}": summary(simulate(n, 11, adverse=a)) for a in hits}
    adv_plain = {f"{a:g}": summary(simulate(n, 11, lean=False, adverse=a)) for a in hits}
    save("market_maker", {"runs": n, "leaning_quotes": summary(lean), "plain_quotes": summary(sym),
                          "leaning_with_price_grid_of_0.5": summary(simulate(n, 11, tick=.5)), "leaning_when_each_surprise_fill_moves_price_against_you_by": adv, "plain_when_each_surprise_fill_moves_price_against_you_by": adv_plain})
    fig, ax = chart("Leaning against inventory gives up a little profit for far less risk", "Profit per simulated day ($)", "Simulated days")
    bins = np.linspace(-60, 170, 116)
    ax.hist(sym["pnl"], bins, color=ORANGE, alpha=.55, label="Plain quotes around the price")
    ax.hist(lean["pnl"], bins, color=BLUE, alpha=.65, label="Quotes that lean against inventory")
    ax.legend(frameon=False); save_chart(fig, "market_maker_profit")
    fig, ax = chart("The catch: sharper traders cut the profit", "How far price moves against you after each surprise fill ($)", "Average profit per simulated day ($)")
    ax.axhline(0, color="#c2c2c2", lw=1); ax.plot(hits, [adv[f"{a:g}"]["average_profit"] for a in hits], "-o", color=BLUE, lw=2, ms=8, mec="white", mew=2, label="Quotes that lean against inventory")
    ax.plot(hits, [adv_plain[f"{a:g}"]["average_profit"] for a in hits], "-o", color=ORANGE, lw=2, ms=8, mec="white", mew=2, label="Plain quotes")
    ax.legend(frameon=False)
    save_chart(fig, "market_maker_catch")


if __name__ == "__main__":
    main()
