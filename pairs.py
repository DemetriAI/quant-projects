"""Pairs trading, walked forward: fit on 252 days, trade the next 126, never look ahead.

Rules: enter at 2 standard deviations, exit when the gap closes,
act one day after the signal, force-close at the end of each window, pay 5 basis points on every dollar
of each entry and exit. Not charged: borrow fees on shorted shares, and the small daily trades that keep the hedge in balance.
"""
import numpy as np

FORM, TRADE, ENTRY, EXIT, COST = 252, 126, 2.0, 0.0, 0.0005
PAIRS = [("KO", "PEP"), ("XOM", "CVX"), ("HD", "LOW"), ("V", "MA"), ("GS", "MS")]


def hedge_ratio(la, lb):
    """Regress log A on log B: (intercept, slope)."""
    slope = np.cov(la, lb)[0, 1] / lb.var(ddof=1)
    return la.mean() - slope * lb.mean(), slope


def adf_stat(x):
    """Dickey-Fuller t-statistic with one lag. Below about -3.34 counts as tied together at the 5% level (two-stock test)."""
    d = np.diff(x)
    X = np.column_stack([np.ones(len(d) - 1), x[1:-1], d[:-1]])
    beta, *_ = np.linalg.lstsq(X, d[1:], rcond=None)
    e = d[1:] - X @ beta
    return float(beta[1] / np.sqrt(e @ e / (len(e) - 3) * np.linalg.inv(X.T @ X)[1, 1]))


def positions(z, entry=ENTRY, exit_=EXIT):
    """+1 = buy A, short B. -1 = the reverse. Hold until the gap closes."""
    out, pos = np.zeros(len(z), int), 0
    for i, v in enumerate(z):
        if pos == 0:
            pos = -1 if v > entry else 1 if v < -entry else 0
        elif (pos == 1 and v >= -exit_) or (pos == -1 and v <= exit_):
            pos = 0
        out[i] = pos
    return out


def walk_forward(a, b, cost=COST, screen=False, FORM=FORM, TRADE=TRADE):
    """Daily return on $1 set aside (long plus short adds to $1 while a trade is open), and the list of trades."""
    la, lb = np.log(a), np.log(b)
    ra, rb = np.append(0, np.diff(a) / a[:-1]), np.append(0, np.diff(b) / b[:-1])
    ret, trades = np.zeros(len(a)), []
    for s in range(FORM, len(a), TRADE):
        e = min(s + TRADE, len(a)); form = slice(s - FORM, s)
        c, h = hedge_ratio(la[form], lb[form]); resid = la[form] - c - h * lb[form]
        if h <= 0 or (screen and adf_stat(resid) >= -3.34):
            continue
        z = (la[s:e] - c - h * lb[s:e]) / resid.std(ddof=1)
        # Signal at close t is traded at close t+1, so it first earns on day t+2. Flat by the last close.
        held = np.concatenate([[0], positions(z)[:-1]]); held[-1] = 0
        earn = np.concatenate([[0], held[:-1]]) * (ra[s:e] - h * rb[s:e]) / (1 + h)
        turn = np.abs(np.diff(np.concatenate([[0], held])))
        ret[s:e] = earn - cost * turn
        starts = np.flatnonzero((held != 0) & (np.concatenate([[0], held[:-1]]) != held))
        for i in starts:
            j = i + int(np.argmax(held[i:] != held[i]))
            forced = j == e - s - 1 and positions(z)[j - 1] == held[i]
            trades.append({"open": s + int(i), "close": s + j, "side": int(held[i]), "ret": float(earn[i + 1:j + 1].sum() - 2 * cost), "forced": bool(forced)})
    return {"ret": ret, "trades": trades}


def stats(ret, seed=0, block=21, draws=2000):
    """Yearly return, volatility, Sharpe, and a 95% range for the Sharpe from resampling 21-day blocks."""
    sharpe = lambda x: x.mean(-1) / x.std(-1, ddof=1) * np.sqrt(252)
    rng, n = np.random.default_rng(seed), len(ret); k = n // block
    boots = [sharpe(ret[(rng.integers(0, n - block + 1, k)[:, None] + np.arange(block)).ravel()]) for _ in range(draws)]
    lo, hi = np.percentile(boots, [2.5, 97.5]); curve = np.concatenate([[0], np.cumsum(ret)])
    return {"yearly_return": round(float(ret.mean() * 252), 4), "yearly_vol": round(float(ret.std(ddof=1) * np.sqrt(252)), 4),
            "sharpe": round(float(sharpe(ret)), 2), "sharpe_95_range": [round(float(lo), 2), round(float(hi), 2)],
            "worst_drop": round(float((np.maximum.accumulate(curve) - curve).max()), 4)}


def main():
    from common import BLUE, MUTED, ORANGE, chart, load_prices, save, save_chart
    days, px = load_prices([t for p in PAIRS for t in p])
    out, books = {"first_traded_day": str(days[FORM]), "last_day": str(days[-1]), "cost_per_dollar_traded": COST}, {}
    for name, kw in {"after_costs": {}, "before_costs": {"cost": 0}, "only_pairs_passing_tie_test": {"screen": True}}.items():
        runs = [walk_forward(px[:, 2 * i], px[:, 2 * i + 1], **kw) for i in range(len(PAIRS))]
        books[name] = np.mean([r["ret"][FORM:] for r in runs], axis=0)
        t = [x for r in runs for x in r["trades"]]
        out[name] = {**stats(books[name]), "trades": len(t), "won": round(float(np.mean([x["ret"] > 0 for x in t])), 3),
                     "gap_never_closed_in_window": round(float(np.mean([x["forced"] for x in t])), 3),
                     "average_trade_when_gap_closed": round(float(np.mean([x["ret"] for x in t if not x["forced"]])), 4),
                     "average_trade_when_it_did_not": round(float(np.mean([x["ret"] for x in t if x["forced"]])), 4)}
        if name == "after_costs":
            out["each_pair_after_costs"] = {"/".join(p): {**stats(r["ret"][FORM:]), "trades": len(r["trades"])} for p, r in zip(PAIRS, runs)}
            w = min(((x, i) for i, r in enumerate(runs) for x in r["trades"]), key=lambda v: v[0]["ret"])
            out["worst_trade"] = {"pair": "/".join(PAIRS[w[1]]), "opened": str(days[w[0]["open"]]), "closed": str(days[w[0]["close"]]), "return": round(w[0]["ret"], 4)}
    # Checks a specialist asks for: which stock is regressed on which, how much cost the edge can take, and when it worked.
    swapped = np.mean([walk_forward(px[:, 2 * i + 1], px[:, 2 * i])["ret"][FORM:] for i in range(len(PAIRS))], axis=0)
    out["after_costs_with_regression_swapped"] = stats(swapped)
    gross, net = books["before_costs"].mean(), books["after_costs"].mean()
    out["cost_that_erases_the_profit_basis_points"] = round(float(gross / (gross - net) * COST * 1e4), 1)
    year = days[FORM:].astype("datetime64[Y]").astype(int) + 1970
    out["sharpe_by_period"] = {f"{y}-{y + 3}": stats(books["after_costs"][(year >= y) & (year <= y + 3)])["sharpe"] for y in range(2011, 2027, 4)}
    save("pairs", out)
    fig, ax = chart("Five classic pairs, traded without looking ahead", "", "Total profit per $1 set aside")
    ax.axhline(0, color="#c2c2c2", lw=1)
    for k, c, l in (("before_costs", ORANGE, "Before trading costs"), ("after_costs", BLUE, "After trading costs")):
        ax.plot(days[FORM:], np.cumsum(books[k]), color=c, lw=2, label=l)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.legend(frameon=False); save_chart(fig, "pairs_profit")


if __name__ == "__main__":
    main()
