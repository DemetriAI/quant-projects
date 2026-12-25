"""Shared: free daily prices from Yahoo (cached in data/, never committed), chart style, saving results."""
import json, pathlib, time, urllib.request
import numpy as np

ROOT = pathlib.Path(__file__).parent
START, END = "2010-01-01", "2026-12-24"   # END is exclusive: the last day used is 2026-12-23
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7"


def _fetch(ticker, start, end):
    path = ROOT / "data" / f"{ticker}_{start}_{end}.json"
    if not path.exists():
        lo, hi = (int(np.datetime64(d, "s").astype(int)) for d in (start, end))
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={lo}&period2={hi}&interval=1d&events=div%2Csplit"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40) as r:
            raw = json.load(r)["chart"]["result"][0]
        days = (np.array(raw["timestamp"]) // 86400).astype("datetime64[D]").astype(str).tolist()
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"day": days, "adj": raw["indicators"]["adjclose"][0]["adjclose"]}))
        time.sleep(0.5)
    d = json.loads(path.read_text())
    return {k: v for k, v in zip(d["day"], d["adj"]) if v is not None}


def load_prices(tickers, start=START, end=END):
    """Dividend- and split-adjusted closes on the days every ticker traded: (days, array[day, ticker])."""
    series = [_fetch(t, start, end) for t in tickers]
    days = sorted(set.intersection(*(set(s) for s in series)))
    return np.array(days, "datetime64[D]"), np.array([[s[d] for s in series] for d in days], float)


def save(name, result):
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def chart(title, xlabel, ylabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False); ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    return fig, ax


def save_chart(fig, name):
    (ROOT / "charts").mkdir(exist_ok=True)
    fig.savefig(ROOT / "charts" / f"{name}.png", dpi=130)
