# Five classic quant projects, tested honestly

Textbook ideas from quantitative finance, built in Python and then pushed until they break. Each one ends with the catch, because the catch is the useful part.

Built by Demetri Panagiotou with Claude Code as the coding agent. Teaching code, not investment advice. No real money was traded.

| Project | Result | The catch, measured |
|---|---|---|
| [Pairs trading](pairs.py) | Five well-known pairs, 2011 to 2026: +0.9% a year after costs, Sharpe 0.31 | The 95% range for that Sharpe is -0.10 to 0.74, so it could be luck. 68% of trades hit the end of their window with the gap still open |
| [Option pricing](options.py) | Formula: $10.45. Average of 40 simulations of 100,000 paths: $10.44. The single run in the chart ends at $10.56, a 2.3 standard error miss, and is left in | S&P 500 volatility ran from 3% to 94% a year. The model assumes one number forever |
| [Kelly bet sizing](kelly.py) | A coin that wins 55%: bet 10%. At 20% the growth is gone | If the coin really wins 52%, that same 10% bet shrinks your bankroll. Half the Kelly bet keeps 75% of the growth |
| [Efficient frontier](frontier.py) | 10,000 random mixes of five stocks. None beats the curve | Picked on past data and held a year at a time, it did not beat a plain equal split: Sharpe 0.84 (0.46 with shorting) against 1.02. The gap is within luck, so the honest claim is "no better", not "worse" |
| [Market maker](market_maker.py) | Leaning quotes against inventory cut the swing in profit by half ($6.49 against $13.48) and cost 5% of the profit | If price moves $0.50 against you after each fill, a third of the profit goes |

## What was checked

- The market maker reproduces Table 1 of the 2008 paper: profit 65.0 (sd 6.6) printed, 64.8 (sd 6.5) here.
- The frontier solver matches an exact answer found a second way.
- The pairs test cannot see the future. One test changes every later price and confirms that earlier results do not move.
- The pairs trading rules were not tuned after seeing results.
- One trade is worked out by hand and compared day by day.

## Limits

- The pairs and the five stocks were picked in 2026, when all of them were known survivors. That flatters the results.
- Pairs costs are 5 basis points per dollar traded. Fees for borrowing shorted shares are left out. So is the cost of keeping the hedge in balance each day. Both would lower the result.
- The frontier test leaves out trading costs, and Sharpe ratios use a 0% cash rate.
- The Kelly and market maker projects are simulations. A real order book has queues and faster competitors.
- The 2006 pairs study matched stocks by how closely their prices tracked. This project uses a regression hedge ratio instead, so it is not a replication.

## Run it

```
pip install -r requirements.txt
python -m pytest
python options.py      # also: pairs.py, kelly.py, frontier.py, market_maker.py
```

Prices come from Yahoo Finance on the first run and are not included here. Results are saved in `results/`, charts in `charts/`.

![Pairs trading profit](charts/pairs_profit.png)
![Efficient frontier](charts/frontier.png)
![Kelly growth curve](charts/kelly_growth.png)
![Market maker profit](charts/market_maker_profit.png)
![S&P 500 volatility](charts/options_volatility.png)

## Sources

- Gatev, Goetzmann, Rouwenhorst (2006), Pairs Trading: Performance of a Relative-Value Arbitrage Rule, Review of Financial Studies 19(3)
- Black and Scholes (1973), The Pricing of Options and Corporate Liabilities, Journal of Political Economy 81(3)
- Kelly (1956), A New Interpretation of Information Rate, Bell System Technical Journal 35(4)
- Markowitz (1952), Portfolio Selection, Journal of Finance 7(1)
- Avellaneda and Stoikov (2008), High-frequency trading in a limit order book, Quantitative Finance 8(3)
