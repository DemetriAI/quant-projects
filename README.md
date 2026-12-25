# Five classic quant projects, tested honestly

Textbook ideas from quantitative finance, built in Python and then pushed until they break. Each one ends with the catch, because the catch is the useful part.

Built by Demetri Panagiotou with Claude Code as the coding agent. Teaching code, not investment advice. No real money was traded.

| Project | Result | The catch, measured |
|---|---|---|
| [Pairs trading](pairs.py) | Five well-known pairs, 2011 to 2026: +0.9% a year after costs, Sharpe 0.31, 95% range -0.10 to 0.74 | The answer depends on a choice nobody can defend. Regress the second stock on the first instead and it is +1.9%, Sharpe 0.53, range 0.15 to 0.98. An edge that moves that much is not proven. 68% of trades hit the end of their window with the gap still open |
| [Option pricing](options.py) | Formula: $10.45. Average of 40 simulations of 100,000 paths: $10.44. The single run in the chart ends at $10.56, a 2.3 standard error miss, and is left in | The formula assumes one constant volatility. Measured over 21-day windows, the S&P 500 fund ran from 3% to 94%, annualized. Sell the option at 20%, hedge daily, and if the truth is 30% you lose $3.79 on average |
| [Kelly bet sizing](kelly.py) | A coin that wins 55%: bet 10%. At 20% the long-run growth is gone | Even the right bet hurts: the typical worst drop over 1,000 flips was 89%, or 61% at half Kelly. Guess the edge from only 100 past flips and full Kelly keeps 23% of the best growth, half Kelly 60% |
| [Efficient frontier](frontier.py) | The lowest-risk mix of five stocks at every level of return. As the math requires, none of 10,000 random mixes beats it | Picked on past data and held a year at a time, there is no evidence it beat a plain equal split: Sharpe 0.84 (0.46 with shorting) against 1.02, a gap within luck. Move one return guess by its own margin of error and that stock goes from 0% to 29% of the mix |
| [Market maker](market_maker.py) | Leaning quotes against inventory cut the swing in profit by half ($6.49 against $13.48) and cost 5% of the profit | If each surprise fill moves the price $0.50 against you, more than half of the profit goes. At $1.00 it loses money |

An expert's questions, with answers, are in [WALKTHROUGH.md](WALKTHROUGH.md).

## What was checked

- The market maker reproduces the 2008 paper. Table 1, leaning quotes: profit 65.0 (sd 6.6) printed, 64.8 (sd 6.5) here. Plain quotes: 68.4 (sd 12.7) printed, 68.3 (sd 13.5) here. Tables 2 and 3 are checked in the tests.
- The frontier solver matches an exact answer found a second way.
- The pairs trading code uses only past prices. (The choice of pairs did not: see Limits.) One test changes every later price and confirms that earlier results do not move.
- The headline pairs rule was not swapped for the better-looking one. Both are reported.
- One trade is worked out by hand and compared day by day.

## Limits

- Options: European exercise, no dividends, a constant interest rate, and no market option prices, so there is no volatility smile here.
- Kelly: one repeated even-money bet with independent flips. Real positions overlap and have fat tails.
- The pairs and the five stocks were picked in 2026, when all of them were known survivors. That flatters the results.
- Pairs costs are 5 basis points per dollar traded. Fees for borrowing shorted shares are left out. So is the cost of keeping the hedge in balance each day. Both would lower the result. About 27 basis points per dollar traded would erase the profit.
- The frontier test leaves out trading costs, and Sharpe ratios use a 0% cash rate. At 2% the order is the same (0.74 against 0.89).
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
