# Walkthrough for a specialist

One section per project: the method, how to run it, and the questions a specialist asks first. Answers use this code's own numbers from `results/`. "Not done here" means exactly that.

Built by Demetri Panagiotou with Claude Code as the coding agent, and reviewed by separate AI reviewers told to find faults. No finance professional has reviewed it yet. Corrections are welcome as GitHub issues.

## 1. Pairs trading: for a statistical arbitrage trader

**Method.** Fit log A on log B over 252 days. Trade the next 126 on the z-score of the gap: enter at 2, exit at 0, act one day after the signal, force-close at the end of the window. 5 basis points on each dollar traded. `python pairs.py`

- **Are the pairs cointegrated?** Mostly not detectably. Trading only the windows that pass a two-step cointegration test leaves 20 trades and a Sharpe of 0.13.
- **Why regress A on B and not B on A?** No good reason, and it matters. The reverse gives a Sharpe of 0.53 (0.15 to 0.98) against 0.31 (-0.10 to 0.74). Both are reported and the headline was not switched. A total least squares fit would remove the choice. Not done here.
- **Where does the money come from?** Trades whose gap closed averaged +3.5%. The 68% closed by the clock averaged -1.0%. There is no stop-loss. The worst trade was HD/LOW in 2012, -12.9%.
- **When did it work?** Sharpe by period: -0.16 (2011-14), 0.53 (2015-18), 0.91 (2019-22), -0.11 (2023-26).
- **Does it survive real costs?** Not shown. The profit is gone at about 27 basis points per dollar traded. Borrow fees, market impact and daily rebalancing are not charged.

## 2. Option pricing: for an options desk

**Method.** Black-Scholes in closed form, then a risk-neutral simulation of the same European call. Then sell the call at 20% volatility, delta-hedge daily, and let the stock move at 10%, 20% or 30%. `python options.py`

- **Why simulate something with a formula?** Only to check the simulator against a known answer. Simulation earns its place on path-dependent payoffs, which are not priced here.
- **Your chart misses by 2.3 standard errors. Is it biased?** There is no sign of it. The 40-run average is $10.4433 (standard error 0.0074) against $10.4506, and all 40 of the 95% ranges hold the formula price.
- **What does a wrong volatility cost?** Hedging daily at 20%, the seller makes $3.66 on average if the truth is 10%, breaks even at 20%, and loses $3.79 at 30%.
- **Is the problem changing volatility or fat tails?** Both. SPY had 21 days beyond 5 standard deviations since 2005. A normal distribution expects about 0.003.
- **Where is the smile?** Not done here. The implied volatility solver is tested only by recovering a volatility that was put in. It never sees a market quote.

## 3. Kelly bet sizing: for a risk manager

**Method.** Expected log growth of a repeated even-money bet, 10,000 simulated bankrolls over 1,000 flips, and an exact sum for the case where the edge is estimated from past flips. `python kelly.py`

- **What does full Kelly feel like?** The median bankroll grew from $1 to $150, with a median worst drop of 89% on the way. Half Kelly reached $43 with a 61% drop.
- **You never know the edge. What then?** Estimated from 100 past flips, full Kelly keeps 23% of the best growth and half Kelly keeps 60%. From 50 flips, full Kelly shrinks the typical bankroll. Full Kelly pulls ahead by 400 flips.
- **Why does half Kelly keep 75%?** Near its peak, growth is roughly a parabola, so half the bet keeps about three quarters. Exact figure: 74.9%.
- **Is zero growth at exactly twice Kelly?** No. That is a small-edge approximation. Here it is 19.87%.
- **How does this apply to a portfolio?** Not done here. Correlated positions need a covariance matrix, and fat tails argue for betting less.

## 4. Efficient frontier: for a portfolio manager

**Method.** Long-only minimum variance at each return target, solved numerically and checked against an exact answer. Then a yearly walk-forward test: estimate on the past 756 days, hold for the next 252. `python frontier.py`

- **Why did optimizing not help?** Risk, not return. Both earned about 16.3% a year, but at 19.4% volatility against 15.9% for the equal split.
- **Is the gap significant?** No. The 95% range for the equal split's Sharpe lead is -0.15 to 0.53.
- **Is it the return guesses or the covariance?** Dropping the return guesses and holding the lowest-risk mix gave a Sharpe of 0.87, close to the optimizer's 0.84. With five stocks and one history, this test cannot settle it.
- **How fragile are the weights?** JPM's average return is known only to about 6.6 points either way. One such step down takes it to 0% of the mix, one step up to 29%.
- **Are these stocks cherry-picked?** Yes. All five are known survivors chosen in 2026, so the Sharpe ratios themselves mean little. Shrinkage, Black-Litterman and trading costs are not done here.

## 5. Market making: for a market maker

**Method.** Avellaneda and Stoikov (2008), equations 29 and 30: quote around a reservation price that moves against inventory. The paper's own parameters. `python market_maker.py`

- **Does it match the paper?** Table 1, leaning: 65.0 (sd 6.6) printed, 64.8 (6.5) here. Plain: 68.4 (12.7) printed, 68.3 (13.5) here. The tests also check Tables 2 and 3.
- **What about informed traders?** Each surprise fill can move the price against you for good. At $0.50 the leaning maker's profit falls from $64.81 to $29.51. At $1.00 it is -$5.79. Plain quotes earn slightly more on average but with a swing of $27 against $8 at $0.50.
- **Almost no losing days. Is that realistic?** No. In the base case there are no fees, queue, latency, competitors or informed flow. The profit is spread capture on about 97 fills.
- **Is this the optimal strategy?** It is the paper's closed-form approximation. The full equation is not solved and there is no hard inventory limit.
- **Would it make money live?** Not shown. The parameters are the paper's illustrations, not fitted to any market.
