# Strategy

**One minimal round trip in the quietest pair, then flat.**

The bot watches for about four and a half hours, picks whichever of ETH, SOL and
RAY has been least volatile against BTC, waits for that pair to close down on a
step and low inside its own range, buys 20% of holdings, sells the whole position
on that pair's very next line, and holds for the rest of the window.

That is the entire decision rule. The rest of this file is why it is the right
one, because "trade almost nothing" is a conclusion, not a cop-out: it comes out
of the scoring formula and three measurements.

## The decision rule, precisely

| | |
|---|---|
| Pair | the one with the lowest sum of squared 15-minute returns over the last 16 returns, computed in integers; ties broken by name |
| Earliest entry | step 18 (4.5 h into a 288-step window) — enough history to rank the three pairs |
| Entry trigger | the pair's close is below its previous close **and** sits in the lower half of `[low, high]` |
| Deadline | step 48: buy regardless, so one filled trade is never in doubt |
| Order | `{"action":"buy","pct":20}` — the smallest the rules accept |
| Exit | `{"action":"sell","pct":100}` on that pair's next line (100% always clears the whole position, whatever it has shrunk to) |
| Afterwards | `{"action":"hold"}` on every remaining line, forever |
| Retries | the bot mirrors the grader's books exactly, so it knows whether a fill happened; a buy written off for `no_candle` is re-issued, and after two misses it takes whichever pair the window is still quoting |

On the practice window that is 2 orders out of 864 lines.

## Why trading more cannot pay

**The score punishes losses twice.** `score = F x (1 - D)`. Starting equity is
exactly 1 BTC and equity stays exactly there until the first fill, so the running
peak is 1 and `D >= 1 - F` whenever `F < 1`. A policy that ends below water
scores about `F^2`: a loss hits the final balance *and* deepens the drawdown,
while a gain only lifts the final balance. Expected score is therefore
*concave* in exposure — every bar of risk taken without an edge behind it costs
score in expectation, not merely variance.

**The toll is 0.6% a round trip, and a bar is worth 0.31%.** Measured on the
practice window (`python3 tools/sim.py stats`), BTC-quoted 15-minute
close-to-close returns have standard deviations of 0.307% (ETH), 0.366% (SOL) and
0.456% (RAY). A round trip pays 0.3% on the way in and 0.3% on the way out. So a
one-bar trade needs a predicted move of about **two standard deviations** before
it breaks even.

**The only signal in the data is about twenty times too small.** Lag-1
autocorrelation of those returns is −0.128 (ETH), −0.162 (SOL) and +0.078 (RAY).
A contrarian trade on a signal of strength `rho` earns `rho x E|r|`, which for
ETH is `0.128 x 0.307% x sqrt(2/pi) = 0.031%` a bar against a 0.6% toll. To clear
the toll the triggering bar would have to have moved `0.6% / 0.128 = 4.7%`, which
is a fifteen-sigma 15-minute bar. It does not happen. Holding longer does not
help either: the signal is at lag 1 and decays, while the toll is fixed.

**Fills land on the close you just read.** `open(t+1) / close(t)` has a standard
deviation of only 0.024%, because the recorders sample the pools every 2–10
seconds and a candle's close and the next candle's open are seconds apart. This
is the one piece of good news — the entry trigger can act on a price it has
actually seen — but it also means there is no stale-quote gap to harvest.

So the mandatory trade is a cost to be minimised, not an opportunity. Its floor
is 0.3% of 20% twice, i.e. **0.12% of equity**, plus one bar of 20% exposure.
Expected score ≈ 0.9976. Nothing in the rules allows less: the minimum order is
20% of holdings, the shortest possible hold is one bar (a buy fills at the next
open, and a sell decided on the fill bar fills at the one after), and declining
to exit does not save the fee — the end-of-window sale charges the same 0.3%
while adding the whole remaining window's exposure.

## What was tried and rejected

Every candidate was scored by `tools/research.py` on the exact-integer replica in
`tools/sim.py`, over six families of windows: block resamples of the practice
shapes **with the window's own trend divided out**, parametric AR(1) walks that
are deliberately flat, bullish (+3 bp a step) and bearish (−3 bp a step),
Student-t walks for fat tails, and rotations of the real practice window. Scores
are read as medians and low percentiles, never as a single practice number.

`python3 tools/research.py dist`, mean score by regime:

| policy | bear | flat | bull | all, p05 | all, mean |
|---|---|---|---|---|---|
| minimal round trip | 0.99740 | 0.99761 | 0.99774 | 0.99568 | 0.99760 |
| hold the buy to a +62 bp target, no stop | 0.98114 | 0.99425 | 0.99818 | 0.95879 | 0.99259 |
| +62 bp target, −40 bp stop, hold ≤ 12 | 0.99653 | 0.99735 | 0.99753 | 0.99434 | 0.99707 |
| +100 bp target, −50 bp stop, hold ≤ 48 | 0.99600 | 0.99689 | 0.99717 | 0.99359 | 0.99660 |

**The patient exit is a drift bet in disguise.** Waiting for the position to
recover has a median of 0.99923 across rotations of the practice window — better
than anything else tried — and that number is worthless: alts rose about 9%
against BTC during those three days. With the trend divided out it loses, and in
a bearish window it is a disaster: mean 0.9811, median 0.9961, 5th percentile
0.9422. This was the one real trap in the problem, and it is why every figure
above is quoted against a drift-free pool.

**Stops do not rescue it.** A stop bounds the loss but caps nothing on the way
up, and the median falls below the unstopped round trip in every regime. The
asymmetry in `F x (1 - D)` cannot be hedged away by exit rules.

**Bigger orders scale the damage linearly.** `pct=100` instead of `pct=20`
multiplies both the fee and the exposure by five: practice median 0.98847 against
0.99769.

**Trailing-volatility entry filters are noise.** Picking the bar by the quartile
of 8-bar realised volatility, or by the quietest high-low range, moved the mean
by ±0.0002 with the sign flipping between regimes — a one-bar volatility estimate
is too noisy for the selection to beat the noise it adds. Dropped.

## What was kept, and how much it is worth

Two things survived, both of which cost nothing — while the bot is waiting its
equity is exactly 1 BTC, so a filter that delays entry risks nothing at all.

**Pick the quietest pair.** The whole spread of the score is one bar's return on
a 20% position, so a quieter pair is a tighter score. Fixing RAY gives a standard
deviation of 0.00130 and a 5th percentile of 0.99540; ranking the three pairs on
realised volatility and taking the lowest gives 0.00112 and 0.99578. It almost
always picks ETH on this data, but it is adaptive on purpose: the final window
need not agree about which pair is calmest.

**Buy a dip.** Requiring the entry bar to close down *and* in the lower half of
its range is worth +0.00007 of mean score, and is the only variant tested that
came out positive in **all six** window families (bear +0.000002, block +0.000213,
bull +0.000025, flat +0.000015, real +0.000050, t4 +0.000088). It is a small
effect and it is honestly reported as small — about a sixteenth of the score's
own standard deviation. It is kept because the mechanism is the measured negative
lag-1 autocorrelation, because two independent proxies for it (the sign of the
last return, and where the close sits in the bar) agree, and because declining a
free option is not a virtue. It delays entry by at most 11 steps in testing,
against a deadline of 48.

## Results

```
practice window                 score 0.997738   final 0.998868   drawdown 1131 ppm   2 trades
block resample, as recorded     p10 0.996337  p25 0.997032  median 0.997859  mean 0.997736
block resample, trend removed   p10 0.996251  p25 0.996932  median 0.997733  mean 0.997657
96-step sub-windows (n=16)      min 0.995770  p10 0.997395  median 0.997894  max 0.998995
```

The spread is irreducible: it is one 15-minute bar's move on a fifth of the book,
which is the smallest risk the "at least one filled trade" rule can be satisfied
with.

## Operational guarantees

* **At least one filled trade.** The buy goes in at step 18 of 288 with 270 steps
  of room, the bot's internal ledger tells it whether the fill happened, and a
  rejected buy is re-issued — including by switching pairs after two misses. The
  self-test drives windows with the chosen pair missing at the fill step, missing
  for 60 steps, missing on alternate steps, missing entirely, and with every
  asset gone for 60 steps; all still land a filled trade.
* **Determinism.** No randomness, no clock, no environment. The volatility
  ranking is integer arithmetic, so no floating-point comparison can decide
  anything. `tools/selftest.py` checks that two runs answer all 864 lines
  identically.
* **Never crashes.** Every line is handled inside a `try`, and an unparseable
  line, an absent key, a non-numeric or non-positive price, a 5000-character
  asset name, an unknown asset or a 400-digit price all answer
  `{"action":"hold"}`.
* **Fast.** 864 lines answered in 0.04 s over a pipe — 0.013% of the 300 s wall
  budget — and the program exits as soon as stdin closes.
