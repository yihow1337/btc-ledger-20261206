# Strategy

**One minimal round trip on a quiet bar, then flat.**

The bot waits for an ETH bar whose recent volatility sits in the quietest quarter
of what it has seen, buys 20% of holdings, sells the whole position on ETH's very
next line, and holds for the rest of the window.

That is the entire decision rule. The rest of this file is why it is the right
one, because "trade almost nothing" is a conclusion and not a cop-out: it falls
out of the scoring formula and four measurements.

## The decision rule, precisely

| | |
|---|---|
| Pair | ETH, fixed; the quietest pair quoted if the window carries no ETH at all |
| Earliest entry | step 8, once 12 volatility readings exist |
| Entry trigger | the pair's mean squared return over the last 8 returns is at or below the 25th percentile of every reading taken so far |
| Relaxation | that percentile widens with each step from step 32, reaching 100% — any bar at all — by step 160, so one filled trade is certain without the bot needing to know how long the window is |
| Order | `{"action":"buy","pct":20}` — the smallest the rules accept |
| Exit | `{"action":"sell","pct":100}` on that pair's next line (100% always clears the whole position, whatever it has shrunk to) |
| Afterwards | `{"action":"hold"}` on every remaining line, forever |
| Retries | the bot mirrors the grader's books exactly, so it knows whether a fill happened; a buy written off for `no_candle` is re-issued, and after two misses the pair is abandoned for one the window is still quoting at consecutive steps |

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
| ratchet: hold only while above water and making highs | 0.99706 | 0.99735 | 0.99756 | 0.99550 | 0.99733 |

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

**Nor does holding only the winners.** The ratchet looks like it should beat the
formula: keep the position only while it is above the fill and still making
highs, so the drawdown never leaves the entry fee's floor, and let the upside
run. It does lift the chance of finishing above 1 BTC from 0.6% to 3.3%, and it
still loses — mean 0.99733, median 0.99724 against 0.99760 and 0.99760. The
reason is the peak in the denominator: as soon as equity passes 1 BTC the peak
follows it up, so the one bar the trailing exit gives back at the end is a
drawdown measured from that *new* peak rather than from 1. There is no exposure
the formula lets you have for free.

**Bigger orders scale the damage linearly.** `pct=100` instead of `pct=20`
multiplies both the fee and the exposure by five: practice median 0.98847 against
0.99769.

**Trailing-volatility entry filters are noise.** Picking the bar by the quartile
of 8-bar realised volatility, or by the quietest high-low range, moved the mean
by ±0.0002 with the sign flipping between regimes — a one-bar volatility estimate
is too noisy for the selection to beat the noise it adds. Dropped.

## Measuring the entry rule honestly

Score simulation is a blunt instrument for this: the entry rule moves the score
by about 1e-4 and the score's own spread is 1e-3, so a thousand windows barely
resolve it. The sharper test is to look straight at the quantity the rule is
supposed to move — the size of the move the trade actually earns — where every
bar of the window is a sample. `python3 tools/research.py predict` does that.

It needs one thing right. A decision taken on bar *k* buys at `open(k+1)` and
sells at `open(k+2)`, so the return it earns is `open(k+2)/open(k+1)`. The first
version of that test measured `open(k+1)/open(k)`, which — because the open lands
within 0.024% of the close before it — *is* the bar being conditioned on, not a
forecast of it. It reported a down bar predicting the next move with t = −18,
which is not a signal but a restatement of "the bar went down". Both candidate
levers had to be re-measured against the correct forward return, and both changed
verdict.

**Ranking the pairs is worse than fixing ETH.** Against the correct forward
return, always taking ETH realises a mean absolute move of 0.212%; taking the
lowest of the three on an 8-to-48-bar volatility estimate realises 0.229%, in
every configuration tried. The estimate has some skill — it names the calmest of
the three 38% of the time against 33% for a coin — but not enough: it switches
into RAY often enough that RAY's 0.350% swamps the gain, and a switching rule
only matches plain ETH once the bar for switching is so high that it never
switches. So the pair is fixed. ETH being the calmest of ETH, SOL and RAY against
BTC is a standing fact about the three assets, not something read off three days.

**Buying a dip is worth nothing.** Pooled over the three pairs, bars that closed
down *and* low in their range go on to earn +3.17 bp against +2.96 bp for all
bars — a difference of 0.2 bp, with the sign reversed on RAY (−1.31 bp against
+3.25 bp). The lag-1 autocorrelation is real but, as the arithmetic above
predicts, far too small to matter. Dropped.

## What was kept: wait for a quiet bar

This is the one entry effect in the data big enough to see. Log trailing
volatility on this window is an AR(1) with **phi = 0.948** and a shock standard
deviation of 0.165, so volatility clusters hard and persistently. Measured
forward, on ETH:

| trailing volatility of the entry bar | mean absolute move the trade then earns |
|---|---|
| quietest quartile | 0.146% |
| all bars | 0.212% |
| noisiest quartile | 0.392% |

Waiting for a bar in the quietest quartile therefore cuts the exposure actually
taken by about 30%. And waiting is free: equity is exactly 1 BTC until the first
fill, so a bar passed over costs neither fee nor drawdown.

What it buys is a *tighter* score, not a higher one, and the reason is worth
stating because it is easy to get backwards. Under water the score is `F x (1-D)`
with `D = 1-F`, i.e. `F^2`, which is convex — so variance in the exposure
slightly *helps* the mean. Cutting the exposure does not raise the expected
score (measured: +0.000015) but it does pull in both tails: the score's standard
deviation falls from 0.001154 to 0.001047 and the 5th percentile rises from
0.995681 to 0.995877. Since the brief ranks on what is actually scored and the
sensible target is a high median and a high low percentile, that is the trade
worth making — but it is a variance trade, not an edge, and is reported as one.

Earlier sweeps had called this filter noise, wrongly: two thirds of that pool was
constant-volatility walks, in which no entry-timing rule *can* help and the
filter only adds selection noise. The stochastic-volatility walks in
`tools/research.py volfilter` are calibrated to the phi and shock above, and the
block resamples use 48-step blocks so that clustering survives resampling.

The threshold does not sit still. A fixed one would need the bot to know how long
the window is, which it is never told, and an entry that never happens is the
worst outcome in the rules — no filled trade ranks below every entry that traded.
So the percentile starts at 25% and widens with each step from step 32, admitting
any bar at all by step 160. Over 1344 test windows the shipped program failed to
trade in none.

## Results

The kit's own grader, run on the practice window
(`node cli/makefun.mjs grade-local --kit . --bot <repo> --driver process`):

```
score 997771285889 pBTC   final BTC 998885021356 pBTC   drawdown 1114 ppm
2 trades (ETH 2, SOL 0, RAY 0), 0 of 864 decisions rejected, bar met
```

`tools/sim.py` reproduces that to the pBTC, which is what makes the figures below
meaningful. The shipped `main.py` itself, over 1344 windows
(`python3 tools/research.py ship`):

| family | n | min | p05 | p10 | median | mean | p90 |
|---|---|---|---|---|---|---|---|
| stochastic vol | 200 | 0.992630 | 0.995496 | 0.996194 | 0.997552 | 0.997570 | 0.999004 |
| stochastic vol, t(4) | 200 | 0.993573 | 0.995969 | 0.996428 | 0.997566 | 0.997526 | 0.998714 |
| stochastic vol, bullish | 200 | 0.993720 | 0.995347 | 0.996026 | 0.997645 | 0.997622 | 0.999079 |
| stochastic vol, bearish | 200 | 0.990720 | 0.995370 | 0.995994 | 0.997444 | 0.997494 | 0.998895 |
| block resample, 48 | 200 | 0.993406 | 0.996175 | 0.996757 | 0.997450 | 0.997485 | 0.998409 |
| block resample, 12 | 200 | 0.995392 | 0.996251 | 0.996566 | 0.997492 | 0.997540 | 0.998592 |
| practice window, rotated | 144 | 0.993530 | 0.995877 | 0.996301 | 0.997576 | 0.997622 | 0.998962 |
| **all** | **1344** | **0.990720** | **0.995877** | **0.996301** | **0.997550** | **0.997548** | **0.998854** |

Standard deviation 0.001047, and **no window out of 1344 failed to trade**. The
mean spans 0.000128 from the bearish family to the bullish one, which is the
point: there is no view in here to be wrong about.

The remaining spread is irreducible. It is one 15-minute bar's move on a fifth of
the book, which is the smallest risk the "at least one filled trade" rule can be
satisfied with, and the floor on the cost is 0.3% of 20% paid twice.

## Operational guarantees

* **At least one filled trade.** The entry threshold relaxes to "any bar" by step
  160 of 288, the bot's internal ledger tells it whether the fill happened, and a
  rejected buy is re-issued — including by abandoning a pair after two misses for
  one quoted at consecutive steps. The self-test drives windows with the chosen
  pair missing at the fill step, missing for 60 steps, missing on alternate steps,
  missing entirely, and with every asset gone for 60 steps; all still land a
  filled trade, as do windows cut to 21, 25, 32, 50 and 60 steps.
* **Determinism.** No randomness, no clock, no environment. Every comparison that
  decides anything is integer arithmetic, so no floating-point result can differ
  between runs, and the pair-avoidance list is a list rather than a set because
  iterating a set of strings follows a per-process randomised hash.
  `tools/selftest.py` checks that two runs answer all 864 lines identically.
* **A step count that cannot be derailed.** The deadline is counted in steps, and
  the count is driven by the gap between candle closes so that a stretch of
  missing candles still advances it — but it only ever moves forward, and by at
  most 32 at a time, so a `t` that repeats, runs backwards or sits off the
  15-minute grid cannot unwind it.
* **Never crashes.** Every line is handled inside a `try`, and an unparseable
  line, an absent key, a non-numeric or non-positive price, a 5000-character
  asset name, an unknown asset or a 400-digit price all answer
  `{"action":"hold"}`.
* **Fast.** 864 lines answered in 0.04 s over a pipe — 0.013% of the 300 s wall
  budget — and the program exits as soon as stdin closes.
