#!/usr/bin/env python3
"""BTC Ledger entry: one minimal round trip on a quiet bar, then flat.

The protocol (agent-fun/btc-ledger/v1): one BTC-quoted 15-minute candle per line
on stdin, exactly one decision per line on stdout, until end of input.

Why this bot barely trades, in one paragraph. The score is F x (1 - D): the BTC
it finishes with times one minus the worst drawdown of its equity curve. A loss
is therefore counted twice -- F falls and D deepens -- while a gain is counted
once, so every bar of exposure carries a negative expected score unless it is
paid for by a real edge. A round trip costs 0.6% of the notional traded, and one
15-minute move in these pairs is about 0.31%; the strongest signal in the data,
a lag-1 mean reversion of about -0.13, is worth roughly 0.03% a bar. That is
about twenty times too small to pay the toll. The rules do require at least one
filled trade of the bot's own, though, so the whole problem is to buy that trade
as cheaply as possible: the smallest order the rules allow (20% of holdings),
held for the shortest time the rules allow (one bar: a buy fills at the next
open, and the sell decided on the fill bar fills at the one after), in ETH, the
calmest of the three pairs, on a bar whose recent volatility is in the quietest
quarter of what the window has shown -- volatility clusters, so a quiet bar is
about 30% less exposure for nothing. Everything after that is a hold, and the
waiting itself is free: equity is exactly 1 BTC, with no drawdown, until the
first fill. See STRATEGY.md for the measurements.

Deterministic by construction: no randomness, no clock, no floating point in any
branch, and the decision for a line depends only on the lines before it.
"""

from __future__ import annotations

import json
import sys

# --------------------------------------------------------------------------- #
# the market's constants, as the rules fix them
# --------------------------------------------------------------------------- #

PBTC = 10 ** 12          # 1 BTC in pBTC, and the quantity scale
START_PBTC = PBTC        # the bot starts with 1 BTC of paper money
FEE_BPS = 30             # 0.3% on every trade
BPS = 10_000
STEP_MS = 15 * 60_000    # one 15-minute step

HOLD = '{"action":"hold"}'
BUY = '{"action":"buy","pct":%d}'
SELL = '{"action":"sell","pct":100}'   # 100% always clears the whole position

# --------------------------------------------------------------------------- #
# the policy's constants, chosen in tools/research.py
# --------------------------------------------------------------------------- #

ENTRY_PCT = 20           # the smallest order the rules accept
PREFERRED = "ETH"        # structurally the calmest of the three against BTC
VOL_RETURNS = 8          # returns in one volatility reading (2 hours)
FIRST_STEP = 8           # the first step a reading can be taken at
MIN_READINGS = 12        # readings needed before the quiet-bar test can pass
READINGS_CAP = 192       # readings kept; the window is 288 steps
QUIET_PCT = 25           # strict end of the test: the quietest quarter of bars
RELAX_FROM = 32          # the test starts widening here
DEADLINE_STEP = 160      # by here it admits any bar, so one trade is certain
MAX_ATTEMPTS = 2         # written-off buys before giving up on a pair
MAX_STEP_JUMP = 32       # most steps one line's close may advance the count
LINES_PER_STEP = 4       # the backstop clock: a step sends at most 3 lines
MIN_RETURNS = 4          # rank on fewer returns rather than miss the trade
RET_SCALE = 10 ** 9      # a return as an integer, so nothing here needs a float


def after_fee(x: int) -> int:
    return x * (BPS - FEE_BPS) // BPS


class Ledger:
    """An exact mirror of the grader's own books, so the bot never guesses.

    The bot is told nothing about its balances: it sees candle lines and nothing
    else. But the market is deterministic and fully specified, so the bot can
    keep the same integers the grader keeps. One order is outstanding at a time,
    and it is always for the asset whose line the bot is watching, so a fill can
    be applied the moment that line arrives -- which is exactly when the grader
    applied it, before the line was sent.
    """

    def __init__(self) -> None:
        self.btc = START_PBTC
        self.qty: dict[str, int] = {}
        self.latest: dict[str, int] = {}
        # the one order waiting to fill: (asset, side, amount, due_step)
        self.order: tuple[str, str, int, int] | None = None
        self.trades = 0
        self.last_reject: str | None = None

    def position(self, asset: str) -> int:
        return self.qty.get(asset, 0)

    def equity(self) -> int:
        e = self.btc
        for asset, q in self.qty.items():
            if q > 0:
                price = self.latest.get(asset)
                if price:
                    e += q * price // PBTC
        return e

    def settle(self, asset: str, step: int, open_price: int) -> None:
        """Apply or write off the outstanding order, given this line's step and open."""
        order = self.order
        if order is None:
            return
        o_asset, side, amount, due = order
        if step > due:
            # the asset had no candle at the step the order was due: rejected
            self.order = None
            self.last_reject = "no_candle"
            return
        if step < due or o_asset != asset:
            return
        self.order = None
        if side == "buy":
            q = after_fee(amount) * PBTC // open_price
            if q == 0:
                self.last_reject = "zero_qty"
                return
            self.btc -= amount
            self.qty[asset] = self.qty.get(asset, 0) + q
        else:
            self.btc += after_fee(amount * open_price // PBTC)
            self.qty[asset] = self.qty.get(asset, 0) - amount
        self.trades += 1
        self.last_reject = None

    def place_buy(self, asset: str, step: int, pct: int) -> str | None:
        """Record a buy of `pct` of holdings and give back the line to write."""
        if self.order is not None:
            return None
        spend = self.equity() * pct // 100
        if spend <= 0 or spend > self.btc:
            return None
        self.order = (asset, "buy", spend, step + 1)
        return BUY % pct

    def place_sell(self, asset: str, step: int) -> str | None:
        """Record a sell of the whole position in `asset`."""
        if self.order is not None:
            return None
        held = self.qty.get(asset, 0)
        if held <= 0:
            return None
        self.order = (asset, "sell", held, step + 1)
        return SELL


class Strategy:
    """Wait for a quiet bar, buy once, sell on the next line, then hold."""

    def __init__(self) -> None:
        self.book = Ledger()
        self.last_t: int | None = None
        self.step = 0
        self.lines = 0
        self.closes: dict[str, list[int]] = {}
        self.readings: list[int] = []
        self.target: str | None = None
        self.phase = "wait"        # wait -> ordered -> holding -> exiting -> done
        self.attempts = 0
        # a list, never a set: iterating a set of strings is ordered by a hash
        # that is randomised per process, and the two graded runs must agree
        self.avoid: list[str] = []
        # the step each asset was last quoted at, and the one before that: a pair
        # quoted at two steps running is the best evidence available that it will
        # be quoted at the next one, which is where an order has to fill
        self.seen: dict[str, int] = {}
        self.seen_before: dict[str, int] = {}

    # -- housekeeping -------------------------------------------------------- #

    def _step_of(self, t: int) -> int:
        """A step index that only ever moves forward.

        It is taken from the gap between this line's close and the last one's, so
        a step whose candles are all missing still advances it -- the deadline is
        counted in steps, and a quiet stretch of missing data must not stop the
        clock. But it only ever moves forward, and by at most MAX_STEP_JUMP at a
        time, so a t that repeats, runs backwards, sits off the 15-minute grid or
        is simply nonsense cannot unwind or run away with the count.

        A second, independent clock runs underneath it: the lines seen, divided
        by LINES_PER_STEP. A step sends at most one line per asset and there are
        three, so that can only ever under-count -- but it cannot be stopped by
        anything in the data. Since the deadline is what guarantees a filled
        trade, and an entry with no filled trade ranks below every entry that
        traded, that guarantee should not rest on the closes being well formed.
        """
        self.lines += 1
        last = self.last_t
        self.last_t = t
        if last is None:
            k = 0
        elif t == last:
            k = self.step
        else:
            gap = (t - last) // STEP_MS if t > last else 0
            k = self.step + min(MAX_STEP_JUMP, gap if gap >= 1 else 1)
        return max(k, self.step, self.lines // LINES_PER_STEP)

    def _vol(self, asset: str) -> int | None:
        """Mean squared return over the recent window, as an exact integer.

        Lower is quieter. Integer throughout, so no floating-point comparison
        decides anything and two runs can never disagree.
        """
        hist = self.closes.get(asset)
        if hist is None or len(hist) < MIN_RETURNS + 1:
            return None
        window = hist[-(VOL_RETURNS + 1):]
        total = 0
        for i in range(1, len(window)):
            prev = window[i - 1]
            if prev <= 0:
                return None
            r = (window[i] - prev) * RET_SCALE // prev
            total += r * r
        return total // (len(window) - 1)

    def _choose(self, step: int) -> str | None:
        """Which pair to trade: ETH if the window quotes it, else the quietest.

        Fixed rather than ranked, and deliberately so. Ranking the three pairs on
        trailing volatility and taking the lowest sounds better but measures
        worse: on the practice bars it realises a mean absolute move of 0.229%
        against 0.212% for simply always taking ETH, because an eight- or
        sixteen-bar estimate is noisy enough to switch into RAY, which moves 65%
        more. ETH is the largest and most liquid of the three, so its being the
        calmest against BTC is a standing fact rather than something read off
        three days of data.

        A pair whose buys keep being written off lands in `avoid`; after that,
        and only then, a candidate must also have been quoted at the previous
        step, which is the one piece of evidence available that it will still be
        quoted at the next one -- where the order has to fill.
        """
        want_recent = bool(self.avoid)
        order = [PREFERRED] + [a for a in sorted(self.closes) if a != PREFERRED]
        best: str | None = None
        best_v: int | None = None
        for asset in order:
            if asset not in self.closes or asset in self.avoid:
                continue
            if want_recent and self.seen_before.get(asset) != step - 1:
                continue
            if asset == PREFERRED:
                return asset
            v = self._vol(asset)
            if v is None:
                continue
            if best_v is None or v < best_v:
                best, best_v = asset, v
        if best is not None:
            return best
        for asset in order:
            if asset in self.closes and asset not in self.avoid:
                return asset
        return sorted(self.closes)[0] if self.closes else None

    def _is_quiet(self, asset: str, step: int) -> bool:
        """Is this bar's trailing volatility in the lowest quarter of what was seen?

        The whole spread of the score is one bar's move on a fifth of the book,
        and volatility clusters hard: log trailing volatility on this data is an
        AR(1) with phi = 0.95, and ETH bars in the quietest quartile go on to
        move 0.146% on average against 0.212% for all bars and 0.392% for the
        noisiest quartile. So waiting for a calm bar cuts the exposure actually
        taken by about 30%.

        Waiting for one is free: equity is exactly 1 BTC until the first fill, so
        a bar passed over costs neither fee nor drawdown. But waiting for ever is
        not free at all -- an entry with no filled trade ranks below every entry
        that traded -- and the bot is told nothing about how long the window is.
        So the bar is not a fixed threshold but one that relaxes: strict at
        QUIET_PCT of the readings taken so far, widening with each step until by
        DEADLINE_STEP it admits any bar at all. That makes the trade certain
        without the program having to know the window's length, and it degrades
        gracefully on a window far shorter than the 288 steps the rules promise.
        """
        v = self._vol(asset)
        if v is None:
            return False
        self.readings.append(v)
        if len(self.readings) > READINGS_CAP:
            del self.readings[0]
        m = len(self.readings)
        if m < MIN_READINGS:
            return False
        # The quantile index, in integers: QUIET_PCT of the readings at or before
        # RELAX_FROM, rising to all of them at DEADLINE_STEP.
        span = DEADLINE_STEP - RELAX_FROM
        done = max(0, min(span, step - RELAX_FROM))
        pct = QUIET_PCT * (span - done) + 100 * done
        return v <= sorted(self.readings)[(m - 1) * pct // (100 * span)]

    # -- the decision -------------------------------------------------------- #

    def answer(self, raw: str) -> str:
        """One decision line for one candle line. Never raises, never blocks."""
        try:
            return self._answer(raw)
        except Exception:
            return HOLD

    def _answer(self, raw: str) -> str:
        line = json.loads(raw)
        if not isinstance(line, dict):
            return HOLD
        asset = line.get("asset")
        if not isinstance(asset, str) or not asset:
            return HOLD
        t = line.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            return HOLD
        open_price = _price(line.get("open"))
        close_price = _price(line.get("close"))
        if open_price is None or close_price is None:
            return HOLD

        step = self._step_of(int(t))
        self.step = step
        book = self.book
        book.settle(asset, step, open_price)
        book.latest[asset] = close_price
        book.qty.setdefault(asset, 0)
        self.closes.setdefault(asset, []).append(close_price)
        if len(self.closes[asset]) > VOL_RETURNS + 2:
            del self.closes[asset][0]

        if self.seen.get(asset) != step:
            self.seen_before[asset] = self.seen.get(asset, -1)
            self.seen[asset] = step

        if self.phase == "done":
            return HOLD

        # An outstanding order has either filled or been written off by now, and
        # the mirror of the grader's books says which. This is checked on every
        # line, not only on the target pair's, because a pair that has gone
        # missing is exactly the case where its line will not arrive.
        if self.phase in ("ordered", "exiting") and book.order is None:
            held = book.position(self.target) if self.target else 0
            if self.phase == "ordered":
                self.phase = "holding" if held > 0 else "wait"
            else:
                self.phase = "done" if held <= 0 else "holding"
            if self.phase == "wait":
                book.last_reject = None
                self.attempts += 1
                if self.attempts >= MAX_ATTEMPTS:
                    # give up on this pair, if there is another one to give up for
                    if self.target and len(self.avoid) + 1 < len(self.closes):
                        self.avoid.append(self.target)
                        self.readings = []
                    self.attempts = 0
                    self.target = None

        if self.phase == "holding":
            if asset != self.target:
                return HOLD
            out = book.place_sell(asset, step)
            if out is None:
                # nothing to sell after all: fall back to buying again
                self.phase = "wait"
                return HOLD
            self.phase = "exiting"
            return out

        if self.phase == "exiting":
            return HOLD          # the sell is outstanding; nothing to decide

        if self.phase != "wait" or step < FIRST_STEP:
            return HOLD

        if self.target is None or (not self.readings and self.target != asset):
            self.target = self._choose(step)
        if self.target != asset:
            return HOLD
        if not self._is_quiet(asset, step):
            return HOLD
        out = book.place_buy(asset, step, ENTRY_PCT)
        if out is None:
            return HOLD
        self.phase = "ordered"
        return out


def _price(x: object) -> int | None:
    """A price as the line carries it: a decimal integer string of pBTC."""
    if isinstance(x, str):
        s = x.strip()
        if not s or not s.isdigit():
            return None
        v = int(s)
    elif isinstance(x, int) and not isinstance(x, bool):
        v = x
    else:
        return None
    return v if v > 0 else None


def main() -> int:
    strategy = Strategy()
    stdin = sys.stdin
    stdout = sys.stdout
    while True:
        raw = stdin.readline()
        if not raw:
            break
        try:
            stdout.write(strategy.answer(raw))
            stdout.write("\n")
            stdout.flush()
        except (BrokenPipeError, OSError):
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
