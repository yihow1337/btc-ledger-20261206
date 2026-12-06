#!/usr/bin/env python3
"""BTC Ledger entry: one minimal round trip in the quietest pair, then flat.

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
open, and the sell decided on the fill bar fills at the one after), in the pair
whose realised volatility over the opening hours was lowest. Everything after
that is a hold. See STRATEGY.md for the measurements.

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
VOL_RETURNS = 16         # returns the volatility ranking reads (4 hours)
ENTRY_STEP = 18          # earliest entry: 6% into a 288-step window, room to spare
DEADLINE_STEP = 48       # buy here whatever the dip filter says, so one trade is sure
MIN_RETURNS = 4          # rank on fewer returns rather than miss the trade
RET_SCALE = 10 ** 9      # a return as an integer, so the ranking never uses floats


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
    """Wait, buy the quietest pair once, sell it on its next line, then hold."""

    def __init__(self) -> None:
        self.book = Ledger()
        self.t0: int | None = None
        self.step = -1
        self.closes: dict[str, list[int]] = {}
        self.target: str | None = None
        self.phase = "wait"        # wait -> ordered -> holding -> done
        self.attempts = 0

    # -- housekeeping -------------------------------------------------------- #

    def _step_of(self, t: int) -> int:
        if self.t0 is None:
            self.t0 = t
            return 0
        k = (t - self.t0) // STEP_MS
        return k if k >= 0 else 0

    def _vol_rank(self, asset: str) -> int | None:
        """Sum of squared returns over the recent window, as an exact integer.

        Lower is quieter. Integer throughout so two runs of the program can never
        disagree about which pair is quietest.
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

    def _quietest(self) -> str | None:
        best: str | None = None
        best_v: int | None = None
        for asset in sorted(self.closes):
            v = self._vol_rank(asset)
            if v is None:
                continue
            if best_v is None or v < best_v or (v == best_v and asset < best):
                best, best_v = asset, v
        if best is None and self.closes:
            best = sorted(self.closes)[0]
        return best

    def _is_dip(self, asset: str, high: int | None, low: int | None, close: int) -> bool:
        """Is this bar a local dip: down on the step, and closing low inside its range?

        Both halves say the same thing two ways, and the fill lands within 0.024%
        of the close just read, so a dip bar is a cheap entry if the pairs mean
        revert at all over one step -- which the practice window's lag-1
        autocorrelation (-0.13 on ETH, -0.16 on SOL) says they weakly do. It is
        a free option: waiting costs nothing, equity sits at exactly 1 BTC until
        the first fill, so if the effect is absent the bot has lost nothing.
        """
        hist = self.closes.get(asset)
        if hist is None or len(hist) < 2 or close >= hist[-2]:
            return False
        if high is None or low is None or high <= low:
            return False
        return (close - low) * 2 <= high - low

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
        if step > self.step:
            self.step = step
        book = self.book
        book.settle(asset, step, open_price)
        book.latest[asset] = close_price
        book.qty.setdefault(asset, 0)
        self.closes.setdefault(asset, []).append(close_price)
        if len(self.closes[asset]) > VOL_RETURNS + 2:
            del self.closes[asset][0]

        if self.phase == "done":
            return HOLD

        if self.phase == "ordered":
            if book.position(asset) > 0 and asset == self.target:
                # the buy filled at this step's open; close it at the next one
                self.phase = "holding"
            elif book.last_reject == "no_candle" and self.target == asset:
                # the pair went missing at the fill step: try again, and after a
                # couple of misses take whichever pair the window is still quoting
                book.last_reject = None
                self.phase = "wait"
                self.attempts += 1
                if self.attempts >= 2:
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
            if asset != self.target:
                return HOLD
            if book.position(asset) <= 0:
                self.phase = "done"
                return HOLD
            out = book.place_sell(asset, step)   # the sell was written off: retry
            return out if out is not None else HOLD

        if self.phase != "wait" or step < ENTRY_STEP:
            return HOLD

        if self.target is None:
            self.target = self._quietest() if self.attempts < 2 else asset
        if self.target != asset:
            return HOLD
        if step < DEADLINE_STEP and not self._is_dip(
            asset, _price(line.get("high")), _price(line.get("low")), close_price
        ):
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
