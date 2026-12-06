"""Exact-integer local replay of the BTC Ledger market, plus research helpers.

This mirrors the graded harness (sim/btc-ledger/ledger.ts and dataset.ts) line for
line, in Python integers instead of BigInt:

  * btc_quoted_candle  <- btcQuotedCandle
  * ledger_steps_of    <- ledgerStepsOf
  * parse_decision     <- parseDecision
  * Engine             <- LedgerEngine
  * score_of           <- scoreOf

Every division below is a floor division of non-negative integers, which is what
BigInt division does for non-negative operands, so the pBTC figures printed here
are the ones the grader would print.

Commands:

  python3 tools/sim.py grade   [--dataset DIR] [--bot "python3 main.py"]
  python3 tools/sim.py stats   [--dataset DIR]
  python3 tools/sim.py robust  [--dataset DIR] [--draws N] [--seed S]

`grade` drives the real program over a pipe, twice, and checks the two runs
agree; everything else drives the strategy object in process, which is the same
code path main.py uses.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import statistics
import subprocess
import sys
from typing import Callable, Iterable, Sequence

PBTC = 10 ** 12
QTY = 10 ** 12
START = PBTC
FEE_BPS = 30
BPS = 10_000
STEP_MS = 15 * 60_000
MIN_PCT = 20
MAX_PCT = 100

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_DATASET = os.path.join(os.path.dirname(ROOT), "kit", "dataset")


# --------------------------------------------------------------------------- #
# candles
# --------------------------------------------------------------------------- #

class Candle:
    """A BTC-quoted 15-minute candle: prices are pBTC per whole unit."""

    __slots__ = ("asset", "t", "o", "h", "l", "c", "v")

    def __init__(self, asset: str, t: int, o: int, h: int, l: int, c: int, v: int = 0):
        self.asset = asset
        self.t = t
        self.o = o
        self.h = h
        self.l = l
        self.c = c
        self.v = v

    def line(self) -> str:
        """The exact bytes the harness writes for this candle (engine.ts)."""
        return (
            '{"asset":%s,"t":%d,"open":"%d","high":"%d","low":"%d","close":"%d","volume":"%d"}'
            % (json.dumps(self.asset), self.t, self.o, self.h, self.l, self.c, self.v)
        )


def btc_quoted_candle(asset: str, a: dict, btc: dict) -> Candle:
    """ledger.ts btcQuotedCandle: the asset's USD candle over BTC's of the same close."""
    o = a["o"] * PBTC // btc["o"]
    c = a["c"] * PBTC // btc["c"]
    hi = a["h"] * PBTC // btc["l"]
    lo = a["l"] * PBTC // btc["h"]
    if o <= 0 or c <= 0:
        raise ValueError("%s at %d: price under 1 pBTC" % (asset, a["t"]))
    return Candle(asset, a["t"], o, max(o, c, hi), min(o, c, lo), c, 0)


def _read_series(path: str) -> list[dict]:
    out: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            out.append(
                {
                    "t": int(row["t"]),
                    "o": int(row["o"]),
                    "h": int(row["h"]),
                    "l": int(row["l"]),
                    "c": int(row["c"]),
                }
            )
    return out


def ledger_steps_of(
    universe: Sequence[str],
    btc: Sequence[dict],
    assets: dict[str, Sequence[dict]],
    start_ms: int,
    steps: int,
) -> list[list[Candle]]:
    """dataset.ts ledgerStepsOf: one step per 15-minute close in (start_ms, end_ms]."""
    btc_at = {cd["t"]: cd for cd in btc}
    at = {a: {cd["t"]: cd for cd in assets[a]} for a in universe}
    out: list[list[Candle]] = []
    for k in range(steps):
        t = start_ms + (k + 1) * STEP_MS
        b = btc_at.get(t)
        step: list[Candle] = []
        if b is not None:
            for a in universe:
                cd = at[a].get(t)
                if cd is not None:
                    step.append(btc_quoted_candle(a, cd, b))
        out.append(step)
    return out


def load_window(dataset: str = DEFAULT_DATASET) -> tuple[list[str], list[list[Candle]]]:
    with open(os.path.join(dataset, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    universe = list(man["universe"])
    btc = _read_series(os.path.join(dataset, "candles", "BTC.ndjson.gz"))
    assets = {
        a: _read_series(os.path.join(dataset, "candles", "%s.ndjson.gz" % a))
        for a in universe
    }
    steps = ledger_steps_of(
        universe, btc, assets, int(man["window"]["start_ms"]), int(man["window"]["steps"])
    )
    return universe, steps


# --------------------------------------------------------------------------- #
# the replay
# --------------------------------------------------------------------------- #

def after_fee(x: int) -> int:
    return x * (BPS - FEE_BPS) // BPS


def value(qty: int, price: int) -> int:
    return qty * price // QTY


def parse_decision(line: str):
    """ledger.ts parseDecision: None for anything not well formed (a hold, rejected)."""
    try:
        x = json.loads(line)
    except Exception:
        return None
    if not isinstance(x, dict):
        return None
    keys = ",".join(sorted(x.keys()))
    if x.get("action") == "hold":
        return ("hold", 0) if keys == "action" else None
    if x.get("action") not in ("buy", "sell"):
        return None
    if keys != "action,pct":
        return None
    pct = x["pct"]
    if isinstance(pct, bool) or not isinstance(pct, (int, float)):
        return None
    if isinstance(pct, float) and not pct.is_integer():
        return None
    pct = int(pct)
    if pct < MIN_PCT or pct > MAX_PCT:
        return None
    return (x["action"], pct)


class Engine:
    """LedgerEngine: owns every balance, fills at the next step's opens."""

    def __init__(self, universe: Sequence[str], steps: Sequence[Sequence[Candle]]):
        self.universe = list(universe)
        self.steps = steps
        self.btc = START
        self.qty = {a: 0 for a in self.universe}
        self.latest: dict[str, int] = {}
        self.curve = [START]
        self.trades = 0
        self.rejects: dict[str, int] = {}
        self.pending: list[tuple[str, str, int]] = []

    def equity(self) -> int:
        e = self.btc
        for a, q in self.qty.items():
            if q > 0:
                e += value(q, self.latest[a])
        return e

    def _reject(self, reason: str) -> None:
        self.rejects[reason] = self.rejects.get(reason, 0) + 1

    def run(self, decide: Callable[[int, Candle], str]) -> None:
        last = len(self.steps) - 1
        for k, step in enumerate(self.steps):
            self._fill(step)
            for cd in step:
                self.latest[cd.asset] = cd.c
                self._decide_one(cd, decide(k, cd), k == last)
            self.curve.append(self.equity())
        for _ in self.pending:
            self._reject("after_end")
        self.pending = []
        for a in self.universe:
            q = self.qty[a]
            if q == 0:
                continue
            self.btc += after_fee(value(q, self.latest[a]))
            self.qty[a] = 0
        self.curve.append(self.btc)

    def _decide_one(self, cd: Candle, line: str, is_last: bool) -> None:
        d = parse_decision(line)
        if d is None:
            self._reject("malformed")
            return
        act, pct = d
        if act == "hold":
            return
        if is_last:
            self._reject("after_end")
            return
        want = self.equity() * pct // 100
        if act == "buy":
            waiting = sum(am for _, side, am in self.pending if side == "buy")
            if want > self.btc - waiting:
                self._reject("insufficient_btc")
                return
            self.pending.append((cd.asset, "buy", want))
            return
        selling = sum(
            am for a, side, am in self.pending if side == "sell" and a == cd.asset
        )
        left = self.qty[cd.asset] - selling
        if left <= 0:
            self._reject("no_position")
            return
        q = want * QTY // cd.c
        if q == 0:
            self._reject("zero_qty")
            return
        self.pending.append((cd.asset, "sell", left if q >= left else q))

    def _fill(self, step: Sequence[Candle]) -> None:
        opens = {cd.asset: cd.o for cd in step}
        for asset, side, amount in self.pending:
            open_ = opens.get(asset)
            if open_ is None:
                self._reject("no_candle")
                continue
            if side == "buy":
                q = after_fee(amount) * QTY // open_
                if q == 0:
                    self._reject("zero_qty")
                    continue
                self.btc -= amount
                self.qty[asset] += q
            else:
                self.btc += after_fee(value(amount, open_))
                self.qty[asset] -= amount
            self.trades += 1
        self.pending = []


def score_of(curve: Sequence[int], trades: int) -> dict:
    """ledger.ts scoreOf: floor(F * (1 - D)) from exact integers, floored once."""
    peak = curve[0]
    num, den = 1, 1
    for e in curve:
        if e > peak:
            peak = e
        if e * den < num * peak:
            num, den = e, peak
    final = curve[-1]
    return {
        "final": final,
        "keep_num": num,
        "keep_den": den,
        "score": final * num // den,
        "drawdown_ppm": (den - num) * 1_000_000 // den,
        "trades": trades,
    }


# --------------------------------------------------------------------------- #
# driving the strategy
# --------------------------------------------------------------------------- #

def _strategy_factory():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import main as bot  # the shipped entrypoint; one implementation, two drivers

    return bot.Strategy


def run_inproc(universe, steps, make=None) -> tuple[Engine, dict]:
    """Replay with the shipped Strategy object driven directly (fast, no pipes)."""
    if make is None:
        make = _strategy_factory()
    strat = make()
    eng = Engine(universe, steps)
    # the shipped Strategy is handed the exact bytes of the line, so an in-process
    # replay exercises the same parsing the graded run does
    eng.run(lambda _k, cd: strat.answer(cd.line()))
    return eng, score_of(eng.curve, eng.trades)


def run_subprocess(universe, steps, bot_cmd: str) -> tuple[Engine, dict, list[str]]:
    """Drive the real program over stdin/stdout, one line at a time, as the grader does."""
    proc = subprocess.Popen(
        bot_cmd,
        shell=True,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    answers: list[str] = []
    eng = Engine(universe, steps)

    def decide(_k: int, cd: Candle) -> str:
        assert proc.stdin and proc.stdout
        proc.stdin.write(cd.line() + "\n")
        proc.stdin.flush()
        reply = proc.stdout.readline()
        if reply == "":
            raise RuntimeError("the bot closed stdout at t=%d" % cd.t)
        reply = reply.rstrip("\n")
        answers.append(reply)
        return reply

    try:
        eng.run(decide)
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            raise RuntimeError("the bot did not exit after end of input")
        rest = proc.stdout.read() if proc.stdout else ""
        if rest.strip():
            raise RuntimeError("the bot wrote after its last answer: %r" % rest[:120])
    if proc.returncode != 0:
        raise RuntimeError("the bot exited %s" % proc.returncode)
    return eng, score_of(eng.curve, eng.trades), answers


# --------------------------------------------------------------------------- #
# synthetic windows
# --------------------------------------------------------------------------- #

def shape_table(universe, steps) -> list[dict[str, tuple[float, float, float, float]]]:
    """Per step, each asset's (o, h, l, c) as ratios to its own previous close.

    Sampling whole steps keeps the three assets' moves of one 15 minutes together,
    so a resampled window keeps their cross-correlation and the open-to-previous-
    close gap that every fill actually pays.
    """
    prev: dict[str, int] = {}
    out: list[dict[str, tuple[float, float, float, float]]] = []
    for step in steps:
        row: dict[str, tuple[float, float, float, float]] = {}
        for cd in step:
            base = prev.get(cd.asset)
            if base:
                row[cd.asset] = (
                    cd.o / base,
                    cd.h / base,
                    cd.l / base,
                    cd.c / base,
                )
            prev[cd.asset] = cd.c
        out.append(row)
    return out


def demean_shapes(universe, table):
    """Divide each asset's shapes by its mean per-step growth.

    The practice window ran alts up ~9% against BTC in three days. Resampling it
    as it stands would hand every long-biased policy that drift back, so the
    robustness runs use a drift-free version of the same shapes: the volatility,
    the autocorrelation and the open-to-previous-close gap all survive, the trend
    does not.
    """
    growth: dict[str, float] = {}
    for a in universe:
        rs = [row[a][3] for row in table if a in row]
        growth[a] = math.exp(statistics.fmean([math.log(r) for r in rs])) if rs else 1.0
    out = []
    for row in table:
        out.append(
            {
                a: (ro / growth[a], rh / growth[a], rl / growth[a], rc / growth[a])
                for a, (ro, rh, rl, rc) in row.items()
            }
        )
    return out


def synth_window(
    universe, steps, rng: random.Random, block: int = 12, n: int = 288, demean: bool = False
):
    """A block-resampled window: blocks of `block` steps drawn with replacement."""
    table = [row for row in shape_table(universe, steps) if len(row) == len(universe)]
    if not table:
        raise ValueError("no complete step to resample")
    if demean:
        table = demean_shapes(universe, table)
    base = {cd.asset: cd.c for cd in steps[0]}
    for a in universe:
        base.setdefault(a, 10 ** 9)
    price = dict(base)
    out: list[list[Candle]] = []
    t0 = steps[0][0].t
    k = 0
    while k < n:
        start = rng.randrange(0, len(table))
        for j in range(block):
            if k >= n:
                break
            row = table[(start + j) % len(table)]
            step: list[Candle] = []
            for a in universe:
                ro, rh, rl, rc = row[a]
                p = price[a]
                o = max(1, int(p * ro))
                c = max(1, int(p * rc))
                h = max(o, c, int(p * rh))
                l = max(1, min(o, c, int(p * rl)))
                step.append(Candle(a, t0 + k * STEP_MS, o, h, l, c, 0))
                price[a] = c
            out.append(step)
            k += 1
    return out


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def fmt(sc: dict) -> str:
    return "score=%.6f final=%.6f dd=%dppm trades=%d" % (
        sc["score"] / PBTC,
        sc["final"] / PBTC,
        sc["drawdown_ppm"],
        sc["trades"],
    )


def cmd_grade(args) -> int:
    universe, steps = load_window(args.dataset)
    eng1, sc1, a1 = run_subprocess(universe, steps, args.bot)
    eng2, sc2, a2 = run_subprocess(universe, steps, args.bot)
    print("run 1: " + fmt(sc1))
    print("run 2: " + fmt(sc2))
    print("deterministic: %s" % (a1 == a2))
    if eng1.rejects:
        print("rejects: %s" % json.dumps(eng1.rejects, sort_keys=True))
    acted = sum(1 for x in a1 if '"hold"' not in x)
    print("orders placed: %d of %d lines" % (acted, len(a1)))
    print("score_pbtc: %d" % sc1["score"])
    return 0 if (a1 == a2 and sc1["trades"] >= 1) else 1


def _rets(steps, asset) -> list[float]:
    cs = [cd.c for step in steps for cd in step if cd.asset == asset]
    return [cs[i] / cs[i - 1] - 1.0 for i in range(1, len(cs))]


def cmd_stats(args) -> int:
    universe, steps = load_window(args.dataset)
    print("steps=%d lines=%d" % (len(steps), sum(len(s) for s in steps)))
    for a in universe:
        r = _rets(steps, a)
        sd = statistics.pstdev(r)
        lag1 = _corr(r[:-1], r[1:])
        gap = _gap_stats(steps, a)
        print(
            "%-4s n=%3d sd=%.5f lag1=%+.3f drift=%+.5f open_gap_sd=%.6f"
            % (a, len(r), sd, lag1, statistics.fmean(r), gap)
        )
    return 0


def _corr(x: Sequence[float], y: Sequence[float]) -> float:
    n = min(len(x), len(y))
    if n < 3:
        return 0.0
    mx = statistics.fmean(x[:n])
    my = statistics.fmean(y[:n])
    sx = sum((v - mx) ** 2 for v in x[:n]) ** 0.5
    sy = sum((v - my) ** 2 for v in y[:n]) ** 0.5
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x[i] - mx) * (y[i] - my) for i in range(n)) / (sx * sy)


def _gap_stats(steps, asset) -> float:
    """Spread of open(t+1)/close(t) - 1: how far a fill lands from the mark we saw."""
    prev = None
    gaps = []
    for step in steps:
        for cd in step:
            if cd.asset != asset:
                continue
            if prev:
                gaps.append(cd.o / prev - 1.0)
            prev = cd.c
    return statistics.pstdev(gaps) if len(gaps) > 2 else 0.0


def cmd_robust(args) -> int:
    universe, steps = load_window(args.dataset)
    make = _strategy_factory()
    _, prac = run_inproc(universe, steps, make)
    print("practice: " + fmt(prac))

    for label, demean in (("as recorded", False), ("trend removed", True)):
        rows: list[float] = []
        rng = random.Random(args.seed)
        for _ in range(args.draws):
            win = synth_window(
                universe, steps, rng, args.block, len(steps), demean=demean
            )
            _, sc = run_inproc(universe, win, make)
            rows.append(sc["score"] / PBTC)
        rows.sort()
        print(
            "block resample, %-13s n=%d  p10=%.6f  p25=%.6f  median=%.6f"
            "  mean=%.6f  p90=%.6f  min=%.6f"
            % (
                label,
                len(rows),
                _q(rows, 0.10),
                _q(rows, 0.25),
                _q(rows, 0.50),
                statistics.fmean(rows),
                _q(rows, 0.90),
                rows[0],
            )
        )

    subs: list[float] = []
    for off in range(0, len(steps) - 96, 12):
        _, sc = run_inproc(universe, steps[off : off + 96], make)
        subs.append(sc["score"] / PBTC)
    subs.sort()
    print(
        "sub-windows n=%d  min=%.6f  p10=%.6f  median=%.6f  max=%.6f"
        % (len(subs), subs[0], _q(subs, 0.10), _q(subs, 0.50), subs[-1])
    )
    return 0


def _q(sorted_rows: Sequence[float], p: float) -> float:
    if not sorted_rows:
        return float("nan")
    i = min(len(sorted_rows) - 1, max(0, int(round(p * (len(sorted_rows) - 1)))))
    return sorted_rows[i]


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BTC Ledger exact-integer local replay")
    ap.add_argument("command", choices=["grade", "stats", "robust"])
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--bot", default="python3 main.py")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--block", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args(list(argv) if argv is not None else None)
    return {"grade": cmd_grade, "stats": cmd_stats, "robust": cmd_robust}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
