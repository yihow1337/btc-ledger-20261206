"""Self-test battery for main.py: never crash, always trade, always exit.

The rules fail a run outright for writing after the last line, for exiting before
the last line is answered, or for two runs that disagree; and an entry with no
filled trade of its own ranks below every entry that traded. So the things worth
testing are not the score but these:

  1. odd lines          every answer is still one well-formed decision
  2. missing candles     the buy is retried until it fills
  3. short windows       one trade still happens
  4. one asset only      the volatility ranking copes with no choice
  5. determinism         two runs answer every line identically
  6. the clock           864 lines well inside the 300 s budget

  python3 tools/selftest.py
"""

from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from sim import (  # noqa: E402
    PBTC,
    Candle,
    Engine,
    load_window,
    parse_decision,
    run_inproc,
    run_subprocess,
    score_of,
)

ODD_LINES = [
    "",
    "   ",
    "not json at all",
    "null",
    "[]",
    "[1,2,3]",
    "{}",
    '{"asset":"ETH"}',
    '{"asset":"","t":0,"open":"1","high":"1","low":"1","close":"1","volume":"0"}',
    '{"asset":null,"t":1,"open":"1","high":"1","low":"1","close":"1","volume":"0"}',
    '{"asset":"ETH","t":"nope","open":"1","high":"1","low":"1","close":"1","volume":"0"}',
    '{"asset":"ETH","t":1796084100000,"open":"0","high":"0","low":"0","close":"0","volume":"0"}',
    '{"asset":"ETH","t":1796084100000,"open":"-5","high":"1","low":"1","close":"-5","volume":"0"}',
    '{"asset":"ETH","t":1796084100000,"open":"1.5","high":"1","low":"1","close":"2.5","volume":"0"}',
    '{"asset":"ETH","t":1796084100000,"open":null,"close":null}',
    '{"asset":"ETH","t":1796084100000,"open":true,"high":true,"low":true,"close":true}',
    '{"asset":"ZZZ","t":1796084100000,"open":"1","high":"1","low":"1","close":"1"}',
    '{"asset":"ETH","t":-1,"open":"5","high":"5","low":"5","close":"5","volume":"0"}',
    '{"asset":"ETH","t":9007199254740993,"open":"5","high":"5","low":"5","close":"5"}',
    '{"asset":"ETH","t":1796084100000,"open":"%s","high":"1","low":"1","close":"%s"}'
    % ("9" * 400, "9" * 400),
    '{"asset":"ETH","t":1796084100000,"open":"1","high":"1","low":"1","close":"1",'
    '"volume":"0","extra":{"deeply":{"nested":[1,2,3]}}}',
    '{"asset":"' + "A" * 5000 + '","t":1796084100000,"open":"1","close":"1"}',
    '{"asset":"ETH","t":1796084100000,"open":"1","high":"1","low":"1","close":"1"}' * 2,
]

FAILURES: list[str] = []


def check(ok: bool, what: str) -> None:
    print("  %-62s %s" % (what, "ok" if ok else "FAIL"))
    if not ok:
        FAILURES.append(what)


def strategy():
    sys.path.insert(0, __file__.rsplit("/", 2)[0])
    import main as bot

    return bot.Strategy()


def test_odd_lines() -> None:
    print("1. odd lines")
    strat = strategy()
    bad = []
    for raw in ODD_LINES:
        out = strat.answer(raw)
        if parse_decision(out) is None:
            bad.append((raw[:48], out))
    check(not bad, "every odd line answered with a well-formed decision")
    if bad:
        for raw, out in bad[:5]:
            print("     %r -> %r" % (raw, out))
    # and an odd line in the middle of a real window must not derail the trade
    universe, steps = load_window()
    strat = strategy()
    answers = []
    n = 0
    eng = Engine(universe, steps)

    def decide(_k: int, cd: Candle) -> str:
        nonlocal n
        n += 1
        if n % 37 == 0:
            strat.answer("{oh dear")       # an extra garbage line, answered too
        out = strat.answer(cd.line())
        answers.append(out)
        return out

    eng.run(decide)
    sc = score_of(eng.curve, eng.trades)
    check(sc["trades"] >= 1, "garbage interleaved with a real window still trades")
    check(
        all(parse_decision(a) is not None for a in answers),
        "every answer in that window was well formed",
    )


def _thin(steps, asset: str, drop) -> list[list[Candle]]:
    """The window with `asset` missing at the steps `drop` says."""
    out = []
    for k, step in enumerate(steps):
        out.append([cd for cd in step if not (cd.asset == asset and drop(k))])
    return out


def test_missing_candles() -> None:
    print("2. missing candles")
    universe, steps = load_window()
    cases = {
        "ETH missing at the fill step (19)": lambda k: k == 19,
        "ETH missing at 19-24": lambda k: 19 <= k <= 24,
        "ETH missing every other step": lambda k: k % 2 == 1,
        "ETH missing for the first 60 steps": lambda k: k < 60,
        "ETH missing throughout": lambda k: True,
    }
    for label, drop in cases.items():
        thinned = _thin(steps, "ETH", drop)
        eng, sc = run_inproc(universe, thinned)
        check(sc["trades"] >= 1, "%s -> %d trade(s)" % (label, sc["trades"]))
    # every asset gone for a long stretch in the middle
    gapped = []
    for k, step in enumerate(steps):
        gapped.append([] if 20 <= k < 80 else list(step))
    eng, sc = run_inproc(universe, gapped)
    check(sc["trades"] >= 1, "no lines at all for steps 20-79 -> %d trade(s)" % sc["trades"])
    # only one pair is ever quoted at two steps running, so only it can fill
    alt = []
    for k, step in enumerate(steps):
        keep = []
        for cd in step:
            if cd.asset == "ETH" and k % 2:
                continue
            if cd.asset == "SOL" and not k % 2:
                continue
            keep.append(cd)
        alt.append(keep)
    eng, sc = run_inproc(universe, alt)
    check(sc["trades"] >= 1, "only RAY quoted at consecutive steps -> %d trade(s)"
          % sc["trades"])


def test_odd_times() -> None:
    print("2b. odd candle closes")
    universe, steps = load_window()
    cases: dict[str, object] = {
        "every t the same": lambda k, t: steps[0][0].t,
        "t running backwards": lambda k, t: steps[0][0].t - k * 900_000,
        "t off the 15-minute grid": lambda k, t: steps[0][0].t + k * 900_001,
        "t in 1-hour strides": lambda k, t: steps[0][0].t + k * 3_600_000,
        "t frozen after step 40": lambda k, t: t if k < 40 else steps[40][0].t,
    }
    for label, remap in cases.items():
        rebuilt = []
        for k, step in enumerate(steps):
            rebuilt.append([
                Candle(cd.asset, int(remap(k, cd.t)), cd.o, cd.h, cd.l, cd.c, cd.v)
                for cd in step
            ])
        eng, sc = run_inproc(universe, rebuilt)
        check(sc["trades"] >= 1, "%s -> %d trade(s)" % (label, sc["trades"]))


def test_short_windows() -> None:
    print("3. short windows")
    universe, steps = load_window()
    for n in (21, 25, 32, 50, 60):
        eng, sc = run_inproc(universe, steps[:n])
        check(sc["trades"] >= 1, "%d-step window -> %d trade(s), score %.6f"
              % (n, sc["trades"], sc["score"] / PBTC))
    for n in (2, 5, 12, 19):
        eng, sc = run_inproc(universe, steps[:n])
        check(True, "%d-step window -> %d trade(s) (too short to require one)"
              % (n, sc["trades"]))


def test_one_asset() -> None:
    print("4. a single asset")
    universe, steps = load_window()
    for only in universe:
        trimmed = [[cd for cd in step if cd.asset == only] for step in steps]
        eng, sc = run_inproc([only], trimmed)
        check(sc["trades"] >= 1, "%s alone -> %d trade(s), score %.6f"
              % (only, sc["trades"], sc["score"] / PBTC))


def test_determinism_and_clock() -> None:
    print("5. determinism, and 6. the clock")
    universe, steps = load_window()
    t0 = time.monotonic()
    eng1, sc1, a1 = run_subprocess(universe, steps, "python3 main.py")
    spent = time.monotonic() - t0
    eng2, sc2, a2 = run_subprocess(universe, steps, "python3 main.py")
    check(a1 == a2, "two subprocess runs answered all %d lines identically" % len(a1))
    _e3, sc3 = run_inproc(universe, steps)
    check(sc3["score"] == sc1["score"], "in-process replay matches the subprocess run")
    check(sc1["trades"] >= 1, "the graded practice run makes %d trade(s)" % sc1["trades"])
    check(spent < 60.0, "864 lines driven over a pipe in %.2f s (budget 300 s)" % spent)
    counts: dict[str, int] = {}
    for a in a1:
        counts[a] = counts.get(a, 0) + 1
    print("  answers: %s" % json.dumps(counts, sort_keys=True))
    print("  practice: score=%.6f final=%.6f dd=%dppm"
          % (sc1["score"] / PBTC, sc1["final"] / PBTC, sc1["drawdown_ppm"]))


def main() -> int:
    for fn in (
        test_odd_lines,
        test_missing_candles,
        test_odd_times,
        test_short_windows,
        test_one_asset,
        test_determinism_and_clock,
    ):
        fn()
    print()
    if FAILURES:
        print("%d FAILURE(S):" % len(FAILURES))
        for f in FAILURES:
            print("  - %s" % f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
