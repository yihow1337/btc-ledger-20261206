"""Policy search for the BTC Ledger entry: what maximises E[F x (1 - D)].

Not shipped logic — this drives sim.py's exact-integer Engine over

  * the practice window, with the entry forced at every step in turn (real bars,
    ~280 samples of "what would one mandatory trade here have scored"),
  * block-resampled windows built from the practice shapes,
  * parametric random walks (Gaussian and Student-t) at a calibrated volatility,
    which owe the practice window nothing,

and reports the median and the 10th percentile of the score, not the mean, so a
policy that wins on one lucky window does not win here.

  python3 tools/research.py sweep
  python3 tools/research.py exits
  python3 tools/research.py walk
"""

from __future__ import annotations

import math
import random
import statistics
import sys
from typing import Sequence

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from sim import (  # noqa: E402
    PBTC,
    STEP_MS,
    Candle,
    Engine,
    load_window,
    score_of,
    shape_table,
    synth_window,
)

HOLD = '{"action":"hold"}'


# --------------------------------------------------------------------------- #
# a parameterised one-shot policy
# --------------------------------------------------------------------------- #

class OneShot:
    """Buy `pct` of the chosen asset once, then leave the market.

    entry: the first step at or after `warmup` whose trailing realised volatility
    sits at or below the `vol_q` quantile of what has been seen, and whose last
    return has the sign `want_sign` asks for (0: any); `deadline` forces it.
    exit: 'next' sells on the asset's very next line; 'patient' waits for the
    mark to clear `tp` over the fill, bailing out at `stop` or after `max_hold`.
    """

    def __init__(
        self,
        asset: str = "ETH",
        pct: int = 20,
        warmup: int = 16,
        vol_n: int = 8,
        vol_q: float = 1.0,
        want_sign: int = 0,
        deadline: int = 64,
        forced: int | None = None,
        exit_mode: str = "next",
        tp: float = 0.0065,
        stop: float = 0.006,
        max_hold: int = 8,
        vol_mode: str = "cc",
        pick: str = "fixed",
        rng_q: float = 1.0,
        pos_max: float = 1.0,
        universe: Sequence[str] = ("ETH", "SOL", "RAY"),
    ):
        self.asset = asset
        self.pct = pct
        self.warmup = warmup
        self.vol_n = vol_n
        self.vol_q = vol_q
        self.want_sign = want_sign
        self.deadline = deadline
        self.forced = forced
        self.exit_mode = exit_mode
        self.tp = tp
        self.stop = stop
        self.max_hold = max_hold
        self.vol_mode = vol_mode
        self.pick = pick
        self.rng_q = rng_q
        self.pos_max = pos_max
        self.universe = list(universe)
        self.ranges: list[float] = []
        # state
        self.hist: dict[str, list[tuple[float, float, float]]] = {
            a: [] for a in self.universe
        }
        self.vols: list[float] = []
        self.phase = "wait"      # wait -> ordered -> holding -> exiting -> done
        self.target = asset
        self.entry_step = -1
        self.fill_mark = 0.0
        self.held = 0
        self.seen_step = -1

    def _vol(self, asset: str) -> float | None:
        h = self.hist[asset]
        if len(h) < self.vol_n + 1:
            return None
        w = h[-(self.vol_n + 1):]
        if self.vol_mode == "range":
            # Parkinson-style: the widened (h - l) / c of each bar, halved to sit
            # on the same scale as a close-to-close sigma.
            return statistics.fmean((x[1] - x[2]) / x[0] for x in w[1:]) / 2.0
        r = [w[i][0] / w[i - 1][0] - 1.0 for i in range(1, len(w))]
        return (sum(v * v for v in r) / len(r)) ** 0.5

    def _last_r(self, asset: str) -> float:
        h = self.hist[asset]
        return h[-1][0] / h[-2][0] - 1.0 if len(h) >= 2 else 0.0

    def decide(self, cd: Candle, step: int, n_steps: int) -> str:
        if step != self.seen_step:
            self.seen_step = step
            if self.phase == "wait" and self.pick == "minvol":
                best: str | None = None
                best_v: float | None = None
                for a in self.universe:
                    v = self._vol(a)
                    if v is not None and (best_v is None or v < best_v):
                        best, best_v = a, v
                if best is not None:
                    self.target = best
        self.hist[cd.asset].append((float(cd.c), float(cd.h), float(cd.l)))
        if cd.asset != self.target:
            return HOLD
        c = float(cd.c)
        room = n_steps - 1 - step  # steps left after this line's step

        if self.phase == "ordered":
            # a line for this asset at this step means the buy filled at its open
            self.phase = "holding"
            self.fill_mark = float(cd.o)
            self.held = 0

        if self.phase == "holding":
            self.held += 1
            r = c / self.fill_mark - 1.0
            if self.exit_mode == "next":
                out = True
            elif self.exit_mode == "target":
                out = r >= self.tp or room <= 2
            else:
                out = (
                    r >= self.tp
                    or r <= -self.stop
                    or self.held >= self.max_hold
                    or room <= 2
                )
            if out and room >= 1:
                self.phase = "exiting"
                return '{"action":"sell","pct":100}'
            return HOLD

        if self.phase == "exiting":
            self.phase = "done"
            return HOLD

        if self.phase != "wait" or room < 3:
            return HOLD

        if self.forced is not None:
            if step < self.forced:
                return HOLD
            self.phase = "ordered"
            self.entry_step = step
            return '{"action":"buy","pct":%d}' % self.pct

        v = self._vol(self.target)
        if step < self.warmup or v is None:
            return HOLD
        self.vols.append(v)
        bar = self.hist[self.target][-1]
        self.ranges.append((bar[1] - bar[2]) / bar[0])
        if step >= self.deadline:
            ok = True
        else:
            ok = True
            if self.rng_q < 1.0:
                # vol clusters hardest at lag 1: was the bar that just closed a
                # quiet one by its own widened high-low range?
                if len(self.ranges) < 8:
                    ok = False
                else:
                    cut = sorted(self.ranges)[int(self.rng_q * (len(self.ranges) - 1))]
                    ok = self.ranges[-1] <= cut
            if ok and self.pos_max < 1.0:
                # where in the bar did it close? low in the range means the pair
                # just dipped, which is where a mean reverter wants to be buying
                span = bar[1] - bar[2]
                if span <= 0:
                    ok = False
                else:
                    ok = (bar[0] - bar[2]) / span <= self.pos_max
            if ok and self.vol_q < 1.0:
                if len(self.vols) < 8:
                    ok = False
                else:
                    cut = sorted(self.vols)[int(self.vol_q * (len(self.vols) - 1))]
                    ok = v <= cut
            if ok and self.want_sign:
                lr = self._last_r(self.target)
                ok = (lr < 0) if self.want_sign < 0 else (lr > 0)
        if not ok:
            return HOLD
        self.phase = "ordered"
        self.entry_step = step
        return '{"action":"buy","pct":%d}' % self.pct


def play(universe, steps, **kw) -> dict:
    pol = OneShot(**kw)
    eng = Engine(universe, steps)
    n = len(steps)
    eng.run(lambda k, cd: pol.decide(cd, k, n))
    sc = score_of(eng.curve, eng.trades)
    sc["entry_step"] = pol.entry_step
    return sc


# --------------------------------------------------------------------------- #
# evaluation sets
# --------------------------------------------------------------------------- #

def q(rows: Sequence[float], p: float) -> float:
    s = sorted(rows)
    if not s:
        return float("nan")
    return s[min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))]


def summarise(label: str, rows: Sequence[float], extra: str = "") -> None:
    print(
        "%-34s n=%-4d p01=%.6f p10=%.6f med=%.6f mean=%.6f p90=%.6f notrade=%s%s"
        % (
            label,
            len(rows),
            q(rows, 0.01),
            q(rows, 0.10),
            q(rows, 0.50),
            statistics.fmean(rows) if rows else float("nan"),
            q(rows, 0.90),
            sum(1 for r in rows if r == 1.0),
            (" " + extra) if extra else "",
        )
    )


def every_entry(universe, steps, **kw) -> list[float]:
    """The score with the entry forced at each step in turn: real bars, many samples."""
    out = []
    for k in range(0, len(steps) - 4):
        sc = play(universe, steps, forced=k, **kw)
        if sc["trades"] >= 1:
            out.append(sc["score"] / PBTC)
    return out


# --------------------------------------------------------------------------- #
# parametric walks: calibrated, and owing the practice window nothing
# --------------------------------------------------------------------------- #

def walk_window(
    universe,
    rng: random.Random,
    n: int = 288,
    sd: float = 0.0031,
    rho: float = 0.0,
    nu: float = 0.0,
    gap_sd: float = 0.00024,
    drift: float = 0.0,
) -> list[list[Candle]]:
    """A window whose closes are an AR(1) walk, with the open just after the close.

    `nu` > 0 draws Student-t shocks (fat tails) rescaled to `sd`; gap_sd is the
    measured spread of open(t+1)/close(t), the only slippage a fill really sees.
    """
    out: list[list[Candle]] = []
    price = {a: 1_000_000_000.0 for a in universe}
    prev_r = {a: 0.0 for a in universe}
    scale = sd
    if nu > 2:
        scale = sd / math.sqrt(nu / (nu - 2.0))
    for k in range(n):
        shock = rng.gauss(0.0, 1.0)  # one common factor, assets move together
        step: list[Candle] = []
        for a in universe:
            z = 0.7 * shock + 0.714 * rng.gauss(0.0, 1.0)
            if nu > 2:
                z /= math.sqrt(rng.gammavariate(nu / 2.0, 2.0 / nu))
            r = drift + rho * prev_r[a] + scale * z
            prev_r[a] = r
            p = price[a]
            o = max(1, int(p * (1.0 + rng.gauss(0.0, gap_sd))))
            c = max(1, int(p * (1.0 + r)))
            span = abs(c - o) + int(p * sd * 0.6)
            step.append(
                Candle(a, k * STEP_MS, o, max(o, c) + span, max(1, min(o, c) - span), c, 0)
            )
            price[a] = float(c)
        out.append(step)
    return out


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def cmd_sweep() -> None:
    universe, steps = load_window()
    print("== one minimal round trip, entry forced at every step (practice bars) ==")
    for a in universe:
        for pct in (20, 100):
            rows = every_entry(universe, steps, asset=a, pct=pct)
            summarise("%s pct=%d exit=next" % (a, pct), rows)
    print()
    print("== hold to the end instead of selling (one buy is already a trade) ==")
    for a in universe:
        rows = []
        for k in range(0, len(steps) - 4):
            sc = play(universe, steps, asset=a, forced=k, exit_mode="patient",
                      tp=9.9, stop=9.9, max_hold=10 ** 6)
            if sc["trades"] >= 1:
                rows.append(sc["score"] / PBTC)
        summarise("%s pct=20 buy-and-hold" % a, rows)


def cmd_exits() -> None:
    universe, steps = load_window()
    print("== exit rules, entry forced at every step (practice bars), ETH pct=20 ==")
    rows = every_entry(universe, steps, asset="ETH")
    summarise("exit=next", rows)
    for tp, stop, mh in (
        (0.0065, 0.004, 4),
        (0.0065, 0.006, 8),
        (0.0065, 0.010, 16),
        (0.0065, 0.003, 32),
        (0.0040, 0.004, 8),
        (0.0100, 0.010, 32),
    ):
        rows = []
        for k in range(0, len(steps) - 4):
            sc = play(universe, steps, asset="ETH", forced=k, exit_mode="patient",
                      tp=tp, stop=stop, max_hold=mh)
            if sc["trades"] >= 1:
                rows.append(sc["score"] / PBTC)
        summarise("patient tp=%.4f stop=%.3f hold<=%d" % (tp, stop, mh), rows)


def cmd_walk() -> None:
    universe, steps = load_window()
    rng = random.Random(7)
    cases = [
        ("gauss rho=0", dict(rho=0.0, nu=0.0)),
        ("gauss rho=-0.13", dict(rho=-0.13, nu=0.0)),
        ("t4 rho=0", dict(rho=0.0, nu=4.0)),
        ("t4 rho=-0.13 drift-", dict(rho=-0.13, nu=4.0, drift=-0.0003)),
    ]
    for label, kwargs in cases:
        imm, pat, sign = [], [], []
        for _ in range(300):
            win = walk_window(universe, rng, n=len(steps), **kwargs)
            imm.append(play(universe, win, asset="ETH")["score"] / PBTC)
            pat.append(
                play(universe, win, asset="ETH", exit_mode="patient",
                     tp=0.0065, stop=0.006, max_hold=8)["score"] / PBTC
            )
            sign.append(
                play(universe, win, asset="ETH", vol_q=0.25, want_sign=-1)["score"] / PBTC
            )
        print("-- %s" % label)
        summarise("  exit=next, no filter", imm)
        summarise("  patient", pat)
        summarise("  vol<=q25 and last r<0", sign)

    print("-- block resample of the practice window")
    imm, filt = [], []
    rng2 = random.Random(11)
    for _ in range(300):
        win = synth_window(universe, steps, rng2, block=12, n=len(steps))
        imm.append(play(universe, win, asset="ETH")["score"] / PBTC)
        filt.append(
            play(universe, win, asset="ETH", vol_q=0.25, want_sign=-1)["score"] / PBTC
        )
    summarise("  exit=next, no filter", imm)
    summarise("  vol<=q25 and last r<0", filt)


VARIANTS: dict[str, dict] = {
    "base ETH exit=next": dict(asset="ETH"),
    "SOL exit=next": dict(asset="SOL"),
    "RAY exit=next": dict(asset="RAY"),
    "minvol pick (cc)": dict(pick="minvol"),
    "minvol pick (range)": dict(pick="minvol", vol_mode="range"),
    "ETH + vol<=q25": dict(asset="ETH", vol_q=0.25),
    "ETH + lastr<0": dict(asset="ETH", want_sign=-1),
    "ETH + vol<=q25 + lastr<0": dict(asset="ETH", vol_q=0.25, want_sign=-1),
    "minvol + vol<=q25": dict(pick="minvol", vol_q=0.25),
    "minvol + vol<=q25 + lastr<0": dict(pick="minvol", vol_q=0.25, want_sign=-1),
    "minvol range + q25 + lastr<0": dict(
        pick="minvol", vol_mode="range", vol_q=0.25, want_sign=-1
    ),
    "target exit tp=0.0062": dict(asset="ETH", exit_mode="target", tp=0.0062),
    "patient tp=.0062 stop=.005": dict(
        asset="ETH", exit_mode="patient", tp=0.0062, stop=0.005, max_hold=6
    ),
}


def window_pool(universe, steps, n_each: int = 180):
    """Windows every variant is judged on, grouped by how they were made.

    `block` resamples the practice shapes with the window's own trend divided out,
    so no policy is paid for being long by accident; `bull` and `bear` put a
    deliberate +/- 3 bp a step trend back, because the final window will have one
    and its sign is exactly what nobody knows; `t4` is fat-tailed; `real` rotates
    the practice window so the entry rule meets every part of it.
    """
    pool: list[tuple[str, list[list[Candle]]]] = []
    rng = random.Random(101)
    for _ in range(n_each):
        pool.append(("block", synth_window(universe, steps, rng, 12, 288, demean=True)))
    for _ in range(n_each):
        pool.append(("flat", walk_window(universe, rng, n=288, rho=-0.10)))
    for _ in range(n_each):
        pool.append(("t4", walk_window(universe, rng, n=288, rho=-0.10, nu=4.0)))
    for _ in range(n_each):
        pool.append(("bull", walk_window(universe, rng, n=288, rho=-0.10, drift=0.0003)))
    for _ in range(n_each):
        pool.append(("bear", walk_window(universe, rng, n=288, rho=-0.10, drift=-0.0003)))
    for off in range(0, len(steps) - 144, 4):
        pool.append(("real", list(steps[off:]) + list(steps[:off])))
    return pool


def cmd_paired() -> None:
    universe, steps = load_window()
    pool = window_pool(universe, steps)
    kinds = sorted({k for k, _ in pool})
    print("pool: %d windows (%s)" % (len(pool), ", ".join(
        "%s x%d" % (k, sum(1 for kk, _ in pool if kk == k)) for k in kinds
    )))
    base_key = "base ETH exit=next"
    results: dict[str, list[float]] = {}
    for name, kw in VARIANTS.items():
        rows = []
        for _kind, win in pool:
            sc = play(universe, win, **kw)
            rows.append(sc["score"] / PBTC if sc["trades"] >= 1 else 0.0)
        results[name] = rows
    base = results[base_key]
    print("%-32s %9s %9s %9s %9s %9s" % ("variant", "p05", "p25", "median", "mean", "d_mean"))
    order = sorted(results, key=lambda k: -q(results[k], 0.25))
    for name in order:
        rows = results[name]
        d = statistics.fmean([rows[i] - base[i] for i in range(len(rows))])
        print(
            "%-32s %9.6f %9.6f %9.6f %9.6f %+9.6f"
            % (name, q(rows, 0.05), q(rows, 0.25), q(rows, 0.50),
               statistics.fmean(rows), d)
        )
    print()
    for kind in kinds:
        idx = [i for i, (k, _) in enumerate(pool) if k == kind]
        print("-- %s" % kind)
        for name in order[:6]:
            rows = [results[name][i] for i in idx]
            print(
                "   %-30s p05=%.6f p25=%.6f med=%.6f"
                % (name, q(rows, 0.05), q(rows, 0.25), q(rows, 0.50))
            )


THRESHOLDS = (0.99700, 0.99769, 0.99850, 0.99900, 1.00000)


def cmd_dist() -> None:
    """Full deciles and P(score > x) for the structures that are actually different.

    Places go to the highest score, so what matters is not only the mean but how
    often a policy clears what a careful rival will score (~0.9977) -- and how
    often it falls off a cliff.
    """
    universe, steps = load_window()
    pool = window_pool(universe, steps, n_each=260)
    cands: dict[str, dict] = {
        "minimal round trip": dict(asset="ETH"),
        "minimal + lastr<0": dict(asset="ETH", want_sign=-1),
        "target tp=62bp no stop": dict(asset="ETH", exit_mode="target", tp=0.0062),
        "tp=62bp stop=40bp hold<=12": dict(
            asset="ETH", exit_mode="patient", tp=0.0062, stop=0.0040, max_hold=12
        ),
        "tp=62bp stop=25bp hold<=24": dict(
            asset="ETH", exit_mode="patient", tp=0.0062, stop=0.0025, max_hold=24
        ),
        "tp=40bp stop=25bp hold<=12": dict(
            asset="ETH", exit_mode="patient", tp=0.0040, stop=0.0025, max_hold=12
        ),
        "tp=100bp stop=50bp hold<=48": dict(
            asset="ETH", exit_mode="patient", tp=0.0100, stop=0.0050, max_hold=48
        ),
    }
    head = "%-28s %8s %8s %8s %8s %8s | %s" % (
        "policy", "p05", "p25", "med", "p75", "mean",
        " ".join("P>%.4f" % t for t in THRESHOLDS))
    kinds = sorted({k for k, _ in pool})
    all_rows: dict[str, list[tuple[str, float]]] = {}
    for name, kw in cands.items():
        all_rows[name] = [
            (kind, (lambda sc: sc["score"] / PBTC if sc["trades"] >= 1 else 0.0)(
                play(universe, win, **kw)))
            for kind, win in pool
        ]

    def block(label: str, pick) -> None:
        print("\n== %s ==" % label)
        print(head)
        for name in cands:
            rows = [v for kind, v in all_rows[name] if pick(kind)]
            ps = " ".join(
                "%7.3f" % (sum(1 for r in rows if r > t) / len(rows))
                for t in THRESHOLDS
            )
            print("%-28s %8.6f %8.6f %8.6f %8.6f %8.6f | %s" % (
                name, q(rows, 0.05), q(rows, 0.25), q(rows, 0.50), q(rows, 0.75),
                statistics.fmean(rows), ps))

    block("all windows", lambda k: True)
    for kind in kinds:
        block(kind, lambda k, kind=kind: k == kind)


# The asset choice is the one lever with a mechanism behind it: the score's whole
# spread is one bar's return on a 20% position, so a quieter pair is a tighter
# score. Everything else measured as noise, so these variants differ only in how
# the pair is chosen and over how many bars.
TUNE: dict[str, dict] = {
    "ETH, no filter": dict(asset="ETH", warmup=8),
    "SOL fixed": dict(asset="SOL", warmup=8),
    "RAY fixed": dict(asset="RAY", warmup=8),
    "A minvol, no filter": dict(pick="minvol", vol_n=16, warmup=18),
    "B + lastr<0": dict(pick="minvol", vol_n=16, warmup=18, want_sign=-1, deadline=64),
    "C + close low .35": dict(pick="minvol", vol_n=16, warmup=18, pos_max=0.35, deadline=64),
    "D + lastr<0 and low .50": dict(
        pick="minvol", vol_n=16, warmup=18, want_sign=-1, pos_max=0.50, deadline=64
    ),
    "E + lastr<0 and low .35": dict(
        pick="minvol", vol_n=16, warmup=18, want_sign=-1, pos_max=0.35, deadline=64
    ),
    "F D, deadline 120": dict(
        pick="minvol", vol_n=16, warmup=18, want_sign=-1, pos_max=0.50, deadline=120
    ),
    "G D, deadline 32": dict(
        pick="minvol", vol_n=16, warmup=18, want_sign=-1, pos_max=0.50, deadline=32
    ),
}


def cmd_tune() -> None:
    """Paired comparison of the minimal round trip's free parameters.

    Every variant sees the same windows, so the column that matters is d_mean:
    a difference measured on identical paths, not two independent samples.
    """
    universe, steps = load_window()
    pool = window_pool(universe, steps, n_each=300)
    kinds = sorted({k for k, _ in pool})
    res: dict[str, list[float]] = {}
    entries: dict[str, list[int]] = {}
    for name, kw in TUNE.items():
        got = [play(universe, win, **kw) for _k, win in pool]
        res[name] = [sc["score"] / PBTC for sc in got]
        entries[name] = [sc["entry_step"] for sc in got]
    base = res["A minvol, no filter"]
    print("%-30s %9s %9s %9s %9s %9s %8s" % (
        "variant", "p05", "p25", "median", "mean", "d_mean", "sd"))
    for name in sorted(res, key=lambda k: -statistics.fmean(res[k])):
        rows = res[name]
        d = statistics.fmean([rows[i] - base[i] for i in range(len(rows))])
        print("%-30s %9.6f %9.6f %9.6f %9.6f %+9.6f %8.6f  entry med=%d max=%d" % (
            name, q(rows, 0.05), q(rows, 0.25), q(rows, 0.50),
            statistics.fmean(rows), d, statistics.pstdev(rows),
            q([float(x) for x in entries[name]], 0.50), max(entries[name])))
    print("\nd_mean by window kind (vs A minvol, no filter)")
    print("%-30s %s" % ("variant", " ".join("%9s" % k for k in kinds)))
    for name in res:
        if name == "A minvol, no filter":
            continue
        cells = []
        for kind in kinds:
            idx = [i for i, (k, _) in enumerate(pool) if k == kind]
            cells.append("%+9.6f" % statistics.fmean([res[name][i] - base[i] for i in idx]))
        print("%-30s %s" % (name, " ".join(cells)))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    {
        "sweep": cmd_sweep,
        "exits": cmd_exits,
        "walk": cmd_walk,
        "paired": cmd_paired,
        "dist": cmd_dist,
        "tune": cmd_tune,
    }[cmd]()
