"""Reproduce OpenCode target coverage without text, weights or third-party packages."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from coseltune import select

MANIFEST = Path(__file__).parent / "data" / "opencode.csv"


def cohort():
    with MANIFEST.open(encoding="utf-8") as f:
        return [(row["id"], int(row["tokens"]), int(row["targets"]))
                for row in csv.DictReader(f) if row["split"] == "train"]


def analytic(rows, percent):
    """Pool distinct targets, not per-reply percentages. See Proposition 1."""
    totals = [0] * 4
    horizon = Counter()
    expected = 0.0
    for _, n, a in rows:
        length, slots = a - 2, min(a, n * percent // 100) - 2
        if slots <= 0:
            raise ValueError("Budget cannot rotate both anchors and an interior position")
        horizon[(length + slots - 1) // slots] += 1
        for t in range(1, 5):
            totals[t - 1] += 2 + min(length, t * slots)
        expected += a - length * (1 - slots / length) ** 4
    return totals, horizon, expected


def replay(rows, schedule):
    """Exercise the public selector on the original sequence lengths and stable IDs."""
    counts = [0] * 4
    histogram = Counter()
    for key, n, a in rows:
        d = n - a - 1
        labels = [-100] * (d + 1) + [1] * a
        seen = Counter()
        for epoch in range(4):
            mask = select(labels, d, epoch=epoch, example_id=key, schedule=schedule)
            if len(mask.positions) != n // 10:
                raise ValueError(f"Budget violated for {key}")
            seen.update(mask.targets)
            counts[epoch] += len(seen)
        histogram.update(seen.values())
        histogram[0] += a - len(seen)
    return counts, histogram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Also construct the actual masks")
    args = parser.parse_args()
    rows = cohort()
    n = sum(a for _, _, a in rows)
    if (len(rows), sum(t for _, t, _ in rows), n) != (2048, 21493650, 5113618):
        raise ValueError("OpenCode cohort totals do not match the paper")
    print(f"{len(rows):,} training replies, {n:,} targets including EOS")
    print("Budget    Pass 1    Pass 2    Pass 3    Pass 4    Random@4    Passes needed")
    for percent in (5, 10, 15, 20):
        counts, horizon, expected = analytic(rows, percent)
        line = " ".join(f"{100 * k / n:9.4f}" for k in counts)
        print(f"{percent:>4}%  {line}  {100 * expected / n:9.4f}       {min(horizon)}-{max(horizon)}")
    counts, horizon, _ = analytic(rows, 10)
    if counts[0] != 2148457 or counts[2:] != [n - 14, n] or horizon != {3: 2043, 4: 5}:
        raise ValueError("Coverage does not match Appendix B")
    if args.replay:
        actual, hist = replay(rows, "rotate")
        if actual != counts or hist != Counter({1: 1641600, 2: 3467922, 4: 4096}):
            raise ValueError(f"Unexpected counts or exposure frequencies: {actual}, {hist}")
        print("Verified all four masks for every reply. Distinct targets by pass:", actual)
        print("Targets by number of exposures:", dict(sorted(hist.items())))


if __name__ == "__main__":
    main()
