"""Screen NASA project records and compare effort with similar projects."""

from heapq import nsmallest
from math import exp, log
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import fit


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    project, size, effort, defects = map(
        source.names.index, ("idX", "Kloc+", "Effort-", "Defects-")
    )
    complete = [row for row in source.rows if "?" not in (row[size], row[effort])]
    positive = [row for row in complete if row[size] > 0 and row[effort] > 0]
    rates = [log(row[effort] / row[size]) for row in positive]

    print("1. Which project records should Morgan check for possible typos?")
    upper = float("inf")
    if len(rates) >= 4:
        q1, _, q3 = quantiles(rates)
        upper = exp(q3 + 3 * (q3 - q1))
        print(f"Review effort above {upper:,.1f} staff-months per thousand lines. "
              "This cutoff is three interquartile ranges above the upper quartile "
              "on the log scale, so it picks up only unusually high rates.")
    flagged = 0
    eligible = []
    for row in source.rows:
        issues = []
        if row[size] != "?" and row[size] <= 0:
            issues.append(f"nonpositive size ({row[size]:g} thousand lines)")
        if row[effort] != "?" and row[effort] <= 0:
            issues.append(f"nonpositive effort ({row[effort]:g} staff-months)")
        if row[defects] != "?" and row[defects] < 0:
            issues.append(f"negative defect count ({row[defects]:g})")
        if row in positive and row[effort] / row[size] > upper:
            issues.append(f"{row[effort]:,.1f} staff-months for {row[size]:g} thousand lines "
                          f"({row[effort] / row[size]:,.1f} staff-months per thousand lines)")
        if issues:
            flagged += 1
            print(f"  Project {row[project]} — " + ", ".join(issues))
        elif row in positive:
            eligible.append(row)
    print(f"{flagged} of {len(source.rows)} records flagged for checking against the original logs.")

    print("\n2. Which projects used much more or much less effort than similar projects?")
    print("For each project, find up to five other projects within a factor of three "
          "in size, using size and project ratings to pick the closest matches. "
          "Scale their median staff-months per thousand lines to the project's size. "
          "Flag effort at least twice or at most half that benchmark.")
    features = {column.txt for column in source.x} | {"Kloc+"}
    model = fit(source, eligible, features, set())
    higher, lower = [], []
    compared = 0
    for row in eligible:
        peers = nsmallest(
            5, (peer for peer in eligible if peer is not row
                and row[size] / 3 <= peer[size] <= row[size] * 3),
            key=lambda peer: ezr.xdist(model, row, peer),
        )
        if len(peers) < 3:
            continue
        compared += 1
        expected = row[size] * median(peer[effort] / peer[size] for peer in peers)
        ratio = row[effort] / expected
        if ratio >= 2 or ratio <= 0.5:
            results = higher if ratio >= 2 else lower
            results.append((ratio, row, expected, len(peers)))

    print(f"Compared {compared} projects. Excluded {flagged} flagged records, "
          f"{len(source.rows) - flagged - len(eligible)} with missing size or effort, "
          f"and {len(eligible) - compared} with fewer than three peers.")
    for label, results, descending in (("Much more effort", higher, True),
                                       ("Much less effort", lower, False)):
        print(f"{label} ({len(results)} projects)")
        for ratio, row, expected, count in sorted(
            results, key=lambda result: result[0], reverse=descending
        ):
            print(f"  Project {row[project]} — {row[effort]:,.1f} staff-months vs "
                  f"{expected:,.1f} from {count} peers ({ratio:.2f}× benchmark), "
                  f"{row[size]:g} thousand lines")


if __name__ == "__main__":
    main()
