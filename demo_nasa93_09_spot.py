"""Screen NASA93 records for possible errors and compare effort with peers."""

from math import exp, isfinite, log
from pathlib import Path
from statistics import median

import ezr


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    project, size, effort, defects = map(names.index, ("idX", "Kloc+", "Effort-", "Defects-"))
    rows = list(source)
    flags, rates = {}, {}
    for row in rows:
        reasons = []
        for col, label in ((size, "size"), (effort, "effort"), (defects, "defect count")):
            value = row[col]
            if value == "?":
                continue
            if (not isinstance(value, (int, float)) or not isfinite(value)
                    or value < 0 or (col != defects and value == 0)):
                reasons.append(f"invalid {label} ({value})")
        if reasons:
            flags[row[project]] = reasons
        elif row[size] != "?" and row[effort] != "?":
            rates[row[project]] = row[effort] / row[size]

    print("Which records should we check for possible entry errors?")
    if rates:
        logs = [log(rate) for rate in rates.values()]
        middle = median(logs)
        spread = 3.5 * 1.4826 * median(abs(value - middle) for value in logs)
        low, high = exp(middle - spread), exp(middle + spread)
        print(f"Review invalid values and effort below {low:.2f} or above {high:.2f} "
              "staff-months per thousand lines of code.")
        print("Those cutoffs come from the historical median and spread of the log rates.")
        for number, rate in rates.items():
            if abs(log(rate) - middle) > spread:
                flags[number] = [f"{rate:,.2f} staff-months per thousand lines of code"]

    print(f"{len(flags)} of {len(rows)} projects flagged. Unusual values can be genuine. "
          "Check the original size and effort records before correcting them.")
    for row in rows:
        if row[project] in flags:
            reasons = ", ".join(flags[row[project]])
            print(f"  Project {row[project]} — size {row[size]} thousand lines, "
                  f"effort {row[effort]} staff-months ({reasons}).")

    eligible = [row for row in rows if row[project] in rates and row[project] not in flags]
    table = ezr.Tbl([names, *eligible])
    gaps = []
    for row in eligible:
        peers = [other for other in eligible if other is not row
                 and row[size] / 2 <= other[size] <= row[size] * 2]
        peers.sort(key=lambda other: (ezr.xdist(table, row, other),
                                     abs(log(other[size] / row[size]))))
        peers = peers[:5]
        if len(peers) >= 3:
            typical = row[size] * median(rates[other[project]] for other in peers)
            gaps.append((row[effort] / typical, row, typical))

    print("\nWhich projects used much more or less effort than similar projects?")
    print("For each project, use three to five other unflagged projects within a factor "
          "of two in size, choosing the closest on project ratings.")
    print("Typical effort is the peers' median effort per thousand lines multiplied by "
          "the project's size. Rankings use the ratio of recorded to typical effort.")
    print(f"Compared {len(gaps)} of {len(eligible)} unflagged projects with size and effort recorded.")
    gaps.sort(key=lambda result: result[0])
    for label, results in (
        ("Most above typical effort", [g for g in reversed(gaps) if g[0] > 1][:5]),
        ("Most below typical effort", [g for g in gaps if g[0] < 1][:5]),
    ):
        print(f"\n{label}")
        if not results:
            print("  No matches.")
        for ratio, row, typical in results:
            actual = row[effort]
            print(f"  Project {row[project]} — {actual:,.1f} vs. {typical:,.1f} typical "
                  f"staff-months ({actual - typical:+,.1f}, {ratio:.2f}× typical).")


if __name__ == "__main__":
    main()
