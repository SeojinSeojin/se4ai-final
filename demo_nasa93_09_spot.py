"""Screen NASA93 records and compare effort with similar projects."""

from math import exp, log
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_nasa93_02_guess import OUTCOMES
from demo_nasa93_06_justify import closest


def positive(value):
    return value != "?" and value > 0


def check_records(table, project, size, effort, defects):
    rates = [log(row[effort] / row[size]) for row in table.rows
             if positive(row[size]) and positive(row[effort])]
    low, high = 0, float("inf")
    if len(rates) >= 4:
        q1, _, q3 = quantiles(rates)
        margin = 3 * (q3 - q1)
        low, high = exp(q1 - margin), exp(q3 + margin)

    print("Which records should we verify for possible typos?")
    print("  Check for nonpositive size or effort, negative defects, and extreme")
    print(f"  effort per thousand lines (outside {low:,.2f} to {high:,.2f} staff-months).")
    print("  The effort limits use three times the spread of the middle half")
    print("  of historical rates on a logarithmic scale.")
    flagged = set()
    for row in table.rows:
        reasons = [f"{label} {row[at]:,g}" for at, label in
                   ((size, "nonpositive size"), (effort, "nonpositive effort"))
                   if row[at] != "?" and row[at] <= 0]
        if row[defects] != "?" and row[defects] < 0:
            reasons.append(f"negative defect count {row[defects]:,g}")
        if positive(row[size]) and positive(row[effort]):
            rate = row[effort] / row[size]
            if rate < low or rate > high:
                reasons.append(f"{row[effort]:,g} staff-months for {row[size]:,g} thousand "
                               f"lines ({rate:,.1f} staff-months per thousand lines)")
        if reasons:
            flagged.add(row[project])
            print(f"  Project {row[project]} | {'; '.join(reasons)}")
    print(f"  {len(flagged)} of {len(table.rows)} projects flagged. "
          "Verify flagged values against the original records before correcting them.")
    return flagged


def compare_effort(table, project, size, effort, flagged):
    usable = [row for row in table.rows if row[project] not in flagged
              and positive(row[size]) and positive(row[effort])]
    higher, lower = [], []
    compared = 0
    for row in usable:
        candidates = [peer for peer in usable if peer is not row
                      and row[size] / 2 <= peer[size] <= row[size] * 2]
        if len(candidates) < 3:
            continue
        history = ezr.clone(table, candidates)
        history.x = [col for col in history.x if row[col.at] != "?"] + [history.cols[size]]
        peers = closest(history, row)[:5]
        typical = row[size] * median(peer[effort] / peer[size] for peer in peers)
        ratio = row[effort] / typical
        compared += 1
        if ratio >= 2:
            higher.append((ratio, row, typical, peers))
        elif ratio <= 0.5:
            lower.append((ratio, row, typical, peers))

    print("\nWhich projects used far more or far less effort than similar projects?")
    print("  Match each project to up to five others by code size and available ratings.")
    print("  Peers must be between half and twice its size, with at least three matches.")
    print("  Multiply the median peer effort per thousand lines by the project's size.")
    print("  Show projects using at least twice or at most half that benchmark.")
    print(f"  Compared {compared} of {len(table.rows)} projects. "
          "Flagged records and records without usable size or effort are excluded.")
    for label, results, reverse in (("Far more effort", higher, True),
                                    ("Far less effort", lower, False)):
        print(f"\n  {label} ({len(results)} projects)")
        for ratio, row, typical, peers in sorted(results, key=lambda result: result[0],
                                                  reverse=reverse):
            ids = ", ".join(str(peer[project]) for peer in peers)
            print(f"    Project {row[project]} | {row[size]:,g} thousand lines | "
                  f"{row[effort]:,.1f} vs {typical:,.1f} staff-months "
                  f"({ratio:.0%} of benchmark) | peer IDs {ids}")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project, size, effort, defects = map(table.names.index, ("idX", "Kloc+", *OUTCOMES))
    flagged = check_records(table, project, size, effort, defects)
    compare_effort(table, project, size, effort, flagged)


if __name__ == "__main__":
    main()
