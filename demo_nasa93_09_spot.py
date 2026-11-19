"""Screen NASA project records and compare effort with similar projects."""

from heapq import nsmallest
from itertools import chain
from math import exp, isfinite, log
from statistics import median, quantiles

import ezr
from demo_nasa93_01_remember import DATA


def valid_number(value, minimum, *, strict=False):
    return (type(value) in (int, float) and isfinite(value)
            and (value > minimum if strict else value >= minimum))


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    project_id, size, effort, defects = map(
        header.index, ("idX", "Kloc+", "Effort-", "Defects-")
    )
    rows = list(source)
    eligible = []
    suspect = set()

    print("Which records should Morgan check for typos?")
    for index, row in enumerate(rows):
        issues = []
        for at, label, strict in (
            (size, "Code size", True),
            (effort, "Staff-months", True),
            (defects, "Defect count", False),
        ):
            value = row[at]
            if value == "?":
                continue
            if not valid_number(value, 0, strict=strict) or (at == defects and value % 1):
                issues.append(f"{label} has an invalid value ({value})")
        if issues:
            suspect.add(index)
            print(f"  Project {row[project_id]} — " + ", ".join(issues))
        elif "?" not in (row[size], row[effort]):
            eligible.append((index, row, log(row[effort]) - log(row[size])))

    peers = []
    print("  The effort screen checks staff-months per thousand lines on a log scale.")
    print("  It flags rates beyond 1.5 interquartile ranges from either quartile.")
    if len(eligible) >= 4:
        q1, _, q3 = quantiles([rate for _, _, rate in eligible], method="inclusive")
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        print(f"  Review rates outside {exp(lower):.2f}–{exp(upper):.2f} "
              "staff-months per thousand lines.")
        for index, row, rate in eligible:
            if lower <= rate <= upper:
                peers.append((index, row))
            else:
                suspect.add(index)
                print(f"  Project {row[project_id]} — {row[effort]:,.1f} staff-months for "
                      f"{row[size]:,g} thousand lines ({exp(rate):.2f} per thousand lines)")
    else:
        peers = [(index, row) for index, row, _ in eligible]
        print("  Too few complete records to screen effort rates.")
    print(f"  {len(suspect)} of {len(rows)} records flagged. Check source records to "
          "see whether unusual rates reflect entry errors or real project conditions.")

    print("\nWhich projects used far more or far less effort than similar projects?")
    print("  Compare with up to 10 projects between half and twice the code size, "
          "choosing the closest on code size and project ratings.")
    print("  Each comparison needs at least 5 peers. The project itself and records "
          "flagged for review are excluded from its peer group.")
    print("  Flag effort at least twice or at most half the peer median and outside "
          "the peers’ middle 80%.")

    # ezr treats size as an input when the goal suffix is removed.
    feature_header = header.copy()
    feature_header[size] = "Kloc"
    table = ezr.Tbl(chain([feature_header], (row for _, row in peers)))
    high, low = [], []
    compared = 0
    for index, row, _ in eligible:
        neighbors = nsmallest(
            10,
            (peer for other, peer in peers
             if other != index and 0.5 * row[size] <= peer[size] <= 2 * row[size]),
            key=lambda peer: ezr.xdist(table, row, peer),
        )
        if len(neighbors) < 5:
            continue
        compared += 1
        amounts = [peer[effort] for peer in neighbors]
        typical = median(amounts)
        bottom, *_, top = quantiles(amounts, n=10, method="inclusive")
        ratio = row[effort] / typical
        result = (ratio, index, row, typical, len(neighbors))
        if ratio >= 2 and row[effort] > top:
            high.append(result)
        elif ratio <= 0.5 and row[effort] < bottom:
            low.append(result)

    print(f"  Compared {compared} projects. Skipped {len(rows) - len(eligible)} with "
          f"missing or invalid data and {len(eligible) - compared} with too few peers.")
    for label, results, reverse in (("Far more", high, True), ("Far less", low, False)):
        print(f"\n{label} effort ({len(results)} projects)")
        for ratio, index, row, typical, count in sorted(results, reverse=reverse):
            review = " [check source record]" if index in suspect else ""
            print(f"  Project {row[project_id]} — {row[effort]:,.1f} staff-months vs. "
                  f"{typical:,.1f} median among {count} peers ({ratio:.2f}×){review}")


if __name__ == "__main__":
    main()
