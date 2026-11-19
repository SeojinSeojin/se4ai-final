"""Screen NASA93 records and compare effort with similar projects."""

from collections import Counter
from math import exp, log
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_nasa93_02_guess import neighbor_matches


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    records = list(enumerate(source, start=2))
    project, size, effort, defects = map(
        names.index, ("idX", "Kloc+", "Effort-", "Defects-")
    )
    ratings = [name for name in names
               if name[0].islower() and not name.endswith(("X", "+", "-"))]
    ids = Counter(row[project] for _, row in records if row[project] != "?")

    def label(line, row):
        return f"Project {row[project]} (CSV line {line})"

    usable, rates, issues = [], {}, {}
    for line, row in records:
        reasons = []
        if ids[row[project]] > 1:
            reasons.append("project ID appears more than once")
        for column, field in (
            (size, "size"), (effort, "effort"), (defects, "defect count")
        ):
            value = row[column]
            if value != "?" and (not isinstance(value, (int, float))
                                 or value < 0 or (value == 0 and column != defects)):
                reasons.append(f"invalid {field} ({value})")
        if reasons:
            issues[line] = reasons
        if all(isinstance(row[c], (int, float)) and row[c] > 0 for c in (size, effort)):
            usable.append((line, row))
            rates[line] = log(row[effort] / row[size])

    print("Which records should Morgan check for possible typos?")
    print("Check the original records for the entries below. Unusual effort per unit "
          "of size can also reflect genuine differences between projects.")
    if len(rates) >= 4:
        q1, _, q3 = quantiles(rates.values(), method="inclusive")
        margin = 1.5 * (q3 - q1)
        low, high = q1 - margin, q3 + margin
        print(f"The historical screening range is {exp(low):.1f} to {exp(high):.1f} "
              "staff-months per thousand lines of code, using quartile fences on log rates.")
        for line, row in usable:
            if not low <= rates[line] <= high:
                issues.setdefault(line, []).append(
                    f"{row[effort]:,} staff-months for {row[size]:,} thousand lines "
                    f"({exp(rates[line]):.1f} staff-months per thousand lines)"
                )
    for line, row in records:
        if line in issues:
            print(f"- {label(line, row)} — " + ", ".join(issues[line]))
    print(f"{len(issues)} of {len(records)} records flagged for review.")

    print("\nWhich projects used far more or far less effort than similar projects?")
    print("We consider other projects between half and twice the project's size, "
          "then choose up to five closest by size and project ratings. "
          "At least three peers are required. We use their median effort as the benchmark.")
    results = {"Far more": [], "Far less": []}
    compared = 0
    for line, row in usable:
        candidates = [(other, past) for other, past in usable
                      if other != line and (row[project] == "?" or past[project] != row[project])
                      and row[size] / 2 <= past[size] <= row[size] * 2]
        if len(candidates) < 3:
            continue
        _, _, matches = next(neighbor_matches(
            names, candidates, [(line, row)], [names[size], *ratings], names[effort]
        ))
        peers = matches[:5]
        benchmark = median(past[effort] for _, past in peers)
        ratio = row[effort] / benchmark
        compared += 1
        if ratio >= 2 or ratio <= 0.5:
            group = "Far more" if ratio >= 2 else "Far less"
            results[group].append((ratio, line, row, benchmark, len(peers)))

    print(f"Compared {compared} of {len(records)} records. "
          f"{len(records) - len(usable)} lacked valid size or effort and "
          f"{len(usable) - compared} had fewer than three peers.")
    for group, entries in results.items():
        print(f"\n{group} ({'at least twice' if group == 'Far more' else 'at most half'} "
              f"the peer median) — {len(entries)} projects")
        for ratio, line, row, benchmark, count in sorted(
            entries, key=lambda item: -abs(log(item[0]))
        ):
            review = " [check source record]" if line in issues else ""
            print(f"- {label(line, row)} — {row[effort]:,.1f} staff-months vs "
                  f"{benchmark:,.1f} for {count} peers ({ratio:.2f}×, "
                  f"{row[effort] - benchmark:+,.1f} staff-months){review}")


if __name__ == "__main__":
    main()
