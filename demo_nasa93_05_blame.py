"""Compare NASA93 effort and defect outcomes using only the standard library."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"

FACTOR_NAMES = {
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to code size",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "required development schedule",
}

RATINGS = {
    "vl": "very low",
    "l": "low",
    "n": "nominal",
    "h": "high",
    "vh": "very high",
    "xh": "extra high",
}


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        inputs = [name for name in headers if not name.endswith(("+", "-", "X"))]
        projects = []
        for values in reader:
            if not values:
                continue
            project = {}
            for name, raw in zip(headers, values):
                if name.endswith("X"):
                    continue
                value = raw.strip()
                project[name] = (
                    None if value in {"?", ""} else
                    float(value) if name[0].isupper() else value
                )
            projects.append(project)
    return inputs, projects


def effort_ratios(projects):
    """Fit log effort against log size, leaving each scored project out."""
    points = [(math.log(row[SIZE]), math.log(row[EFFORT])) for row in projects]
    scored = []
    for index, (x, y) in enumerate(points):
        peers = points[:index] + points[index + 1:]
        x_mean = mean(px for px, _ in peers)
        y_mean = mean(py for _, py in peers)
        variance = sum((px - x_mean) ** 2 for px, _ in peers)
        slope = sum((px - x_mean) * (py - y_mean) for px, py in peers) / variance
        expected_log = y_mean + slope * (x - x_mean)
        scored.append((math.exp(y - expected_log), projects[index]))
    return sorted(scored, key=lambda item: item[0])


def print_factors(inputs, higher, comparison):
    """Rank rating gaps by percentage points, with one result per input."""
    findings = []
    for name in inputs:
        high_counts = Counter(row[name] for row in higher if row[name] is not None)
        other_counts = Counter(row[name] for row in comparison if row[name] is not None)
        high_n, other_n = sum(high_counts.values()), sum(other_counts.values())
        if (min(high_n, other_n) == 0
                or len(high_counts.keys() | other_counts.keys()) < 2):
            continue
        contrasts = []
        for value in high_counts.keys() | other_counts.keys():
            high, other = high_counts[value], other_counts[value]
            if high + other < 5 or high_n + other_n - high - other < 5:
                continue
            gap = high / high_n - other / other_n
            contrasts.append((abs(gap), str(value), gap, high, other))
        if contrasts:
            magnitude, value, gap, high, other = max(contrasts)
            findings.append((magnitude, name, value, gap, high, high_n, other, other_n))

    for _, name, value, gap, high, high_n, other, other_n in sorted(
        findings, key=lambda item: (-item[0], item[1])
    )[:5]:
        label = FACTOR_NAMES.get(name, name)
        rating = RATINGS.get(value, value)
        if name in {"time", "stor"} and value == "n":
            label = f"Above-nominal {label}"
            high, other, gap = high_n - high, other_n - other, -gap
        else:
            label = f"{rating.capitalize()} {label}"
        direction = "more" if gap >= 0 else "less"
        print(f"  - {label} was {direction} common "
              f"({high}/{high_n} vs {other}/{other_n}, {gap * 100:+.0f} percentage points).")


def main():
    inputs, projects = load_projects()
    sized = [row for row in projects if row[SIZE] is not None and row[SIZE] > 0]
    effort = effort_ratios([row for row in sized
                            if row[EFFORT] is not None and row[EFFORT] > 0])
    worst = effort[-(len(effort) // 4):]
    on_baseline = [(ratio, row) for ratio, row in effort if ratio <= 1]

    print("1. What do the projects with the biggest apparent effort overruns have in common?")
    print("The file has no approved budgets. I estimated typical staff-months from")
    print("project size using the other projects, then compared actual effort with")
    print("that estimate. Treat this as a size-based benchmark for budget overruns.")
    print(f"Among {len(effort)} projects, the {len(worst)} with the highest effort ratios")
    print(f"used a median {median(ratio for ratio, _ in worst):.2f}x expected effort,")
    print(f"versus {median(ratio for ratio, _ in on_baseline):.2f}x for the "
          f"{len(on_baseline)} at or below expectation.")
    print("Biggest rating differences, highest effort ratios versus at or below expectation:")
    print_factors(inputs, [row for _, row in worst], [row for _, row in on_baseline])

    def defect_rate(row):
        return row[DEFECTS] / row[SIZE]

    defects = sorted((row for row in sized if row[DEFECTS] is not None
                      and row[DEFECTS] >= 0), key=lambda row: row[SIZE])
    by_rate = sorted(map(defect_rate, defects))
    quarter = len(by_rate) // 4
    print("\n2. What distinguishes projects with many more defects per thousand lines?")
    print(f"Across {len(defects)} projects, the highest-rate quarter had a median "
          f"of {median(by_rate[-quarter:]):.1f} recorded defects per thousand lines,")
    print(f"versus {median(by_rate[:quarter]):.1f} in the lowest-rate quarter.")

    high_rate, low_rate = [], []
    for band in range(3):
        start, end = band * len(defects) // 3, (band + 1) * len(defects) // 3
        peers = sorted(defects[start:end], key=defect_rate)
        count = len(peers) // 4
        high_rate.extend(peers[-count:])
        low_rate.extend(peers[:count])

    print("To account for size, I split projects into three size groups and took the")
    print(f"highest- and lowest-rate quarters within each ({len(high_rate)} projects per side).")
    print("Biggest rating differences, higher versus lower defect rates within size groups:")
    print_factors(inputs, high_rate, low_rate)
    print("\nThese historical comparisons show associations. Project ratings can move")
    print("together, and the file gives no timing for when defects were found, so")
    print("it cannot establish why the rates differ or how many bugs reached users.")


if __name__ == "__main__":
    main()
