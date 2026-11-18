"""Compare historical NASA software setups with a limited outcome review."""

import csv
from math import sqrt
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
GENERAL_REVIEW_LIMIT = 12
FLIGHT_EFFORT_CAP = 1_000
FLIGHT_RELIABILITY = {"vh", "xh"}
RATINGS = dict(zip(
    ("vl", "l", "n", "h", "vh", "xh"),
    ("very low", "low", "nominal", "high", "very high", "extra high"),
))
SETUP = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "resl": "architecture and risk resolution",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "tool": "software tool support",
}


def parse(name, raw):
    value = raw.strip()
    if value in {"", "?"}:
        return None
    return float(value) if name[0].isupper() else value


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        inputs = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        rows = list(reader)
    profiles = [{name: parse(name, row[name]) for name in inputs} for row in rows]
    return rows, profiles, inputs, goals


def spread(values):
    known = [value for value in values if value is not None]
    return max(known) - min(known) if known else 0


def diverse_sample(profiles, inputs, limit):
    """Select projects using setup and requirements, before opening outcomes."""
    spans = {
        name: spread(profile[name] for profile in profiles)
        for name in inputs if name[0].isupper()
    }

    def distance(left, right):
        gaps = []
        for name in inputs:
            a, b = left[name], right[name]
            if a is None or b is None:
                continue
            if name in spans:
                gaps.append(abs(a - b) / spans[name] if spans[name] else 0)
            else:
                gaps.append(float(a != b))
        return sum(gaps) / len(gaps) if gaps else 0

    remaining = dict.fromkeys(range(len(profiles)), 1.0)
    selected = []
    while remaining and len(selected) < limit:
        index = max(remaining, key=remaining.get)
        selected.append(index)
        del remaining[index]
        for other in remaining:
            remaining[other] = min(
                remaining[other], distance(profiles[index], profiles[other])
            )
    return selected


def balanced_choice(review, goals):
    complete = {
        index: outcomes for index, outcomes in review.items()
        if all(outcomes[name] is not None for name in goals)
    }
    if not complete:
        return None
    bounds = {}
    for name in goals:
        values = [outcomes[name] for outcomes in complete.values()]
        bounds[name] = min(values), max(values)

    def score(index):
        gaps = []
        for name, (low, high) in bounds.items():
            value = complete[index][name]
            gap = high - value if name.endswith("+") else value - low
            gaps.append((gap / (high - low)) ** 2 if high > low else 0)
        return sqrt(sum(gaps) / len(gaps))

    return min(complete, key=score)


def main():
    rows, profiles, inputs, goals = load_projects()
    reviewed = {}

    def review(index):
        if index not in reviewed:
            reviewed[index] = {name: parse(name, rows[index][name]) for name in goals}
        return reviewed[index]

    def show_project(index):
        outcomes = reviewed[index]
        print(f"  Historical project {rows[index]['idX'].strip()}")
        for name, label in SETUP.items():
            rating = profiles[index][name]
            print(f"    {label.capitalize()} — {RATINGS.get(rating, rating or 'unknown')}")
        size = outcomes["Kloc+"]
        size_text = f"{size:,g} thousand lines of code" if size is not None else "unknown code size"
        print(f"    Delivered {size_text}, used "
              f"{outcomes['Effort-']:,g} staff-months, and recorded "
              f"{outcomes['Defects-']:,g} defects.")

    sample = diverse_sample(profiles, inputs, GENERAL_REVIEW_LIMIT)
    general = balanced_choice({index: review(index) for index in sample}, goals)
    print("1. Best all-around setup with a small file review")
    print(f"  Reviewed outcomes for {len(sample)} of {len(rows)} projects, selected "
          "for variety in setup and requirements.")
    print("  Gave equal weight to delivering more code, using fewer staff-months, "
          "and recording fewer defects, relative to the reviewed ranges.")
    if general is None:
        print("  No reviewed project had all three outcomes available.")
    else:
        show_project(general)

    flight = [
        index for index, profile in enumerate(profiles)
        if profile["rely"] in FLIGHT_RELIABILITY
    ]
    eligible = {}
    for index in flight:
        outcomes = review(index)
        effort, defects = outcomes["Effort-"], outcomes["Defects-"]
        if effort is not None and defects is not None and effort <= FLIGHT_EFFORT_CAP:
            eligible[index] = (defects, effort)

    print("\n2. Fewest defects for a high-reliability project within budget")
    print(f"  Assumed a cap of {FLIGHT_EFFORT_CAP:,} staff-months and used very high "
          "or extra high required reliability as a proxy for flight work.")
    print(f"  Reviewed {len(flight)} high-reliability projects. "
          f"{len(eligible)} had both known defects and effort within the cap.")
    if eligible:
        winner = min(eligible, key=eligible.get)
        show_project(winner)
        print(f"  This project came in {FLIGHT_EFFORT_CAP - eligible[winner][1]:,g} "
              "staff-months under the assumed cap.")
        print("  The comparison uses total defects. Use the delivered code size "
              "to judge whether this project is comparable to the planned flight work.")
    else:
        print("  No reviewed project had a known defect count and met the assumed cap.")
    print(f"\nAcross both decisions, reviewed outcomes for {len(reviewed)} unique "
          f"projects out of {len(rows)}. These are historical benchmarks.")


if __name__ == "__main__":
    main()
