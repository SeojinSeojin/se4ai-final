"""Choose historical NASA93 benchmarks with a shared outcome-review budget."""

import csv
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
REVIEW_BUDGET = 12
FLIGHT_REVIEWS = 4

RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))
SETUP = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "resl": "architecture and risk resolution",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tools",
    "sced": "schedule pressure rating",
}


def parse(name, raw):
    value = raw.strip()
    if value in {"", "?"}:
        return None
    return float(value) if name[0].isupper() else value


def read_catalog():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        factors = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        catalog, files, labels = {}, {}, {}
        for project, row in enumerate(reader, start=2):
            labels[project] = row["idX"].strip()
            catalog[project] = {name: parse(name, row[name]) for name in (*factors, SIZE)}
            files[project] = {name: row[name] for name in goals if name != SIZE}
    return catalog, files, labels, factors, goals


def diversity_sample(catalog, candidates, selected, count, factors):
    """Pick projects far from the profiles already selected, using catalog data."""
    profiles = {project: dict(catalog[project]) for project in catalog}
    varying = []
    for name in factors:
        known = {row[name] for row in profiles.values() if row[name] is not None}
        if len(known) < 2:
            continue
        varying.append(name)
        if name[0].isupper():
            low, high = min(known), max(known)
            for row in profiles.values():
                if row[name] is not None:
                    row[name] = (row[name] - low) / (high - low)

    def distance(left, right):
        gaps = []
        for name in varying:
            a, b = profiles[left][name], profiles[right][name]
            if a is None or b is None:
                gaps.append(1.0)
            else:
                gaps.append(abs(a - b) if name[0].isupper() else float(a != b))
        return sum(gaps) / max(1, len(gaps))

    remaining = [project for project in candidates if project not in selected]
    for _ in range(min(count, len(remaining))):
        choice = max(remaining, key=lambda project: min(
            (distance(project, prior) for prior in selected), default=0
        ))
        selected.append(choice)
        remaining.remove(choice)


def balanced_choice(reviewed, goals):
    """Minimize the largest normalized shortfall from the sample's best outcomes."""
    bounds = {
        name: (min(row[name] for row in reviewed.values()),
               max(row[name] for row in reviewed.values()))
        for name in goals
    }

    def score(project):
        gaps = []
        for name, (low, high) in bounds.items():
            value = reviewed[project][name]
            shortfall = high - value if name.endswith("+") else value - low
            gaps.append(shortfall / (high - low) if high > low else 0.0)
        return max(gaps), sum(gaps)

    return min(reviewed, key=score)


def show_setup(profile):
    for name, label in SETUP.items():
        rating = profile.get(name)
        print(f"  {label.capitalize()} — {RATINGS.get(rating, rating or 'unknown')}")


def main():
    catalog, files, labels, factors, goals = read_catalog()
    sizes = [row[SIZE] for row in catalog.values() if row[SIZE] is not None and row[SIZE] > 0]
    scope = median(sizes) if sizes else None
    flight = [
        project for project, row in catalog.items()
        if scope is not None and row[SIZE] is not None
        and scope / 2 <= row[SIZE] <= 2 * scope and row.get("rely") == "vh"
    ]

    selected = []
    diversity_sample(catalog, flight, selected, FLIGHT_REVIEWS, factors)
    diversity_sample(catalog, catalog, selected, REVIEW_BUDGET - len(selected), factors)
    reviewed = {}
    for project in selected:
        outcomes = {name: parse(name, raw) for name, raw in files[project].items()}
        outcomes[SIZE] = catalog[project][SIZE]
        if all(value is not None for value in outcomes.values()):
            reviewed[project] = outcomes

    print(f"NASA93 reviewed effort and defect figures for {len(selected)} of "
          f"{len(catalog)} projects ({len(reviewed)} with complete results).")
    print("Both decisions share that review. Project ratings and recorded size form the catalog.")
    print("Reviews cover varied profiles, with slots reserved for flight comparisons.")

    print("\n1. Best overall balance among the projects reviewed")
    if reviewed:
        best = balanced_choice(reviewed, goals)
        row = reviewed[best]
        print(f"Use project {labels[best]} (CSV row {best}) as the benchmark. It delivered {row[SIZE]:g} thousand "
              f"lines of code in {row[EFFORT]:,.1f} staff-months with {row[DEFECTS]:,.0f} defects.")
        print("The choice limits the largest gap from the best reviewed result for each goal,")
        print("giving equal weight to more code, lower effort, and fewer defects.")
        show_setup(catalog[best])
        if len({row.get("team") for row in catalog.values()}) == 1:
            print("Team cohesion has the same rating across the archive, so these records")
            print("cannot establish which cohesion rating works best.")
    else:
        print("A recommendation requires complete size, effort, and defect figures.")

    print("\n2. Fewest defects within budget for a new flight project")
    estimates = {}
    for project in flight:
        if project in reviewed:
            row = reviewed[project]
            scale = scope / row[SIZE]
            estimates[project] = row[EFFORT] * scale, row[DEFECTS] * scale
    if not estimates:
        print("The review found no complete comparisons at very high required reliability "
              "and comparable scope.")
        return

    budget = median(effort for effort, _ in estimates.values())
    winner = min((project for project, (effort, _) in estimates.items() if effort <= budget),
                 key=lambda project: (round(estimates[project][1]), estimates[project][0]))
    print(f"Assume {scope:g} thousand lines of code, the archive median, and an illustrative")
    print(f"budget of {budget:,.1f} staff-months, the median estimate across {len(estimates)} peers.")
    print("Peers had very high required reliability and were within a factor of two of the")
    print("assumed scope. Reliability serves as the comparison criterion because the")
    print("archive has no flight/ground flag.")
    print("Historical outcomes are scaled in direct proportion to the assumed code size.")
    for project, (effort, defects) in sorted(estimates.items(), key=lambda item: item[1][1]):
        status = "within budget" if effort <= budget else "over budget"
        print(f"  Project {labels[project]} (CSV row {project}) — {effort:,.1f} staff-months, about {defects:,.0f} "
              f"defects ({status})")
    print(f"Use project {labels[winner]}'s setup. It has the lowest rounded defect estimate "
          "within the assumed budget. When rounded estimates tie, choose the lower effort.")
    show_setup(catalog[winner])
    print("These historical estimates support a budget comparison. Flight acceptance still")
    print("requires project-specific verification against the mission's safety requirements.")


if __name__ == "__main__":
    main()
