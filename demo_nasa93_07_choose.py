"""Recommend historical NASA project setups with a limited outcome review."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
REVIEW_LIMIT = 16
FLIGHT_SEED = 4
GENERAL_SEED = 4
TEAM_PROCESS = {
    "prec": "familiarity with similar work",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tooling",
    "site": "multisite coordination",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def value(name, raw):
    raw = raw.strip()
    if raw in ("?", ""):
        return None
    return float(raw) if name[0].isupper() else raw


def load_index():
    profiles, archived, project_ids = {}, {}, {}
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        features = [name for name in reader.fieldnames if not name.endswith(("+", "-", "X"))]
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        for project, row in enumerate(reader, start=1):
            project_ids[project] = row["idX"].strip()
            profiles[project] = {name: value(name, row[name]) for name in features}
            archived[project] = {name: row[name] for name in goals}
    return profiles, archived, goals, project_ids


def distances(profiles):
    spans = {}
    for name in next(iter(profiles.values())):
        if name[0].isupper():
            known = [profile[name] for profile in profiles.values() if profile[name] is not None]
            spans[name] = (max(known) - min(known) or 1) if known else 1

    def gap(left, right):
        differences = [
            abs(a - right[name]) / spans[name] if name in spans else float(a != right[name])
            for name, a in left.items() if a is not None and right[name] is not None
        ]
        return sum(differences) / len(differences) if differences else 1.0

    return {i: {j: gap(left, right) for j, right in profiles.items()}
            for i, left in profiles.items()}


def balanced_scores(outcomes, goals):
    """Rank by the largest shortfall from the best reviewed value, then by total."""
    bounds = {name: (min(row[name] for row in outcomes.values()),
                     max(row[name] for row in outcomes.values())) for name in goals}
    scores = {}
    for project, row in outcomes.items():
        losses = []
        for name, (low, high) in bounds.items():
            shortfall = high - row[name] if name.endswith("+") else row[name] - low
            losses.append(shortfall / (high - low) if high > low else 0.0)
        scores[project] = (max(losses), sum(losses))
    return scores


def flight_choice(outcomes, flight):
    eligible = {project: row for project, row in outcomes.items() if project in flight}
    if not eligible:
        return None, None
    cap = median(row[EFFORT] for row in eligible.values())
    winner = min(
        (project for project, row in eligible.items() if row[EFFORT] <= cap),
        key=lambda project: (eligible[project][DEFECTS], eligible[project][EFFORT]),
    )
    return winner, cap


def review(profiles, archived, goals, flight):
    gaps = distances(profiles)
    outcomes = {}
    opened = []

    def open_file(project):
        opened.append(project)
        row = {name: value(name, archived[project][name]) for name in goals}
        if all(result is not None for result in row.values()):
            outcomes[project] = row

    def coverage(pool, count):
        for _ in range(count):
            remaining = [project for project in pool if project not in opened]
            if remaining:
                open_file(max(remaining, key=lambda project: min(
                    (gaps[project][other] for other in opened), default=1.0)))

    coverage(flight, FLIGHT_SEED)
    coverage(profiles, GENERAL_SEED)
    # Alternate between looking near the strongest balanced project and near
    # the lowest-defect high-reliability project that fits the provisional cap.
    while len(opened) < min(REVIEW_LIMIT, len(profiles)):
        scores = balanced_scores(outcomes, goals) if outcomes else {}
        flight_winner, _ = flight_choice(outcomes, flight)
        focus_on_flight = len(opened) % 2 == 0 and flight_winner is not None
        pool = flight if focus_on_flight else profiles
        remaining = [project for project in pool if project not in opened]
        if not remaining or not scores:
            coverage(profiles, 1)
            continue
        anchor = flight_winner if focus_on_flight else min(scores, key=scores.get)
        # Prefer a new profile when candidates are equally close to the anchor.
        open_file(min(remaining, key=lambda project: (
            gaps[project][anchor], -min(gaps[project][other] for other in opened))))
    return outcomes, opened


def describe(record, project_id, row, profile):
    print(f"  Use historical project {project_id} (archive record {record}) as the starting point.")
    for feature, label in TEAM_PROCESS.items():
        rating = profile.get(feature)
        print(f"    {label.capitalize()} — {RATINGS.get(rating, rating or 'unknown')}")
    print(f"  That project delivered {row[SIZE]:,.1f} thousand lines of code "
          f"in {row[EFFORT]:,.1f} staff-months with {row[DEFECTS]:,.0f} recorded defects.")


def main():
    profiles, archived, goals, project_ids = load_index()
    # The dataset has no flight/ground field. Use the strongest reliability
    # requirement observed as the comparison group for the flight decision.
    flight = [project for project, profile in profiles.items() if profile.get("rely") == "vh"]
    outcomes, opened = review(profiles, archived, goals, flight)
    print("NASA software budget recommendations for Morgan")
    print(f"Reviewed outcomes for {len(opened)} of {len(profiles)} projects "
          f"({len(outcomes)} with complete results).")
    print("Used setup ratings to sample different kinds of projects first, then checked "
          "projects with setups close to the leading examples.")
    print("\n1. Best overall balance among reviewed projects")
    if not outcomes:
        print("  No reviewed project has all the results needed to make a recommendation.")
        return
    scores = balanced_scores(outcomes, goals)
    winner = min(scores, key=scores.get)
    describe(winner, project_ids[winner], outcomes[winner], profiles[winner])
    print("  This project has the smallest worst shortfall from the best reviewed "
          "results after putting delivered size, effort and defects on equal scales.")

    print("\n2. Fewest defects for a high-reliability flight project within budget")
    print("  The archive has no flight/ground labels. Projects with very high required "
          "reliability are the comparison group.")
    winner, cap = flight_choice(outcomes, flight)
    if winner is None:
        print("  No reviewed project in that group has complete results.")
        return
    print(f"  With no budget supplied, use {cap:,.1f} staff-months as a provisional "
          f"cap, the median for the {sum(p in flight for p in outcomes)} reviewed "
          "projects in that group with complete results.")
    describe(winner, project_ids[winner], outcomes[winner], profiles[winner])
    print("  This project had the fewest recorded defects among those within the cap.")
    print("\nThese are historical examples. Compare delivered size and scope with the "
          "new project before using either result as a budget or quality forecast.")


if __name__ == "__main__":
    main()
