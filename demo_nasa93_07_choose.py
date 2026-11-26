"""Choose historical NASA software setups with a limited outcome review."""

import csv
from itertools import islice
from math import log
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
GENERAL_LIMIT = 12
FLIGHT_LIMIT = 5
SETUP = {
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite support",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))


def value(name, raw):
    raw = raw.strip()
    if raw in {"", "?"}:
        return None
    return float(raw) if name[0].isupper() else raw


def load():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        goals = [name for name in reader.fieldnames if name.endswith(("+", "-"))]
        inputs = [name for name in reader.fieldnames if not name.endswith(("+", "-", "X"))]
        profiles, sealed = {}, {}
        for project, row in enumerate(reader, start=2):
            # Use row numbers because the source repeats a project ID.
            profiles[project] = {name: value(name, row[name]) for name in inputs + [SIZE]}
            profiles[project]["idX"] = row["idX"].strip()
            # Scanning the CSV is cheap. Reading a project's effort and defects
            # represents opening its outcome file in this simulated review.
            sealed[project] = {name: row[name] for name in goals if name != SIZE}
    return profiles, sealed, inputs, goals


def distance(left, right, inputs, scales):
    differences = []
    for name in inputs:
        a, b = left[name], right[name]
        if a is None or b is None:
            continue
        if name in scales:
            differences.append(abs(a - b) / scales[name] if scales[name] else 0)
        else:
            differences.append(a != b)
    return sum(differences) / len(differences) if differences else 1


def spread(profiles, inputs):
    """Sample diverse profiles before opening any effort or defect records."""
    scales = {}
    for name in inputs:
        if name[0].isupper():
            numbers = [row[name] for row in profiles.values() if row[name] is not None]
            scales[name] = max(numbers) - min(numbers) if numbers else 0
    remaining = list(profiles)
    nearest = dict.fromkeys(remaining, 1.0)
    while remaining:
        chosen = max(remaining, key=nearest.__getitem__)
        remaining.remove(chosen)
        yield chosen
        for project in remaining:
            gap = distance(profiles[chosen], profiles[project], inputs, scales)
            nearest[project] = min(nearest[project], gap)


def balanced_results(reviewed, goals):
    """Average relative ranks, giving scope, effort and defects equal weight."""
    complete = {project: row for project, row in reviewed.items()
                if all(row[name] is not None for name in goals)}
    if not complete:
        return None

    def rank_sum(project):
        return sum(
            sum((other[name] > complete[project][name]) if name.endswith("+")
                else (other[name] < complete[project][name])
                for other in complete.values())
            for name in goals
        )

    return min(complete, key=rank_sum)


def describe(project, profiles, reviewed):
    profile = profiles[project]
    row = reviewed[project]
    print(f"  Historical project {profile['idX']} (CSV row {project}) delivered "
          f"{row[SIZE]:,.2f} thousand lines "
          f"using {row[EFFORT]:,.1f} staff-months, with {row[DEFECTS]:,.0f} recorded defects.")
    for key, label in SETUP.items():
        rating = profile.get(key)
        print(f"  {label.capitalize()} was {RATINGS.get(rating, rating or 'unrecorded')}.")


def main():
    profiles, sealed, inputs, goals = load()
    reviewed = {}

    def review(project):
        if project not in reviewed:
            reviewed[project] = {name: value(name, raw) for name, raw in sealed[project].items()}
            reviewed[project][SIZE] = profiles[project][SIZE]
        return reviewed[project]

    general = {project: review(project)
               for project in islice(spread(profiles, inputs + [SIZE]), GENERAL_LIMIT)}
    winner = balanced_results(general, goals)
    print("1. Best overall setup in the limited review")
    print(f"  Compared {len(general)} diverse projects, giving equal weight to more code "
          "delivered, fewer staff-months and fewer defects.")
    if winner is None:
        print("  No reviewed project had all three results.")
    else:
        describe(winner, profiles, reviewed)
        print("  Use this setup as a starting point. Its results reflect the whole project.")

    print("\n2. Fewest defects for a high-reliability flight project within budget")
    flight = {project: row[SIZE] for project, row in profiles.items()
              if row.get("rely") in {"vh", "xh"} and row[SIZE] is not None and row[SIZE] > 0}
    print("  The dataset has no flight label. Very high or extra high required reliability "
          "serves as the proxy.")
    if flight:
        target = median(flight.values())
        comparable = sorted(
            (project for project, size in flight.items() if target / 2 <= size <= target * 2),
            key=lambda project: (abs(log(flight[project] / target)), project not in reviewed),
        )[:FLIGHT_LIMIT]
        estimates = []
        for project in comparable:
            row = review(project)
            if row[EFFORT] is not None and row[DEFECTS] is not None:
                scale = target / flight[project]
                estimates.append((row[DEFECTS] * scale, row[EFFORT] * scale, project))
        if estimates:
            cap = median(effort for _, effort, _ in estimates)
            eligible = [estimate for estimate in estimates if estimate[1] <= cap]
            defects, effort, project = min(eligible)
            print(f"  With no supplied scope or budget, assumed {target:,.1f} thousand lines "
                  f"(the median of the high-reliability projects) and a cap of {cap:,.0f} "
                  "staff-months (the median of the scaled effort estimates).")
            print(f"  Scaled effort and defects in direct proportion to size for "
                  f"{len(estimates)} similarly sized projects. Of the {len(eligible)} under "
                  "or at the cap, this setup had the lowest estimated defect count.")
            print(f"  At the assumed scope, about {defects:,.0f} recorded defects and "
                  f"{effort:,.0f} staff-months.")
            describe(project, profiles, reviewed)
            print("  Treat this as a planning analogue. The historical counts do not "
                  "identify defects present at launch or establish flight readiness.")
        else:
            print("  No similarly sized project reviewed had both effort and defect results.")
    else:
        print("  No high-reliability projects had a usable size.")

    print(f"\nSimulated opening effort and defect results for {len(reviewed)} of {len(profiles)} "
          "project records across both decisions. Best choices may exist in unopened files.")


if __name__ == "__main__":
    main()
