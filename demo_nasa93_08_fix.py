"""Find small, historically observed upgrades for two NASA93 planning examples."""

import csv
from math import ceil
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
RANK = {rating: index for index, rating in enumerate(RATINGS)}
ADJUSTABLE = {
    "pmat": "development process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "experience in the application domain",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
BUDGET = 720


def parse(name, raw):
    raw = raw.strip()
    if raw in {"", "?"}:
        return None
    return float(raw) if name[0].isupper() else raw


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        context = [
            name for name in reader.fieldnames
            if not name.endswith(("X", "+", "-")) and name not in ADJUSTABLE
        ]
        projects = [
            {name: parse(name, raw) for name, raw in row.items()
             if not name.endswith("X") or name == "idX"}
            for row in reader
        ]
    # Retain the ID only as a display label and to select the demo cases.
    return [row for row in projects if row[SIZE] and row[SIZE] > 0], context


def find_upgrade(project, projects, context, goal, ceiling, effort_ceiling):
    candidates = []
    for other in projects:
        if not 0.5 <= other[SIZE] / project[SIZE] <= 2:
            continue
        if any(project[name] is None or project[name] != other[name] for name in context):
            continue
        if any(row[name] not in RANK for row in (project, other) for name in ADJUSTABLE):
            continue
        steps = {name: RANK[other[name]] - RANK[project[name]] for name in ADJUSTABLE}
        changes = [name for name, step in steps.items() if step > 0]
        if not changes or min(steps.values()) < 0:
            continue
        if other[goal] is None or other[EFFORT] is None:
            continue
        scale = project[SIZE] / other[SIZE]
        if other[goal] * scale <= ceiling and other[EFFORT] * scale <= effort_ceiling:
            # Prefer fewer fields, then fewer rating steps, then a closer project size.
            score = len(changes), sum(steps.values()), abs(other[SIZE] - project[SIZE])
            candidates.append((score, other, changes))
    return min(candidates, key=lambda candidate: candidate[0], default=None)


def show_upgrade(project, result):
    if result is None:
        print("No comparable historical upgrade met the target.")
        return
    (fields, steps, _), other, changes = result
    scale = project[SIZE] / other[SIZE]
    rating_label = "rating" if fields == 1 else "ratings"
    print(f"Smallest qualifying upgrade ({fields} {rating_label}, {steps} total steps):")
    for name in changes:
        print(f"  Raise {ADJUSTABLE[name]} from {RATINGS[project[name]]} "
              f"to {RATINGS[other[name]]}.")
    print(f"Historical comparison: project {other['idX']} ({other[SIZE]:g} thousand lines).")
    estimate = f"{other[EFFORT] * scale:,.1f} staff-months"
    if other[DEFECTS] is not None:
        estimate += f" and about {other[DEFECTS] * scale:,.0f} defects"
    print(f"At the example's size, that project's results translate to {estimate}.")


def main():
    projects, context = read_projects()
    by_id = {row["idX"]: row for row in projects}

    proposal = by_id["53"]
    print("1. What is the smallest change that would bring the proposal within budget?")
    print(f"Example proposal (project 53): {proposal[SIZE]:g} thousand lines, "
          f"{proposal[EFFORT]:,.0f} staff-months of baseline effort, and an assumed "
          f"cap of {BUDGET:,} staff-months.")
    show_upgrade(proposal, find_upgrade(proposal, projects, context, EFFORT, BUDGET, BUDGET))

    team = by_id["16"]
    rates = sorted(row[DEFECTS] / row[SIZE] for row in projects if row[DEFECTS] is not None)
    best_rate = rates[ceil(len(rates) / 4) - 1]
    print("\n2. What is the cheapest change that would match our best teams on defects?")
    print(f"Example team (project 16): {team[DEFECTS]:,.0f} defects over "
          f"{team[SIZE]:g} thousand lines. The target is at most "
          f"{best_rate * team[SIZE]:,.0f} defects at that size "
          f"(the lowest-defect quarter, measured per thousand lines), with effort "
          f"at or below the original {team[EFFORT]:,.0f} staff-months.")
    show_upgrade(team, find_upgrade(
        team, projects, context, DEFECTS, best_rate * team[SIZE], team[EFFORT]
    ))

    print("\nEach comparison matches the other recorded project ratings and uses a project "
          "between half and twice the example's size. Effort and defects are scaled by "
          "lines of code. The file has no implementation prices, so cost is approximated "
          "by the number of ratings changed, then the total steps on the rating scale. "
          "Each result is based on one historical comparison and gives an estimate "
          "to validate before committing staff or budget.")


if __name__ == "__main__":
    main()
