"""Rank historical outcomes and group projects by their recorded cost drivers."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = {
    "prec": "precedent", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size", "cplx": "product complexity",
    "ruse": "required reuse", "docu": "documentation",
    "time": "runtime constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite coordination rating", "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [name.strip() for name in next(reader)]
        projects = []
        for record, cells in enumerate(reader, start=1):
            project = {}
            for name, cell in zip(columns, cells):
                value = cell.strip()
                if value in {"", "?"}:
                    project[name] = None
                elif name[0].isupper():
                    project[name] = float(value)
                else:
                    project[name] = value
            project["record"] = record
            projects.append(project)
    id_counts = Counter(row["idX"] for row in projects)
    for row in projects:
        identifier = row["idX"] or "Missing ID"
        if id_counts[row["idX"]] > 1 or row["idX"] is None:
            identifier += f" (row {row['record']})"
        row["label"] = identifier
    return columns, projects


def ranges(projects, columns):
    result = {}
    for name in columns:
        if name[0].isupper():
            known = [row[name] for row in projects if row[name] is not None]
            if known:
                result[name] = (min(known), max(known))
    return result


def scaled(value, bounds):
    low, high = bounds
    return (value - low) / (high - low) if high > low else 0.0


def dominates(left, right):
    return all(a <= b for a, b in zip(left, right)) and left != right


def print_outcomes(projects, goals):
    complete = [row for row in projects if all(row[name] is not None for name in goals)]
    print("Which projects delivered the best trade-offs?")
    print("More code, fewer staff-months and fewer defects are better.")
    if not complete:
        print("No projects have all three recorded outcomes.")
        return
    bounds = ranges(complete, goals)
    losses = []
    for row in complete:
        scores = []
        for name in goals:
            score = scaled(row[name], bounds[name])
            scores.append(1 - score if name.endswith("+") else score)
        losses.append(tuple(scores))
    frontier = [
        (row, score) for row, score in zip(complete, losses)
        if not any(dominates(other, score) for other in losses)
    ]
    frontier.sort(key=lambda pair: (max(pair[1]), sum(pair[1])))
    print(f"{len(frontier)} of {len(complete)} comparable projects are on the frontier.")
    print("No other recorded project beats any of these on one measure")
    print("while matching or beating it on both remaining measures.")
    print("The first three are the balanced picks. They have the smallest worst")
    print("shortfall from the best observed outcome, after scaling each measure")
    print("to its observed range. The rest of the frontier follows in the same order.")
    print(f"{'Project':>14} {'KLOC':>9} {'Staff-months':>14} {'Defects':>9}  Selection")
    for rank, (row, _) in enumerate(frontier):
        label = "Balanced pick" if rank < 3 else ""
        print(f"{row['label']:>14} {row['Kloc+']:>9g} {row['Effort-']:>14g} "
              f"{row['Defects-']:>9g}  {label}")
    if len(complete) < len(projects):
        print(f"{len(projects) - len(complete)} projects had missing outcomes.")
    print("KLOC means thousands of lines of code.")


def driver_distance(left, right, drivers, bounds):
    differences = []
    for name in drivers:
        a, b = left[name], right[name]
        if a is None or b is None:
            continue
        if name in bounds:
            differences.append(abs(scaled(a, bounds[name]) - scaled(b, bounds[name])))
        else:
            differences.append(float(a != b))
    return sum(differences) / len(differences) if differences else 1.0


def find_representatives(distances, count):
    candidates = range(len(distances))

    def cost(representatives):
        return sum(min(row[i] for i in representatives) for row in distances)

    representatives = []
    for _ in range(count):
        best = min((i for i in candidates if i not in representatives),
                   key=lambda i: cost(representatives + [i]))
        representatives.append(best)
    while True:
        best_cost = cost(representatives)
        best_swap = None
        for position in range(count):
            for candidate in candidates:
                if candidate in representatives:
                    continue
                trial = representatives.copy()
                trial[position] = candidate
                trial_cost = cost(trial)
                if trial_cost < best_cost - 1e-12:
                    best_cost, best_swap = trial_cost, trial
        if best_swap is None:
            return representatives
        representatives = best_swap


def describe(values):
    if not values:
        return "no recorded values"
    return f"{median(values):,.4g} (range {min(values):,g} to {max(values):,g})"


def print_groups(projects, drivers):
    bounds = ranges(projects, drivers)
    distances = [
        [0.0 if i == j else driver_distance(left, right, drivers, bounds)
         for j, right in enumerate(projects)]
        for i, left in enumerate(projects)
    ]
    representatives = find_representatives(distances, min(4, len(projects)))
    groups = {i: [] for i in representatives}
    for i, row in enumerate(projects):
        nearest = min(representatives, key=lambda j: (distances[i][j], i != j, j))
        groups[nearest].append(row)

    print("\nFour project types for budget planning")
    print("Groups use recorded project ratings, with equal weight per available rating.")
    print("Size, effort and defects are summarized afterward. Use the historical median")
    print("and range as budget references for projects of comparable size.")
    for representative, members in groups.items():
        example = projects[representative]
        profile = []
        for name in drivers:
            value = example[name]
            if value is None:
                continue
            group_share = sum(row[name] == value for row in members) / len(members)
            overall_share = sum(row[name] == value for row in projects) / len(projects)
            if group_share > overall_share:
                label = f"{RATINGS.get(value, value)} {DRIVERS.get(name, name)}"
                profile.append((group_share - overall_share, label, group_share))
        profile.sort(reverse=True)
        title = " / ".join(label for _, label, _ in profile[:2])
        print(f"\n{title.capitalize() or 'Project rating profile'} "
              f"({len(members)} projects, representative #{example['label']})")
        for _, label, share in profile[:3]:
            print(f"  {label.capitalize()} occurs in {share:.0%} of this group.")
        for name, unit in (("Kloc+", "KLOC"), ("Effort-", "Staff-months"),
                           ("Defects-", "Defects")):
            values = [row[name] for row in members if row[name] is not None]
            print(f"  {unit + ' median':<20} {describe(values)}")
        print("  Project IDs          " + ", ".join(row["label"] for row in members))


def main():
    columns, projects = read_projects()
    goals = [name for name in columns if name.endswith(("+", "-"))]
    drivers = [name for name in columns if not name.endswith(("+", "-", "X"))]
    print(f"NASA software project history | {len(projects)} projects\n")
    print_outcomes(projects, goals)
    print_groups(projects, drivers)


if __name__ == "__main__":
    main()
