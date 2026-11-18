"""Screen NASA93 records and compare their effort with similar projects."""

import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
MEASURES = (SIZE, EFFORT, DEFECTS)
PEER_COUNT = 5
MIN_PEERS = 3


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames
                   if not name[0].isupper() and not name.endswith(("X", "+", "-"))]
        projects = [{key: value.strip() for key, value in row.items()} for row in reader]
    return projects, [name for name in columns
                      if len({row[name] for row in projects} - {"?"}) > 1]


def screen_values(projects):
    issues = []
    for row in projects:
        for name in MEASURES:
            raw = row[name]
            value = None
            if raw != "?":
                try:
                    value = float(raw)
                except ValueError:
                    pass
                if (value is None or not math.isfinite(value) or value < 0
                        or (name != DEFECTS and value == 0)
                        or (name == DEFECTS and not value.is_integer())):
                    issues.append(f"Project {row['idX']}: check {name[:-1]} value {raw!r}.")
                    value = None
            row[name] = value
    return issues


def find_peers(project, projects, drivers):
    candidates = []
    for other in projects:
        if other is project or other[SIZE] is None:
            continue
        size_gap = abs(math.log2(other[SIZE]) - math.log2(project[SIZE]))
        if size_gap > 1:
            continue
        known = [name for name in drivers if "?" not in (project[name], other[name])]
        if len(known) * 2 < len(drivers):
            continue
        mismatch = sum(project[name] != other[name] for name in known) / max(1, len(known))
        candidates.append((size_gap + mismatch, other["idX"], other))
    return [row for _, _, row in sorted(candidates, key=lambda item: item[:2])]


def compare(project, candidates, measure):
    peers = [row for row in candidates if row[measure] is not None][:PEER_COUNT]
    actual = project[measure]
    if actual is None or len(peers) < MIN_PEERS:
        return None
    expected = median(row[measure] * (project[SIZE] / row[SIZE]) for row in peers)
    return actual, expected, ", ".join(row["idX"] for row in peers)


def show_comparison(project_id, result, units):
    actual, expected, peers = result
    if expected == 0:
        difference = "no positive peer baseline"
    elif actual == 0:
        difference = "zero recorded"
    elif actual >= expected:
        difference = f"{actual / expected:.1f}x the peer baseline"
    else:
        difference = f"{actual / expected:.0%} of the peer baseline"
    return (f"Project {project_id}: {actual:,.1f} vs. {expected:,.1f} {units} "
            f"({difference}; peers {peers}).")


def typo_candidates(results):
    """Require both a large gap and an extreme log ratio across projects."""
    ratios = [math.log(actual / expected) for actual, expected, _ in results.values()
              if actual > 0 and expected > 0]
    if not ratios:
        return []
    center = median(ratios)
    spread = 1.4826 * median(abs(ratio - center) for ratio in ratios)
    return [project_id for project_id, (actual, expected, _) in results.items()
            if actual > 0 and expected > 0
            and abs(math.log(actual / expected)) >= math.log(4)
            and abs(math.log(actual / expected) - center) > 3.5 * spread]


def main():
    projects, drivers = read_projects()
    issues = screen_values(projects)
    comparisons = {EFFORT: {}, DEFECTS: {}}
    for project in projects:
        if project[SIZE] is None:
            continue
        candidates = find_peers(project, projects, drivers)
        for measure, results in comparisons.items():
            result = compare(project, candidates, measure)
            if result is not None:
                results[project["idX"]] = result

    print(f"NASA93 review of {len(projects)} projects")
    print("Each project is compared with up to five others within half to twice its code size.")
    print("Peers are ranked by code size and matching project ratings such as complexity and")
    print("team capability. The baseline is the median after scaling each peer to the")
    print("project's code size. Each comparison needs at least three usable peers.")

    print("\n1. Records to check against the source")
    print("Invalid values and extreme effort or defect gaps are flagged for verification.")
    print("A peer gap must be at least fourfold and unusually large across the dataset.")
    print("A genuine project difference can also trigger this check.")
    flags = list(issues)
    for measure, units in ((EFFORT, "staff-months"), (DEFECTS, "defects")):
        for project_id in typo_candidates(comparisons[measure]):
            project = next(row for row in projects if row["idX"] == project_id)
            detail = show_comparison(project_id, comparisons[measure][project_id], units)
            flags.append(f"{detail} Code size: {project[SIZE]:g} thousand lines.")
    for flag in flags or ["No records met the verification criteria."]:
        print(f"  {flag}")

    effort = comparisons[EFFORT]
    print(f"\n2. Unusually high or low effort ({len(effort)} projects with usable comparisons)")
    print("Shown when recorded effort is at least twice or at most half the peer baseline.")
    for label, select, descending in (
        ("Higher effort", lambda ratio: ratio >= 2, True),
        ("Lower effort", lambda ratio: ratio <= 0.5, False),
    ):
        ranked = [(actual / expected, project_id)
                  for project_id, (actual, expected, _) in effort.items()
                  if expected > 0 and select(actual / expected)]
        print(f"\n{label} ({len(ranked)})")
        for _, project_id in sorted(ranked, reverse=descending):
            print(f"  {show_comparison(project_id, effort[project_id], 'staff-months')}")
        if not ranked:
            print("  No projects met this threshold.")
    skipped = [row["idX"] for row in projects if row["idX"] not in effort]
    if skipped:
        print(f"\nToo few usable peers or missing size or effort for projects {', '.join(skipped)}.")


if __name__ == "__main__":
    main()
