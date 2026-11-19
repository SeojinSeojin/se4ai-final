"""Review NASA93 effort records and compare projects with similar work."""
import csv
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
PEER_COUNT = 5
PEER_FACTOR = 2
REVIEW_FACTOR = 5
REVIEW_SIGMAS = 4


def read_projects():
    with DATA.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        headers = [cell.strip() for cell in next(reader)]
        drivers = [
            name for name in headers
            if name[0].islower() and not name.endswith(("X", "+", "-"))
        ]
        projects = []
        for cells in reader:
            project = {}
            problems = []
            for name, cell in zip(headers, cells, strict=True):
                value = cell.strip()
                if value == "?":
                    value = None
                elif name[0].isupper() and not name.endswith("X"):
                    try:
                        value = float(value)
                        if not math.isfinite(value):
                            raise ValueError
                    except ValueError:
                        problems.append(f"{name[:-1]} has an invalid number ({cell.strip()!r})")
                        value = None
                project[name] = value
            for name, label, minimum in (
                (SIZE, "Code size", 0),
                (EFFORT, "Effort", 0),
                (DEFECTS, "Defects", -1),
            ):
                value = project[name]
                if value is not None and (value <= minimum or (name == DEFECTS and
                                                               (value < 0 or not value.is_integer()))):
                    problems.append(f"{label} has an invalid value ({value:g})")
                    project[name] = None
            project["problems"] = problems
            projects.append(project)
    return projects, drivers


def fit_size_curve(projects):
    """Fit log effort versus log size using median pairwise slopes."""
    points = [(math.log(p[SIZE]), math.log(p[EFFORT])) for p in projects]
    slopes = [
        (y2 - y1) / (x2 - x1)
        for i, (x1, y1) in enumerate(points)
        for x2, y2 in points[i + 1:]
        if x1 != x2
    ]
    slope = median(slopes) if slopes else 1.0
    intercept = median(y - slope * x for x, y in points)
    residuals = [y - (intercept + slope * x) for x, y in points]
    spread = 1.4826 * median(abs(residual) for residual in residuals)
    return slope, intercept, spread


def peer_distance(project, other, drivers):
    # A doubling in code size adds one distance unit, as does changing
    # all the recorded driver ratings. Missing ratings supply no match evidence.
    known = [
        (project[name], other[name]) for name in drivers
        if project[name] is not None and other[name] is not None
    ]
    mismatch = sum(a != b for a, b in known) / len(known) if known else 1.0
    return abs(math.log2(project[SIZE] / other[SIZE])) + mismatch


def describe(project):
    return (f"Project {project['idX']} ({project[SIZE]:g} KLOC, "
            f"{project[EFFORT]:g} staff-months)")


def main():
    projects, drivers = read_projects()
    usable = [p for p in projects if p[SIZE] is not None and p[EFFORT] is not None]

    print(f"NASA93 effort review ({len(projects)} projects)")
    print("KLOC means thousands of lines of code.")
    print("\n1. Records to check for possible entry errors")
    print("The size check flags effort at least fivefold above or below the typical")
    print("effort for that code size and more than four robust spreads from the fit.")
    print("Check flagged values against the project records before correcting them.")

    flagged = set()
    for project in projects:
        if project["problems"]:
            flagged.add(project["idX"])
            print(f"  Project {project['idX']}: " + "; ".join(project["problems"]))
    if len(usable) >= 3:
        for project in usable:
            reference = [p for p in usable if p is not project]
            slope, intercept, spread = fit_size_curve(reference)
            expected = math.exp(intercept + slope * math.log(project[SIZE]))
            gap = math.log(project[EFFORT] / expected)
            if abs(gap) >= math.log(REVIEW_FACTOR) and abs(gap) > REVIEW_SIGMAS * spread:
                flagged.add(project["idX"])
                print(f"  {describe(project)}. Typical for that size: {expected:.1f} "
                      "staff-months.")
    if not flagged:
        print("  No records met the entry-error screen.")

    print("\n2. Projects with substantially higher or lower effort than similar projects")
    print("Each comparison uses the five closest projects by code size and project")
    print("ratings, such as complexity and team capability. The benchmark is their")
    print("median effort after adjusting for code size. A difference of at least")
    print("twofold is shown. The benchmark pool excludes records flagged above.")
    pool = [p for p in usable if p["idX"] not in flagged]
    if len(pool) < PEER_COUNT + 1:
        print("  Too few complete, unflagged records for five-peer comparisons.")
        return

    comparisons = []
    for project in usable:
        candidates = [p for p in pool if p is not project]
        peers = sorted(candidates, key=lambda p: peer_distance(project, p, drivers))[:PEER_COUNT]
        slope, _, _ = fit_size_curve(candidates)
        expected = median(
            p[EFFORT] * (project[SIZE] / p[SIZE]) ** slope for p in peers
        )
        comparisons.append((project[EFFORT] / expected, project, expected, peers))

    for higher in (True, False):
        print("\n  Higher effort" if higher else "\n  Lower effort")
        matches = [
            item for item in comparisons
            if (item[0] >= PEER_FACTOR if higher else item[0] <= 1 / PEER_FACTOR)
        ]
        if not matches:
            print("    No projects met the twofold cutoff.")
        for ratio, project, expected, peers in sorted(
            matches, key=lambda item: item[0], reverse=higher
        ):
            peer_ids = ", ".join(p["idX"] for p in peers)
            review = " [check source record]" if project["idX"] in flagged else ""
            print(f"    {describe(project)}: {ratio:.2f}x peer effort "
                  f"({expected:.1f} staff-months, peers {peer_ids}){review}.")
    if len(usable) < len(projects):
        print(f"\n  {len(projects) - len(usable)} project(s) lacked usable size or effort.")


if __name__ == "__main__":
    main()
