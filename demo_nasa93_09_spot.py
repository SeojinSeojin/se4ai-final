"""Screen NASA93 records and compare staff-months with similar projects."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEERS = 7
FOLD = 2
REVIEW_SCORE = 3.5


def read_projects():
    with DATA.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        ratings = [name for name in reader.fieldnames
                   if not name[0].isupper() and not name.endswith(("X", "+", "-"))]
        projects = []
        for row in reader:
            project = {}
            for name, value in row.items():
                value = value.strip()
                if value in ("", "?"):
                    project[name] = None
                elif name[0].isupper() and not name.endswith("X"):
                    try:
                        number = float(value)
                        project[name] = number if math.isfinite(number) else None
                    except ValueError:
                        project[name] = None
                else:
                    project[name] = value
            project["line"] = reader.line_num
            projects.append(project)
    return projects, ratings


def label(project):
    return f"Project {project['idX']} (CSV line {project['line']})"


def valid(project, column, minimum):
    return project[column] is not None and project[column] >= minimum


def screen_rates(projects, column, minimum):
    """Use the median and median absolute deviation of log rates."""
    rates = [
        (p, math.log(p[column] / p[SIZE]))
        for p in projects
        if valid(p, SIZE, 1e-12) and valid(p, column, minimum) and p[column] > 0
    ]
    if not rates:
        return []
    center = median(rate for _, rate in rates)
    spread = 1.4826 * median(abs(rate - center) for _, rate in rates)
    if spread == 0:
        return []
    return [
        (p, math.exp(rate), math.exp(center))
        for p, rate in rates if abs(rate - center) / spread >= REVIEW_SCORE
    ]


def distance(project, peer, ratings):
    size_gap = abs(math.log2(project[SIZE] / peer[SIZE]))
    pairs = [(project[name], peer[name]) for name in ratings
             if project[name] is not None and peer[name] is not None]
    mismatch = sum(left != right for left, right in pairs) / len(pairs) if pairs else 1
    return size_gap + 2 * mismatch


def main():
    projects, ratings = read_projects()
    counts = Counter(p["idX"] for p in projects)
    print(f"NASA93 project review | {len(projects)} records")
    print("\n1. Records to check against the source")
    print("Unusual values can be real. Verify the recorded size, units and totals before correcting them.")
    flagged = False
    for p in projects:
        issues = []
        if p["idX"] is None:
            issues.append("missing project ID")
        elif counts[p["idX"]] > 1:
            issues.append("duplicate project ID")
        for column, title, minimum in (
            (SIZE, "size", 1e-12), (EFFORT, "effort", 1e-12), (DEFECTS, "defect count", 0)
        ):
            if not valid(p, column, minimum):
                issues.append(f"missing or invalid {title}")
        if issues:
            print(f"  {label(p)} — {', '.join(issues)}.")
            flagged = True
    for column, units, minimum in (
        (EFFORT, "staff-months", 1e-12), (DEFECTS, "defects", 0)
    ):
        for p, rate, usual in screen_rates(projects, column, minimum):
            print(f"  {label(p)} — {p[column]:,.1f} {units} for {p[SIZE]:g} thousand "
                  f"lines of code ({rate:,.1f} per thousand vs {usual:,.1f} typically).")
            flagged = True
    if not flagged:
        print("  No records met the review criteria.")

    print("\n2. Projects that used much more or much less effort than peers")
    print(f"Peers are the {PEERS} closest other projects by code size and project ratings.")
    print("Expected effort is the median peer effort per thousand lines, scaled to the project's size.")
    print(f"Listed projects used at least {FOLD} times or at most 1/{FOLD} of expected effort.")
    print("Comparisons use recorded values, including any records listed for source review.")
    eligible = [p for p in projects if valid(p, SIZE, 1e-12) and valid(p, EFFORT, 1e-12)]
    print(f"Compared {len(eligible) if len(eligible) > 1 else 0} of {len(projects)} records.")
    results = []
    for p in eligible:
        peers = sorted(
            (peer for peer in eligible if peer is not p and peer["idX"] != p["idX"]),
            key=lambda peer: distance(p, peer, ratings),
        )[:PEERS]
        if not peers:
            continue
        expected = p[SIZE] * median(peer[EFFORT] / peer[SIZE] for peer in peers)
        results.append((p[EFFORT] / expected, expected, p, peers))

    for title, higher in (("Much more effort", True), ("Much less effort", False)):
        print(f"\n{title}")
        selected = [r for r in results if (r[0] >= FOLD if higher else r[0] <= 1 / FOLD)]
        for ratio, expected, p, peers in sorted(selected, key=lambda r: r[0], reverse=higher):
            peer_ids = ", ".join(
                f"{peer['idX']} (line {peer['line']})" if counts[peer["idX"]] > 1
                else str(peer["idX"]) for peer in peers
            )
            print(f"  {label(p)} — {p[EFFORT]:,.1f} actual vs {expected:,.1f} expected "
                  f"staff-months ({ratio:.2f}× expected). Peers: {peer_ids}.")
        if not selected:
            print("  None met the cutoff.")


if __name__ == "__main__":
    main()
