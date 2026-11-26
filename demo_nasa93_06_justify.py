"""Demonstrate an auditable budget review using historical NASA93 projects."""

import csv
from math import log
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEER_COUNT = 5

MATCH_EXAMPLES = {
    "cplx": "software complexity",
    "rely": "required reliability",
    "acap": "analyst capability",
    "pcap": "programmer capability",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def read_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # Treat proposal size as a known scope input despite its MOOT goal marker.
        factors = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        projects = []
        for row in reader:
            project = {"id": row["idX"].strip()}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                project[name] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            projects.append(project)
    return projects, factors


def nearest(proposal, archive, factors):
    sizes = [project[SIZE] for project in archive]
    size_span = log(max(sizes) / min(sizes)) or 1
    numeric_spans = {}
    for name in factors:
        if name[0].isupper():
            values = [project[name] for project in archive if project[name] is not None]
            numeric_spans[name] = max(values) - min(values) if values else 0

    ranked = []
    for peer in archive:
        pairs = [
            name for name in factors
            if proposal[name] is not None and peer[name] is not None
        ]
        if not pairs:
            continue
        gaps = []
        for name in pairs:
            if name in numeric_spans:
                span = numeric_spans[name]
                gap = abs(proposal[name] - peer[name])
                gaps.append(min(gap / span, 1) if span else float(gap != 0))
            else:
                gaps.append(float(proposal[name] != peer[name]))
        size_gap = min(abs(log(proposal[SIZE] / peer[SIZE])) / size_span, 1)
        distance = (size_gap + sum(gaps) / len(gaps)) / 2
        ranked.append((distance, -len(pairs), peer["id"], peer, pairs))
    return sorted(ranked, key=lambda item: item[:3])[:PEER_COUNT]


def rate(projects, outcome):
    return median(project[outcome] / project[SIZE] for project in projects)


def main():
    projects, factors = read_projects()
    history = [
        project for project in projects
        if project[SIZE] is not None and project[SIZE] > 0
        and project[EFFORT] is not None and project[DEFECTS] is not None
    ]
    for proposal in projects:
        size = proposal[SIZE]
        if size is None or size <= 0:
            continue
        archive = [peer for peer in history if peer is not proposal]
        matches = nearest(proposal, archive, factors)
        if len(matches) < PEER_COUNT:
            continue
        peers = [match[3] for match in matches]
        effort_rate = rate(peers, EFFORT)
        effort = size * effort_rate
        defects = size * rate(peers, DEFECTS)
        effort_limit = quantiles([peer[EFFORT] for peer in archive], method="inclusive")[2]
        defect_limit = quantiles([peer[DEFECTS] for peer in archive], method="inclusive")[2]
        if effort > effort_limit and defects > defect_limit:
            break
    else:
        print("No example exceeded both review thresholds with five comparable projects.")
        return

    typical_effort = median(peer[EFFORT] for peer in archive)
    archive_rate = rate(archive, EFFORT)
    typical_size = median(peer[SIZE] for peer in archive)
    print(f"NASA93 budget review | Historical project {proposal['id']} treated as a new proposal")
    print("The proposal's recorded effort and defects were kept out of the estimate and decision.")
    print()
    print("Why do we expect this project to be expensive?")
    print(f"  We estimate {effort:,.0f} staff-months. The typical project in the archive")
    print(f"  took {typical_effort:,.0f} staff-months (median). This proposal calls for")
    print(f"  {size:,.1f} thousand lines of code, versus {typical_size:,.1f} thousand for")
    print("  the median past project. At the archive's typical effort per")
    print(f"  thousand lines ({archive_rate:,.1f} staff-months), that scope would take")
    print(f"  about {size * archive_rate:,.0f} staff-months.")
    print(f"  The five closest projects typically took {effort_rate:,.1f} staff-months")
    print("  per thousand lines. We applied that rate to the proposed scope.")
    print("  We gave code size and the set of project ratings equal weight in finding")
    print("  peers. Size is compared proportionally and ratings by whether they match.")
    print()
    print("Recommendation: reject the proposal as submitted.")
    print(f"  The estimates are {effort:,.0f} staff-months and about {defects:,.0f} defects.")
    print("  This demo recommends rejection when both estimates exceed the archive's")
    print(f"  75th-percentile outcomes ({effort_limit:,.0f} staff-months and")
    print(f"  {defect_limit:,.0f} defects). These are illustrative review thresholds.")
    print("  Both estimates use the median outcome per thousand lines across the five peers.")
    print()
    print("Closest past projects, in order, and their recorded outcomes")
    for _, _, _, peer, pairs in matches:
        shared = [name for name in pairs if proposal[name] == peer[name]]
        print(f"  Project {peer['id']}: {peer[SIZE]:,.1f} thousand lines, "
              f"{peer[EFFORT]:,.1f} staff-months, {peer[DEFECTS]:,.0f} defects.")
        examples = [name for name in MATCH_EXAMPLES if name in shared]
        detail = ", ".join(
            f"{MATCH_EXAMPLES[name]} ({RATINGS.get(peer[name], peer[name])})"
            for name in examples[:2]
        )
        print(f"    Same rating on {len(shared)} of {len(pairs)} comparable factors"
              f"{', including ' + detail if detail else ''}.")
    if proposal[EFFORT] is not None and proposal[DEFECTS] is not None:
        print()
        print(f"Historical outcome for this proposal: {proposal[EFFORT]:,.1f} staff-months "
              f"and {proposal[DEFECTS]:,.0f} recorded defects.")


if __name__ == "__main__":
    main()
