"""Explain an effort forecast and a screening decision using NASA93 projects."""

import csv
from math import log2
from pathlib import Path
from statistics import mean, median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEER_COUNT = 5
LABELS = {
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "relative database size",
    "cplx": "software complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraints",
    "stor": "memory constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "required development schedule",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))


def load_projects():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        inputs = [name for name in headers if not name.endswith(("+", "-", "X"))]
        projects = []
        for values in reader:
            if not values:
                continue
            raw = dict(zip(headers, map(str.strip, values)))
            project = {}
            for name in headers:
                if name.endswith("X"):
                    continue
                value = raw[name]
                project[name] = (
                    None if value in {"", "?"} else
                    float(value) if name[0].isupper() else value
                )
            projects.append((raw["idX"], project))
    return inputs, projects


def size_gap(proposal, project):
    return abs(log2(proposal[SIZE] / project[SIZE]))


def closest(proposal, history, inputs, spans):
    def distance(item):
        _, project = item
        gaps = []
        for name in inputs:
            left, right = proposal[name], project[name]
            if left is None or right is None:
                gaps.append(1)
            elif name[0].isupper():
                gaps.append(min(1, abs(left - right) / spans[name]))
            else:
                gaps.append(float(left != right))
        # A twofold size difference costs as much as disagreeing on all ratings.
        return size_gap(proposal, project) + mean(gaps)

    return sorted(history, key=distance)[:PEER_COUNT]


def rate(peers, outcome):
    return median(project[outcome] / project[SIZE] for _, project in peers)


def main():
    inputs, projects = load_projects()
    # Use every fifth row as a stand-in proposal and hide both outcomes.
    proposals = [(identifier, {key: value for key, value in row.items()
                              if key not in {EFFORT, DEFECTS}})
                 for identifier, row in projects[4::5] if (row[SIZE] or 0) > 0]
    history = [(identifier, row) for index, (identifier, row) in enumerate(projects, 1)
               if index % 5 and (row[SIZE] or 0) > 0
               and row[EFFORT] is not None and row[DEFECTS] is not None]
    spans = {}
    for name in inputs:
        if name[0].isupper():
            values = [row[name] for _, row in history if row[name] is not None]
            spans[name] = (max(values) - min(values) if values else 0) or 1

    effort_limit = quantiles([row[EFFORT] for _, row in history],
                             n=4, method="inclusive")[2]
    defect_limit = quantiles([row[DEFECTS] for _, row in history],
                             n=4, method="inclusive")[2]
    assessments = []
    for identifier, proposal in proposals:
        peers = closest(proposal, history, inputs, spans)
        effort = proposal[SIZE] * rate(peers, EFFORT)
        assessments.append((effort, rate(peers, DEFECTS), identifier, proposal, peers))

    print("NASA software budget review")
    print(f"Every fifth record supplies a mock proposal. Its actual effort and defects")
    print(f"are hidden. The other {len(history)} eligible projects supply the estimates.")
    print("Code size stands in for planned scope. Matches use size and project ratings,")
    print("with equal weight per rating. Missing ratings count as mismatches.")
    print("Estimates use the middle effort and defect rates of the five closest projects.")

    rejected = [item for item in assessments
                if item[0] > effort_limit and item[1] * item[3][SIZE] > defect_limit]
    effort, defect_rate, identifier, proposal, peers = max(
        rejected or assessments, key=lambda item: item[0])
    size = proposal[SIZE]
    size_peers = sorted(history, key=lambda item: size_gap(proposal, item[1]))[:PEER_COUNT]
    size_estimate = size * rate(size_peers, EFFORT)

    print(f"\n1. Why proposal {identifier} looks expensive")
    print(f"   For {size:,.1f} thousand lines of code, plan for about {effort:,.0f} staff-months.")
    print(f"   The closest projects used a middle rate of {effort / size:,.1f} staff-months")
    print(f"   per thousand lines. Using size alone gives about {size_estimate:,.0f} staff-months.")
    print(f"   A typical past project had {median(row[SIZE] for _, row in history):,.1f} thousand lines.")
    shared = []
    for name in inputs:
        value = proposal[name]
        if value not in RATINGS or value == "n":
            continue
        count = sum(row[name] == value for _, row in peers)
        size_count = sum(row[name] == value for _, row in size_peers)
        if count >= 3 and count > size_count:
            shared.append((count - size_count, name, value, count, size_count))
    if effort == size_estimate:
        print("   Scope drives this estimate. Adding the ratings gives the same forecast.")
    if shared:
        print("   Ratings that the closest projects shared more often than size-only matches:")
        for _, name, value, count, size_count in sorted(shared, reverse=True)[:3]:
            print(f"   - {RATINGS[value].capitalize()} {LABELS.get(name, name)} "
                  f"({count} of 5 versus {size_count} of 5).")
        print("   These ratings help explain the choice of projects for comparison.")

    print(f"\n2. Funding decision for proposal {identifier}")
    print("   Example rule: reject as submitted if both forecasts exceed the historical")
    print(f"   upper-quartile cutoffs of {effort_limit:,.0f} staff-months and "
          f"{defect_limit:,.0f} recorded defects.")
    print(f"   Recommendation: {'reject as submitted' if rejected else 'no rejection under this rule'}.")
    print(f"   Forecast: {effort:,.0f} staff-months and about {size * defect_rate:,.0f} recorded")
    print(f"   defects ({defect_rate:,.1f} per thousand lines).")
    print("   Closest past projects in order of similarity, with recorded outcomes:")
    for peer_id, row in peers:
        matches = sum(proposal[name] is not None and proposal[name] == row[name]
                      for name in inputs)
        print(f"   - Project {peer_id}: {row[SIZE]:,.1f} thousand lines, "
              f"{row[EFFORT]:,.1f} staff-months, {row[DEFECTS]:,.0f} defects "
              f"({row[DEFECTS] / row[SIZE]:,.1f} per thousand lines). "
              f"{matches} of {len(inputs)} ratings match.")
    print("   The file records effort and defects. Approved budgets and the timing of")
    print("   defect discovery are unavailable.")


if __name__ == "__main__":
    main()
