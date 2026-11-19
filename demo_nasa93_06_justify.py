"""Explain a NASA software budget screen using historical analogues."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
NEIGHBORS = 7
LABELS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol acap "
    "pcap pcon apex plex ltex tool site sced".split(),
    (
        "similar work done before", "development flexibility",
        "architecture and risk resolution", "team cohesion", "process maturity",
        "required software reliability", "database size", "software complexity",
        "required reuse", "documentation requirements", "execution time constraints",
        "memory constraints", "platform volatility", "analyst capability",
        "programmer capability", "staff continuity", "application experience",
        "platform experience", "language and tool experience", "software tools",
        "multisite coordination", "schedule pressure",
    ),
))
RATINGS = dict(zip("vl l n h vh xh".split(),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))


def load_projects(path):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        features = [name for name in reader.fieldnames if not name.endswith(("+", "-", "X"))]
        projects = [
            {
                name: None if value.strip() == "?" else
                float(value) if name[0].isupper() else value.strip()
                for name, value in row.items()
            }
            for row in reader
        ]
    return features, projects


def distance(proposal, project, features, ranges):
    gaps = []
    for name in features:
        left, right = proposal[name], project[name]
        if left is None or right is None:
            continue
        if name in ranges:
            gaps.append(min(1, abs(left - right) / ranges[name]))
        else:
            gaps.append(float(left != right))
    return sum(gaps) / len(gaps) if gaps else math.inf


def analogues(proposal, history, features, ranges):
    ranked = sorted(
        ((distance(proposal, project, features, ranges), project)
         for project in history),
        key=lambda match: match[0],
    )
    comparable = [match for match in ranked if math.isfinite(match[0])]
    if not comparable:
        return []
    cutoff = comparable[min(NEIGHBORS, len(comparable)) - 1][0]
    return [match for match in comparable if match[0] <= cutoff]


def upper_third_cutoff(values):
    ordered = sorted(values)
    return ordered[math.ceil(2 * len(ordered) / 3) - 1]


def estimates(matches):
    return tuple(median(project[goal] for _, project in matches)
                 for goal in ("Effort-", "Defects-"))


def effort_comparisons(proposal, effort, history, features, ranges):
    comparisons = []
    for name in features:
        if name not in LABELS or proposal[name] is None:
            continue
        counts = Counter(project[name] for project in history if project[name] is not None)
        typical, _ = counts.most_common(1)[0]
        if proposal[name] == typical:
            continue
        changed = {**proposal, name: typical}
        matches = analogues(changed, history, features, ranges)
        alternative, _ = estimates(matches)
        if alternative < effort:
            comparisons.append((effort - alternative, name, typical, alternative))
    return sorted(comparisons, reverse=True)


def main():
    features, projects = load_projects(DATA)
    # Reserve every fifth record as a possible proposal. Use reference outcomes
    # to score the examples, without consulting the held-back outcomes.
    history = [project for index, project in enumerate(projects, 1)
               if index % 5 and all(project[name] is not None
                                    for name in ("Effort-", "Defects-"))]
    proposals = [project for index, project in enumerate(projects, 1) if index % 5 == 0]
    ranges = {}
    for name in features:
        if name[0].isupper():
            observed = [project[name] for project in history if project[name] is not None]
            ranges[name] = (max(observed) - min(observed) or 1) if observed else 1

    effort_limit = upper_third_cutoff([project["Effort-"] for project in history])
    defect_limit = upper_third_cutoff([project["Defects-"] for project in history])
    screened = []
    for proposal in proposals:
        matches = analogues(proposal, history, features, ranges)
        if matches:
            effort, defects = estimates(matches)
            score = min(effort / effort_limit, defects / defect_limit)
            screened.append((score, proposal, matches, effort, defects))
    score, proposal, matches, effort, defects = max(screened, key=lambda result: result[0])

    print(f"NASA software budget review | example proposal {proposal['idX']}")
    print(f"Why this looks expensive: about {effort:,.1f} staff-months, compared with")
    print(f"{effort_limit:,.1f} at the cutoff for the highest third of the {len(history)} reference projects.")
    print(f"That estimate is the median actual effort of the {len(matches)} closest projects.")
    comparisons = effort_comparisons(proposal, effort, history, features, ranges)
    if comparisons:
        print("These ratings had the largest effects on which past projects we matched.")
        for _, name, typical, alternative in comparisons[:3]:
            print(f"  - {LABELS[name].capitalize()} is rated {RATINGS[proposal[name]]}. "
                  f"Using the usual historical rating ({RATINGS[typical]}) instead,")
            print(f"    with all other proposal ratings held fixed, gives a median of "
                  f"{alternative:,.1f} staff-months.")
        print("These comparisons show what drives the estimate. Actual savings are unknown.")
    else:
        print("Changing individual ratings to their usual historical values did not lower the estimate.")

    print()
    recommendation = "Reject as submitted" if score > 1 else "Pass this screen"
    print(f"Budget recommendation: {recommendation}.")
    print(f"Estimated defects: {defects:,.0f}, versus {defect_limit:,.0f} at the cutoff for the highest third of historical defect counts.")
    print("For this demo, reject when both estimates exceed the cutoff for the highest third")
    print("of their respective historical outcomes.")
    print("Closest past projects and their actual outcomes, closest first:")
    print(f"{'Project':>7} {'Rating gap':>12} {'Staff-months':>14} {'Defects':>10} {'KLOC':>9}")
    for gap, project in matches:
        size = project["Kloc+"]
        size_label = "unknown" if size is None else f"{size:,.2f}"
        print(f"{project['idX']:>7} {gap:>11.1%} {project['Effort-']:>14,.1f} "
              f"{project['Defects-']:>10,.0f} {size_label:>9}")
    print("The rating gap is the share of available ratings that differ. "
          "Smaller gaps mean closer matches.")
    print("All ties at the seventh match are included. Delivered size (KLOC) is shown for context.")
    print("Matching uses proposal ratings only. The example was chosen for high estimated risk")
    print("among held-back records, with its actual effort and defects kept out of the screen.")


if __name__ == "__main__":
    main()
