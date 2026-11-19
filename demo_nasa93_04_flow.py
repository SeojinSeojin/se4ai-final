"""Replay NASA93 proposals and check when their estimates settle."""

from itertools import groupby
from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import NEIGHBORS, neighbor_matches


TARGETS = ("Effort-", "Defects-")
LIMITS = (600, 4_000)
APPROVAL_MARGIN = .75
TOLERANCE = .20
CHECKS = 3


def estimates(names, history, proposals, features):
    for target in TARGETS:
        column = names.index(target)
        yield [
            median(row[column] for _, row in matches) if matches else None
            for _, _, matches in neighbor_matches(
                names, history, proposals, features, target
            )
        ]


def advice(size, forecast):
    if size == "?" or any(value is None for value in forecast):
        return "Question"
    if any(value > limit for value, limit in zip(forecast, LIMITS)):
        return "Reject"
    if all(value <= APPROVAL_MARGIN * limit for value, limit in zip(forecast, LIMITS)):
        return "Approve"
    return "Question"


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    schema = ezr.Tbl([names])
    features = ("Kloc+", *(col.txt for col in schema.x))
    project_id, year, size = (names.index(key) for key in ("idX", "YearX", "Kloc+"))
    outcomes = [names.index(target) for target in TARGETS]
    records = sorted(((row[project_id], row) for row in source),
                     key=lambda record: record[1][year])

    history = [record for record in records if record[1][year] < 1980]
    arrivals = [record for record in records if 1980 <= record[1][year] < 1986]
    panel = [record for record in records if record[1][year] >= 1986]

    def forecast(proposals):
        # Hide outcomes before scoring any proposal, including the stability panel.
        inputs = [(number, row.copy()) for number, row in proposals]
        for _, row in inputs:
            for column in outcomes:
                row[column] = "?"
        return list(zip(*estimates(names, history, inputs, features)))

    print("Should I approve this proposal?")
    print("Example limits are 600 staff-months and 4,000 estimated defects. "
          f"Approve at or below {APPROVAL_MARGIN:.0%} of both limits. Reject above either limit. "
          "Question everything else, including proposals without a size estimate.")
    print(f"Estimates use the median outcomes of up to {NEIGHBORS} similar past projects, "
          "matched on proposed code size and project ratings. NASA93 defect counts "
          "are expert estimates.")
    print(f"Replay starts with {len(history)} past projects. Each proposal gets "
          "immediate advice using earlier years. For this replay, that year's "
          "outcomes become available together after all its proposals are scored. "
          "The 1986–87 proposals get advice too. Their outcomes stay out of training.")
    print("Year | Project | Advice   | Staff-months | Estimated defects")

    snapshots = [(len(history), forecast(panel))]
    for arrival_year, group in groupby(arrivals + panel, key=lambda record: record[1][year]):
        batch = list(group)
        for (number, row), predicted in zip(batch, forecast(batch)):
            effort, defects = (
                "unknown" if value is None else f"{value:,.{digits}f}"
                for value, digits in zip(predicted, (1, 0))
            )
            print(f"{arrival_year:4} | {number:7} | {advice(row[size], predicted):8} | "
                  f"{effort:>12} | {defects:>17}")
        if arrival_year < 1986:
            history.extend(batch)
            snapshots.append((len(history), forecast(panel)))

    print("\nHow many completed projects does it take for estimates to settle?")
    print(f"We tracked both estimates for {len(panel)} separate projects. "
          f"At each update, both estimates for every project must be within "
          f"{TOLERANCE:.0%} of their end-of-replay values. We require {CHECKS} "
          "consecutive checks through the end of the replay.")
    print("Completed projects | Panel projects within tolerance on both estimates")
    final = snapshots[-1][1]
    stable = []
    for count, predictions in snapshots:
        matches = sum(
            all(value is not None and end is not None
                and abs(value - end) <= TOLERANCE * abs(end)
                for value, end in zip(predicted, reference))
            for predicted, reference in zip(predictions, final)
        )
        print(f"{count:18} | {matches}/{len(panel)}")
        if matches == len(panel):
            stable.append(count)
        else:
            stable.clear()

    if len(stable) >= CHECKS:
        print(f"Estimates settled at {stable[0]} completed projects in this replay.")
    else:
        print(f"By {len(history)} completed projects, estimates had yet to meet "
              "the rule. This replay gives no stopping count.")


if __name__ == "__main__":
    main()
