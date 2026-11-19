"""Compare effort estimates and staffing rules on held-out NASA93 projects."""

from math import exp, expm1, log, log1p
from pathlib import Path
from random import Random
from statistics import linear_regression, mean, median

import ezr


FOLDS = 5
PEERS = 7
RATINGS = {level: rank for rank, level in enumerate(("vl", "l", "n", "h", "vh", "xh"))}


def size_model(training, size, outcome):
    """Fit log(1 + outcome) against log(KLOC), using training projects only."""
    slope, intercept = linear_regression(
        [log(row[size]) for row in training],
        [log1p(row[outcome]) for row in training],
    )
    return lambda row: max(0, intercept + slope * log(row[size]))


def compare(training, held_out, size, outcomes, capability):
    size_models = [size_model(training.rows, size, at) for at in outcomes]
    residuals = {
        id(row): [log1p(row[at]) - model(row)
                  for at, model in zip(outcomes, size_models)]
        for row in training.rows
    }
    # Code size is a predictor for this task despite its original goal marker.
    size_col = ezr.adds((log(row[size]) for row in training.rows), ezr.Num("LogKloc"))

    def distance(row, peer):
        size_gap = ezr.gap(size_col, log(row[size]), log(peer[size]))
        return ezr.xdist(training, row, peer) ** 2 + size_gap ** 2

    def staffing_score(row):
        ratings = [RATINGS.get(row[at]) for at in capability]
        known = [rating for rating in ratings if rating is not None]
        return mean(known) if known else -1

    errors, candidates = [], []
    for row in held_out:
        peers = sorted(training.rows, key=lambda peer: distance(row, peer))[:PEERS]
        adjustments = [median(residuals[id(peer)][i] for peer in peers)
                       for i in range(len(outcomes))]
        baseline = [model(row) for model in size_models]
        predicted = [max(0, base + change) for base, change in zip(baseline, adjustments)]
        actual = [log1p(row[at]) - base for at, base in zip(outcomes, baseline)]
        effort = row[outcomes[0]]
        errors.append((abs(effort - expm1(baseline[0])),
                       abs(effort - expm1(predicted[0]))))
        candidates.append((row, mean(pred - base for pred, base in zip(predicted, baseline)),
                           staffing_score(row), actual))

    # Give both rules the same shortlists of roughly four similarly sized projects.
    # Python's stable sort and min/max preserve the shuffled order for score ties.
    candidates.sort(key=lambda candidate: candidate[0][size])
    groups = len(candidates) // 4
    differences = []
    for i in range(groups):
        group = candidates[i * len(candidates) // groups:(i + 1) * len(candidates) // groups]
        advised = min(group, key=lambda candidate: candidate[1])
        top_people = max(group, key=lambda candidate: candidate[2])
        differences.append(tuple(a - b for a, b in zip(advised[3], top_people[3])))
    return errors, differences


def main():
    data = Path(__file__).resolve().with_name("data") / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(data)))
    size = source.names.index("Kloc+")
    outcomes = tuple(source.names.index(name) for name in ("Effort-", "Defects-"))
    capability = tuple(source.names.index(name) for name in ("acap", "pcap"))
    rows = [row for row in source.rows
            if row[size] != "?" and row[size] > 0
            and all(row[at] != "?" and row[at] >= 0 for at in outcomes)]
    Random(421).shuffle(rows)

    errors, differences = [], []
    for fold in range(FOLDS):
        training = ezr.clone(source, [row for i, row in enumerate(rows) if i % FOLDS != fold])
        fold_errors, fold_differences = compare(
            training, rows[fold::FOLDS], size, outcomes, capability
        )
        errors.extend(fold_errors)
        differences.extend(fold_differences)

    size_error, model_error = map(mean, zip(*errors))
    effort_delta, defect_delta = map(mean, zip(*differences))
    combined_delta = mean((effort_delta, defect_delta))

    print(f"NASA93 historical replay across {len(rows)} projects. "
          "Each project was scored by a model fitted on other projects.")
    if len(rows) != len(source.rows):
        print(f"Excluded {len(source.rows) - len(rows)} projects with unusable size or outcomes.")

    print("\n1. Does the effort estimate beat the code-size rule?")
    print(f"   Code size alone missed by {size_error:,.1f} staff-months on average.")
    print(f"   Code size plus ratings from similar projects missed by {model_error:,.1f}.")
    if model_error != size_error:
        answer = "Yes" if model_error < size_error else "No"
        direction = "smaller" if model_error < size_error else "larger"
        print(f"   {answer}. The average miss was "
              f"{abs(model_error - size_error):,.1f} staff-months {direction}.")
    else:
        print("   The two estimates tied on average error.")

    print("\n2. Does the advice beat picking the top-rated people?")
    print(f"   Each rule picked one historical project profile from each of "
          f"{len(differences)} similar-size shortlists.")
    print("   The people rule picked the highest average analyst and programmer capability.")
    print("   The advice used all project ratings to predict effort and defects, "
          "giving both equal weight after adjusting for size.")
    for label, delta in (("staff-months", effort_delta), ("defects", defect_delta)):
        change = 100 * (exp(delta) - 1)
        direction = "lower" if change < 0 else "higher"
        print(f"   Advice picks had {abs(change):.1f}% {direction} size-adjusted {label} "
              "on the geometric average (counts plus one).")
    if combined_delta < 0:
        print("   Yes on the combined historical score.")
    elif combined_delta > 0:
        print("   No on the combined historical score.")
    else:
        print("   The rules tied on the combined historical score.")
    print("   Each project had one observed team. This replay compares historical profiles "
          "and cannot tell us what reassigning people would do.")


if __name__ == "__main__":
    main()
