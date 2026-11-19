"""Compare effort forecasts and project-profile selection on NASA93."""

from math import exp, log
from pathlib import Path
from random import Random
from statistics import linear_regression, mean, median

import ezr


RATINGS = {rating: rank for rank, rating in enumerate(
    ("vl", "l", "n", "h", "vh", "xh"), start=1
)}
STAFF_COLUMNS = ("acap", "pcap", "pcon")
FOLDS = 5
NEIGHBORS = 7


def predict_fold(table, training, testing, size_at, outcomes):
    """Fit size curves and estimate their residuals from similar projects."""
    train = ezr.clone(table, training)
    sizes = [row[size_at] for row in training]
    slopes = [
        linear_regression(sizes, [log(row[at]) for row in training])
        for at in outcomes
    ]
    residuals = [
        [log(row[at]) - (fit.intercept + fit.slope * row[size_at])
         for at, fit in zip(outcomes, slopes)]
        for row in training
    ]

    for row in testing:
        nearby = sorted(
            range(len(training)),
            key=lambda i: ezr.xdist(train, row, training[i]),
        )[:NEIGHBORS]
        baseline = [fit.intercept + fit.slope * row[size_at] for fit in slopes]
        adjustment = [
            median(residuals[i][goal] for i in nearby)
            for goal in range(len(outcomes))
        ]
        yield row, baseline, adjustment


def staffing_races(predictions, size_at, outcomes, staff_at):
    """Compare two ways to choose one historical profile from each shortlist."""
    ordered = sorted(predictions, key=lambda item: item[0][size_at])
    # Keep similarly sized profiles together and use every held-out project.
    for group in range(3):
        shortlist = ordered[group * len(ordered) // 3:(group + 1) * len(ordered) // 3]
        center = median(item[0][size_at] for item in shortlist)

        def size_gap(item):
            return abs(item[0][size_at] - center)

        def staff_key(item):
            row = item[0]
            return -sum(RATINGS[row[at]] for at in staff_at), size_gap(item)

        rated = [item for item in shortlist if all(
            item[0][at] in RATINGS for at in staff_at
        )]
        if not rated:
            continue
        best_staff = min(rated, key=staff_key)
        advice = min(rated, key=lambda item: (mean(item[2]), size_gap(item)))

        def actual(item):
            row, baseline, _ = item
            return [log(row[at]) - expected for at, expected in zip(outcomes, baseline)]

        yield actual(advice), actual(best_staff), advice is best_staff


def main():
    file = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(file)))
    outcomes = [source.names.index(name) for name in ("Effort-", "Defects-")]
    staff_at = [source.names.index(name) for name in STAFF_COLUMNS]
    size_at = source.names.index("Kloc+")

    # Size is a known input here. Keep the two measured outcomes out of distance.
    names = source.names.copy()
    names[size_at] = "LogKloc"
    table = ezr.Tbl([names])
    rows = []
    for original in source.rows:
        if any(original[at] == "?" or original[at] <= 0
               for at in (size_at, *outcomes)):
            continue
        row = original.copy()
        row[size_at] = log(row[size_at])
        rows.append(row)

    Random(42).shuffle(rows)
    errors = [[], []]
    races = []
    for fold in range(FOLDS):
        training = [row for i, row in enumerate(rows) if i % FOLDS != fold]
        testing = rows[fold::FOLDS]
        predictions = list(predict_fold(table, training, testing, size_at, outcomes))
        for row, baseline, adjustment in predictions:
            effort = row[outcomes[0]]
            errors[0].append(abs(effort - exp(baseline[0])))
            errors[1].append(abs(effort - exp(baseline[0] + adjustment[0])))
        races.extend(staffing_races(predictions, size_at, outcomes, staff_at))

    size_error, model_error = map(mean, errors)
    print(f"NASA93 | {len(rows)} projects, each tested once in five held-out groups")
    print("\n1. Does the estimate beat code size alone?")
    print("The size-only rule fits a power curve to historical size and effort.")
    print("The new estimate adjusts that curve using seven similar past projects.")
    print(f"Average absolute budget error: {size_error:,.1f} staff-months for size alone, "
          f"{model_error:,.1f} for the new estimate.")
    if model_error < size_error:
        print(f"Yes. The new estimate cut average error by {1 - model_error / size_error:.1%}.")
    else:
        print("No. The size-only rule matched or beat the new estimate on average error.")

    print("\n2. Is the advice better than picking the top-rated staff?")
    print("Each round compares two picks from the same held-out shortlist of similarly "
          "sized projects.")
    print("The staffing rule picks the highest combined analyst capability, programmer "
          "capability and personnel continuity ratings available.")
    print("The advice balances predicted effort and defects equally after adjusting for size.")
    print(f"Both rules picked the same project in {sum(same for _, _, same in races)} "
          f"of {len(races)} rounds.")
    ratios = [
        exp(mean(advice[goal] - staff[goal] for advice, staff, _ in races))
        for goal in range(len(outcomes))
    ]
    for name, ratio in zip(("effort", "defects"), ratios):
        print(f"For actual {name} after adjusting for size, the advice picks averaged "
              f"{ratio:.1%} of the staffing picks (geometric mean).")
    wins = sum(mean(advice) < mean(staff) for advice, staff, _ in races)
    losses = sum(mean(advice) > mean(staff) for advice, staff, _ in races)
    print(f"On the combined measure, advice won {wins}, lost {losses} "
          f"and tied {len(races) - wins - losses} rounds.")
    if all(ratio <= 1 for ratio in ratios) and any(ratio < 1 for ratio in ratios):
        print("Yes on this historical comparison. The advice improved the average "
              "without worsening either outcome.")
    elif all(ratio >= 1 for ratio in ratios):
        print("No. The top-rated staffing picks matched or beat the advice on both outcomes.")
    else:
        print("The results were mixed. Each rule did better on one of the two outcomes.")
    print("These are historical projects with observed staffing. The data cannot tell us "
          "what would happen if Morgan reassigned top-rated people to every project.")


if __name__ == "__main__":
    main()
