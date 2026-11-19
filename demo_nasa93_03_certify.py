"""Compare NASA93 projects at comparable software sizes."""

from math import expm1, log
from pathlib import Path
from random import Random
from statistics import mean, median

import ezr


TRIALS = 9_999
SIGNIFICANCE = 0.05


def residuals(values, sizes):
    """Remove the fitted linear relationship with log software size."""
    average = mean(values)
    slope = sum(x * (y - average) for x, y in zip(sizes, values)) / sum(
        x * x for x in sizes
    )
    return [y - average - slope * x for x, y in zip(sizes, values)]


def report(rows, question, factor, exposed, reference, outcome, unit, effect_wanted):
    records = [
        (rating == exposed, size, value)
        for rating, size, value in (
            (row[factor], row["Kloc+"], row[outcome]) for row in rows
        )
        if rating in (exposed, reference) and size != "?" and value != "?"
    ]
    groups, sizes, values = zip(*records)
    log_sizes = [log(size) for size in sizes]
    average_size = mean(log_sizes)
    centered_sizes = [size - average_size for size in log_sizes]

    # Residualizing both variables gives the group coefficient in a model
    # with log size and group as predictors of the log outcome.
    weights = residuals(groups, centered_sizes)
    errors = residuals([log(value) for value in values], centered_sizes)
    observed = sum(w * err for w, err in zip(weights, errors))
    effect = expm1(observed / sum(w * w for w in weights))

    # Shuffle the size-only model's residuals to simulate the null model.
    # The fitted size term has zero dot product with the group weights.
    rng = Random(93)
    shuffled = errors.copy()
    extreme = 0
    for _ in range(TRIALS):
        rng.shuffle(shuffled)
        statistic = sum(w * err for w, err in zip(weights, shuffled))
        extreme += abs(statistic) >= abs(observed)
    p_value = (extreme + 1) / (TRIALS + 1)

    treated = [value for group, _, value in records if group]
    baseline = [value for group, _, value in records if not group]
    direction = "higher" if effect >= 0 else "lower"
    print(f"\n{question}")
    print(
        f"  Before accounting for size, median {unit} were "
        f"{median(treated):,.1f} ({len(treated)} projects) versus "
        f"{median(baseline):,.1f} ({len(baseline)} projects)."
    )
    print(
        f"  At the same software size, the estimated {unit} were "
        f"{abs(effect):.1%} {direction} (two-sided p = {p_value:.3f})."
    )
    if p_value >= SIGNIFICANCE:
        print(f"  The data do not clearly show {effect_wanted}.")
    elif (effect < 0) == (outcome == "Effort-"):
        print(f"  The data support an association with {effect_wanted}.")
    else:
        print(f"  The data point in the opposite direction from {effect_wanted}.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    header, *records = ezr.csv(str(path))
    rows = [dict(zip(header, record)) for record in records]
    report(
        rows, "Do top-rated analysts need less effort? Very high vs. nominal.",
        "acap", "vh", "n", "Effort-", "staff-months", "lower effort",
    )
    report(
        rows, "Do compressed schedules produce buggier software? Compressed vs. nominal.",
        "sced", "l", "n", "Defects-", "defects", "more defects",
    )
    print(
        "\nThese comparisons account for thousands of lines of code. "
        "The tests use a 5% cutoff for each question. "
        "Project records alone cannot establish cause and effect."
    )


if __name__ == "__main__":
    main()
