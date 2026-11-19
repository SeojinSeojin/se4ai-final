"""Compare effort estimates and staffing shortlists on held-out NASA93 projects."""

from math import exp, log
from pathlib import Path
from random import Random
from statistics import linear_regression, mean, median

import ezr


FOLDS = 5
REPEATS = 10
NEIGHBORS = 5
CAPABILITY = {rating: rank for rank, rating in enumerate(
    ("vl", "l", "n", "h", "vh", "xh")
)}


def fit(training, size, outcomes):
    """Fit size curves and learn their residuals from similar project profiles."""
    log_sizes = [log(row[size]) for row in training.rows]
    curves = [
        linear_regression(log_sizes, [log(row[at]) for row in training.rows])
        for at in outcomes
    ]

    def size_only(row):
        x = log(row[size])
        return tuple(curve.intercept + curve.slope * x for curve in curves)

    residuals = [
        tuple(log(row[at]) - expected for at, expected in zip(outcomes, size_only(row)))
        for row in training.rows
    ]

    def adjustments(row):
        nearest = sorted(
            range(len(training.rows)),
            key=lambda i: ezr.xdist(training, row, training.rows[i]),
        )[:NEIGHBORS]
        return tuple(mean(residuals[i][j] for i in nearest) for j in range(len(outcomes)))

    return size_only, adjustments


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    size = names.index("Kloc+")
    outcomes = (names.index("Effort-"), names.index("Defects-"))
    capabilities = (names.index("acap"), names.index("pcap"))

    # Delivered size is an input in this budget exercise, not a goal to maximize.
    names[size] = "Kloc"
    data = ezr.Tbl([names, *source])
    projects = [
        row for row in data.rows
        if all(isinstance(row[at], (int, float)) and row[at] > 0
               for at in (size, *outcomes))
    ]

    rng = Random(ezr.the.Seed)
    size_errors, profile_errors = [], []
    staffing_differences = []
    for _ in range(REPEATS):
        rng.shuffle(projects)
        for fold in range(FOLDS):
            test = projects[fold::FOLDS]
            train = [row for i, row in enumerate(projects) if i % FOLDS != fold]
            size_only, adjustments = fit(ezr.clone(data, train), size, outcomes)
            candidates = []
            for row in test:
                expected = size_only(row)
                adjustment = adjustments(row)
                actual_effort = row[outcomes[0]]
                size_errors.append(abs(actual_effort - exp(expected[0])))
                profile_errors.append(abs(actual_effort - exp(expected[0] + adjustment[0])))
                if all(row[at] in CAPABILITY for at in capabilities):
                    candidates.append((row, mean(adjustment), expected))

            # Compare both policies on the same shortlists of nearby code sizes.
            candidates.sort(key=lambda item: item[0][size])
            for start in range(0, len(candidates), 6):
                shortlist = candidates[start:start + 6]
                if len(shortlist) < 2:
                    continue

                def capability(item):
                    return sum(CAPABILITY[item[0][at]] for at in capabilities)

                def observed(item):
                    row, _, expected = item
                    return tuple(log(row[at]) - value for at, value in zip(outcomes, expected))

                # Average tied first choices, equivalent to random tie-breaking
                # on the log scale, without inspecting outcomes to break ties.
                top_rating = max(map(capability, shortlist))
                top_prediction = min(item[1] for item in shortlist)
                top_people = [observed(item) for item in shortlist if capability(item) == top_rating]
                top_profile = [observed(item) for item in shortlist if item[1] == top_prediction]
                staffing_differences.append(tuple(
                    mean(profile) - mean(people)
                    for profile, people in zip(zip(*top_profile), zip(*top_people))
                ))

    baseline, model = mean(size_errors), mean(profile_errors)
    print("NASA93 budget and staffing comparison")
    print(f"{len(projects)} of {len(data.rows)} projects had usable size, effort and defect counts.")
    print(f"Each project was held out once per round over {REPEATS} rounds of {FOLDS}-fold testing.")
    print()
    print("1. Does the project-profile estimate beat the code-size rule?")
    print(f"{'Yes' if model < baseline else 'No'} on average absolute effort error.")
    print(f"  Code size alone: {baseline:,.1f} staff-months average error "
          f"({median(size_errors):,.1f} median).")
    print(f"  Size plus project ratings: {model:,.1f} staff-months average error "
          f"({median(profile_errors):,.1f} median).")
    print("  Both methods start with a size curve fitted to past projects.")
    print("  The second also adjusts for how five similar past projects differed from that curve.")
    print()
    print("2. Does the project-profile shortlist beat choosing the highest-rated people?")
    if not staffing_differences:
        print("Too few held-out projects had known analyst and programmer capability ratings.")
        return
    effort_gap, defect_gap = map(mean, zip(*staffing_differences))
    combined = mean((effort_gap, defect_gap))
    print(f"{'Yes' if combined < 0 else 'No'} on the combined effort and defect measure "
          "in this historical comparison.")
    print(f"  Across {len(staffing_differences)} shortlists of similar-sized projects, the profile picks had")
    print(f"  {exp(effort_gap):.2f} times the size-adjusted effort and "
          f"{exp(defect_gap):.2f} times the size-adjusted defects of the top-people picks.")
    print("  The staffing baseline adds analyst and programmer capability ratings.")
    print("  The profile method gives equal weight to proportional changes in effort and defects.")
    print("  Projects recur across rounds. This compares observed project profiles and cannot")
    print("  establish what would happen if Morgan swapped staff on the same project.")


if __name__ == "__main__":
    main()
