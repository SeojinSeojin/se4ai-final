"""Compare estimating and staffing rules on historical NASA software projects."""

from math import exp, log
from pathlib import Path
from statistics import mean

import ezr


RATINGS = {rating: rank for rank, rating in enumerate("vl l n h vh xh".split())}
STAFF = ("acap", "pcap")
OUTCOMES = ("Effort-", "Defects-")


def fit_size(rows, size, target):
    """Fit the size-only power law by least squares on the log scale."""
    points = [(log(row[size]), log(row[target])) for row in rows]
    xbar, ybar = map(mean, zip(*points))
    spread = sum((x - xbar) ** 2 for x, _ in points)
    slope = sum((x - xbar) * (y - ybar) for x, y in points) / spread if spread else 0
    return lambda kloc: ybar + slope * (log(kloc) - xbar)


def distance(left, right, size, drivers):
    size_gap = abs(log(left[size] / right[size]))
    driver_gap = mean(ezr.gap(col, left[col.at], right[col.at])
                      for col in drivers) if drivers else 0
    return size_gap + driver_gap


class Estimator:
    """Correct the size-only estimates using five similar training projects."""

    def __init__(self, table, rows, size, targets):
        self.table = ezr.clone(table, rows)
        self.size = size
        self.curves = [fit_size(rows, size, target) for target in targets]
        self.drivers = [col for col in self.table.x if len(col.has) > 1]
        self.residuals = [
            [log(row[target]) - curve(row[size])
             for target, curve in zip(targets, self.curves)]
            for row in rows
        ]

    def size_only(self, row):
        return [curve(row[self.size]) for curve in self.curves]

    def corrections(self, row):
        neighbors = sorted(
            range(len(self.table.rows)),
            key=lambda i: distance(row, self.table.rows[i], self.size, self.drivers),
        )[:5]
        return [mean(values) for values in zip(*(self.residuals[i] for i in neighbors))]

    def predict(self, row):
        return [base + correction
                for base, correction in zip(self.size_only(row), self.corrections(row))]


def estimate_race(table, rows, size, targets):
    baseline_errors, model_errors = [], []
    for i, test in enumerate(rows):
        model = Estimator(table, rows[:i] + rows[i + 1:], size, targets)
        actual = test[targets[0]]
        baseline_errors.append(abs(exp(model.size_only(test)[0]) - actual))
        model_errors.append(abs(exp(model.predict(test)[0]) - actual))
    baseline, model = mean(baseline_errors), mean(model_errors)
    verdict = "Yes" if model < baseline else "No"
    print(f"Does the estimate beat code size alone? {verdict}, on these projects.")
    print(f"  Average absolute error across {len(rows)} held-out projects")
    print(f"  Code size alone {baseline:,.1f} staff-months")
    print(f"  Code size plus project ratings {model:,.1f} staff-months")


def staffing_race(table, rows, size, targets, staff):
    def capability(row):
        return sum(RATINGS[row[col]] for col in staff)

    # Match on inputs only. Use each project in at most one head-to-head race.
    profiles = [row for row in rows if all(row[col] in RATINGS for col in staff)]
    context = [col for col in table.x if col.at not in staff and len(col.has) > 1]
    candidates = sorted(
        (distance(left, right, size, context), i, j)
        for i, left in enumerate(profiles)
        for j, right in enumerate(profiles[:i])
        if capability(left) != capability(right)
        and abs(log(left[size] / right[size])) <= log(1.5)
    )
    used = set()
    comparisons = []
    for _, i, j in candidates:
        if i in used or j in used:
            continue
        used.update((i, j))
        pair = [profiles[i], profiles[j]]
        train = [row for row in rows if row is not pair[0] and row is not pair[1]]
        model = Estimator(table, train, size, targets)
        top = max(range(2), key=lambda k: capability(pair[k]))

        # Compare the historical staffing profiles in both project contexts.
        # Average their predicted log effort and log defects with equal weight.
        scores = []
        for profile in pair:
            predictions = []
            for project in pair:
                scenario = project.copy()
                for col in staff:
                    scenario[col] = profile[col]
                predictions.extend(model.corrections(scenario))
            scores.append(mean(predictions))
        advised = min(range(2), key=lambda k: (scores[k], k != top))

        # Score only observed outcomes. Subtract the size-only expectation
        # from each log outcome to account for the remaining size difference.
        outcomes = [
            [log(row[target]) - baseline
             for target, baseline in zip(targets, model.size_only(row))]
            for row in pair
        ]
        comparisons.append(
            (advised != top,
             [a - b for a, b in zip(outcomes[advised], outcomes[top])])
        )

    print()
    if not comparisons:
        print("Is the staffing advice better? The data yielded no comparable pairs.")
        return
    differences = [delta for _, delta in comparisons]
    effort, defects = map(mean, zip(*differences))
    wins = sum(mean(delta) < 0 for delta in differences)
    losses = sum(mean(delta) > 0 for delta in differences)
    decisions = wins + losses
    if effort < 0 and defects < 0:
        verdict = "The advice had lower effort and fewer defects in this comparison."
    elif effort > 0 and defects > 0:
        verdict = "The higher-rated picks did better on both outcomes."
    else:
        verdict = "The historical results show no clear advantage."
    print(f"Is the staffing advice better than picking the highest-rated people? {verdict}")
    print(f"  Compared {len(comparisons)} pairs of similar-sized projects with different")
    print("  analyst and programmer capability scores. The benchmark picked the higher")
    print("  combined score available in each pair.")
    print(f"  The advice picked a different profile in {sum(changed for changed, _ in comparisons)} pairs.")
    print("  On observed effort and defects combined, adjusting for size and weighting")
    print(f"  both proportionally, the advice won {wins}, lost {losses}, and tied "
          f"{len(comparisons) - decisions}.")
    print(f"  Across all pairs, the advice picked projects with {exp(effort):.2f}× the")
    print(f"  size-adjusted effort and {exp(defects):.2f}× the size-adjusted defects")
    print("  of the higher-rated staffing picks (geometric mean ratios).")
    print("  These records show what happened on different projects. They cannot tell")
    print("  us what would happen if Morgan changed the staffing on the same project.")


def main():
    table = ezr.Tbl(ezr.csv(str(Path(__file__).parent / "data" / "nasa93dem.csv")))
    size = table.names.index("Kloc+")
    targets = [table.names.index(name) for name in OUTCOMES]
    staff = [table.names.index(name) for name in STAFF]
    rows = [row for row in table.rows
            if all(isinstance(row[col], (float, int)) and row[col] > 0
                   for col in [size, *targets])]
    print("NASA software projects | effort estimates and staffing advice")
    print("Code size means thousands of lines. The size-only rule is fitted to past projects.")
    estimate_race(table, rows, size, targets)
    staffing_race(table, rows, size, targets, staff)


if __name__ == "__main__":
    main()
