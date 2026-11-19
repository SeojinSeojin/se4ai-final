"""Compare NASA93 effort estimates and staffing advice on held-out centers."""

from collections import defaultdict
from math import exp, log
from pathlib import Path
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
TOP = ("vh", "vh")  # Very high analyst and programmer capability.
NEIGHBORS = 5


def size_fit(rows, size, outcome):
    """Fit a power curve to known sizes and outcomes on the log scale."""
    points = [(log(row[size]), log(row[outcome])) for row in rows]
    x_mean = mean(x for x, _ in points)
    y_mean = mean(y for _, y in points)
    spread = sum((x - x_mean) ** 2 for x, _ in points)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in points) / spread
    return lambda row: y_mean + slope * (log(row[size]) - x_mean)


class Estimate:
    """Adjust the size curve using residuals from similar past projects."""

    def __init__(self, table, size, outcomes):
        self.table = table
        self.curves = [size_fit(table.rows, size, outcome) for outcome in outcomes]
        self.residuals = [
            [log(row[outcome]) - curve(row)
             for row in table.rows]
            for outcome, curve in zip(outcomes, self.curves)
        ]

    def predict(self, row):
        nearest = sorted(
            range(len(self.table.rows)),
            key=lambda i: ezr.xdist(self.table, row, self.table.rows[i]),
        )[:NEIGHBORS]
        return tuple(
            exp(curve(row) + mean(residuals[i] for i in nearest))
            for curve, residuals in zip(self.curves, self.residuals)
        )


def ratings(row, staff):
    return tuple(row[i] for i in staff)


def with_ratings(row, staff, assignment):
    scenario = row.copy()
    for i, rating in zip(staff, assignment):
        scenario[i] = rating
    return scenario


def staffing_pairs(training, test, size, staff):
    """Pair observed assignments within a center, without looking at outcomes."""
    context = ezr.clone(training)
    context.x = [col for col in training.x if col.at not in staff]
    candidates = []
    for i, top in enumerate(test):
        if ratings(top, staff) != TOP:
            continue
        for j, other in enumerate(test):
            assignment = ratings(other, staff)
            if assignment == TOP or "?" in assignment:
                continue
            if max(top[size], other[size]) > 2 * min(top[size], other[size]):
                continue
            candidates.append((ezr.xdist(context, top, other), i, j))

    used = set()
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            yield test[i], test[j]


def choose_staff(model, top, other, staff):
    """Keep top staffing unless the alternative predicts gains on both outcomes."""
    alternative = ratings(other, staff)
    # Compare both staffing options on each project profile at its own size.
    for project in (top, other):
        best_people = model.predict(with_ratings(project, staff, TOP))
        different_people = model.predict(with_ratings(project, staff, alternative))
        if any(alt >= best for alt, best in zip(different_people, best_people)):
            return top
    return other


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    size, effort, defects, center = (
        source.names.index(name) for name in ("Kloc+", "Effort-", "Defects-", "centerX")
    )
    staff = tuple(source.names.index(name) for name in ("acap", "pcap"))
    outcomes = (effort, defects)
    # Size is an input here. Effort and defects are the outcomes.
    names = source.names.copy()
    names[size] = "Kloc"
    centers = defaultdict(list)
    for row in source.rows:
        if row[size] != "?" and row[size] > 0 and all(
            row[i] != "?" and row[i] > 0 for i in outcomes
        ):
            centers[row[center]].append(row)

    size_errors, model_errors = [], []
    comparisons = []
    for held_out, test in centers.items():
        train = [row for key, rows in centers.items() if key != held_out for row in rows]
        training = ezr.Tbl([names, *train])
        model = Estimate(training, size, outcomes)

        for row in test:
            size_errors.append(abs(exp(model.curves[0](row)) - row[effort]))
            model_errors.append(abs(model.predict(row)[0] - row[effort]))

        for top, other in staffing_pairs(training, test, size, staff):
            comparisons.append((top, choose_staff(model, top, other, staff)))

    baseline, estimate = mean(size_errors), mean(model_errors)
    verdict = "Yes" if estimate < baseline else "No"
    print(f"1. Does the estimate beat code size alone? {verdict}.")
    print(f"   On {len(size_errors)} projects across {len(centers)} NASA centers, "
          "each estimate used only records from other centers.")
    print(f"   Average absolute budget miss: {baseline:,.1f} staff-months for the "
          f"size-only curve and {estimate:,.1f} for size plus project ratings.")

    top_count = sum(ratings(row, staff) == TOP for rows in centers.values() for row in rows)
    switches = sum(chosen is not top for top, chosen in comparisons)
    print("\n2. Is the staffing advice better than always assigning top-rated people?")
    print("   The historical data cannot establish that it is.")
    print(f"   Only {top_count} projects had both analysts and programmers rated very high. "
          f"We found {len(comparisons)} pairs at the same center with code sizes within "
          "a factor of two and different staffing ratings.")
    print(f"   The advice chose different staffing in {switches} of those pairs.")
    if comparisons and not switches:
        print("   Both approaches therefore have the same recorded effort and defects "
              "in this comparison.")
    if switches:
        for title, index in zip(("staff-months", "defects"), outcomes):
            print(f"   Recorded average {title}: "
                  f"{mean(chosen[index] for _, chosen in comparisons):,.1f} with the advice "
                  f"and {mean(top[index] for top, _ in comparisons):,.1f} with top staffing.")
    print("   The records show one staffing assignment per project, so they cannot "
          "show what a different team would have achieved on the same work.")


if __name__ == "__main__":
    main()
