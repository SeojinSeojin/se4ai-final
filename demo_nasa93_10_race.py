"""Compare NASA93 estimates and project shortlists on held-out records."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr
from demo_nasa93_02_guess import closest_customers
from demo_nasa93_04_flow import TARGETS
from demo_nasa93_06_justify import size_adjusted_median
from demo_nasa93_08_fix import RATINGS


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = map(source.names.index, ("Kloc+", *TARGETS))
    people = [source.names.index(name) for name in ("acap", "pcap")]
    rows = [row for row in source.rows if "?" not in (row[size], row[effort], row[defects])
            and row[size] > 0]
    Random(42).shuffle(rows)
    folds = 5
    errors, size_errors = [], []
    advised, top_rated = [], []
    for fold in range(folds):
        history = [row for i, row in enumerate(rows) if i % folds != fold]
        held_out = rows[fold::folds]
        effort_rate, defect_rate = (
            size_adjusted_median(history, target, size, 1) for target in (effort, defects)
        )
        candidates = []
        for row in held_out:
            inputs = {col.txt for col in source.x if row[col.at] != "?"} | {"Kloc+"}
            _, _, peers = closest_customers(source.names, history, row, inputs, TARGETS)
            estimate = size_adjusted_median(peers, effort, size, row[size])
            errors.append(abs(estimate - row[effort]))
            size_errors.append(abs(effort_rate * row[size] - row[effort]))

            if all(row[i] in RATINGS for i in people):
                predicted_defects = size_adjusted_median(peers, defects, size, row[size])
                score = estimate / (effort_rate * row[size])
                score += predicted_defects / (defect_rate * row[size])
                rating = sum(RATINGS.index(row[i]) for i in people)
                candidates.append((score, rating, row))

        quota = len(candidates) // 4
        advised.extend(row for _, _, row in sorted(candidates, key=lambda item: item[0])[:quota])
        top_rated.extend(row for _, _, row in sorted(candidates, key=lambda item: -item[1])[:quota])

    print(f"NASA93 comparison on {len(rows)} projects in five groups. Each group was "
          "scored using only records from the other four.")
    print("\nDoes the estimate beat the code-size rule of thumb?")
    advice_error, size_error = mean(errors), mean(size_errors)
    print(f"  The average miss was {advice_error:,.1f} staff-months using similar "
          f"projects and {size_error:,.1f} using code size alone.")
    print("  The size-only rule multiplies recorded size by the usual staff-months "
          "per thousand lines in the training records.")
    if advice_error == size_error:
        print("  The estimates tied on average.")
    else:
        answer = "Yes" if advice_error < size_error else "No"
        print(f"  {answer}. The similar-project estimate missed by "
              f"{abs(advice_error - size_error):,.1f} staff-months "
              f"{'less' if advice_error < size_error else 'more'} on average.")

    print("\nDoes the advice beat picking the top-rated people?")
    print("  Each rule shortlisted the same number of recorded projects per group "
          "(one quarter of those with both staff ratings, rounded down).")
    print("  The staffing rule ranks by combined analyst and programmer capability. "
          "The advice ranks by predicted effort and defects per thousand lines, "
          "with equal weight relative to the usual rates.")
    if not advised:
        print("  Too few projects had both staff ratings to compare shortlists.")
        return

    rates = []
    for label, selected in (("Similar-project advice", advised), ("Top-rated staff", top_rated)):
        staff_months, bugs = (
            mean(row[target] / row[size] for row in selected) for target in (effort, defects)
        )
        rates.append((staff_months, bugs))
        print(f"  {label} ({len(selected)} projects) averaged {staff_months:.2f} "
              f"staff-months and {bugs:.2f} defects per thousand lines.")
    for label, advice_rate, staff_rate in zip(("effort", "defect"), *rates):
        result = ("lower" if advice_rate < staff_rate else
                  "higher" if advice_rate > staff_rate else "the same")
        print(f"  The advice had {result} recorded {label} rates.")
    print("  This compares projects with their recorded teams. The effect of "
          "assigning different people to the same project is unknown.")


if __name__ == "__main__":
    main()
