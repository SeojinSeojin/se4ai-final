"""Screen incoming software proposals and check when estimates settle."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from demo_nasa93_01_remember import RATINGS, load_customers


TARGETS = ["Effort-", "Defects-"]
START = 20
STEP = 10
TOLERANCE = 0.10
LATER_CHECKS = 3


def proposal_inputs(projects):
    levels = {code: level for level, code in enumerate(RATINGS)}
    fields = [name for name in projects if not name.endswith(("+", "-", "X"))]
    return projects[fields].apply(lambda column: column.str.strip().map(levels))


def advice(estimate, limits):
    if (estimate <= 0.8 * limits).all():
        return "Approve", "both estimates leave at least 20% headroom"
    if (estimate > limits).any():
        exceeded = [label for label, value, limit in zip(
            ("effort", "expected defects"), estimate, limits
        ) if value > limit]
        return "Reject", " and ".join(exceeded) + " above the limit"
    return "Question", "within limits, but with less than 20% headroom"


def report_stability(sizes, estimates):
    print("\nHow much history is enough?")
    print(f"We re-estimated the same incoming proposals after every {STEP} additional "
          f"completed projects, starting at {START}, and checked again at {sizes[-1]}.")
    print(f"Estimates count as steady if neither estimate for any proposal moves "
          f"by more than {TOLERANCE:.0%} from that checkpoint at any later check, "
          f"with at least {LATER_CHECKS} later checks.")
    for index, size in enumerate(sizes[:-LATER_CHECKS]):
        baseline = estimates[index]
        change = np.abs(estimates[index + 1:] - baseline) / np.maximum(baseline, 1)
        if change.max() <= TOLERANCE:
            print(f"The first steady checkpoint was {size} completed projects. "
                  f"The largest later change was {change.max():.1%}.")
            break
    else:
        print(f"With {sizes[-1]} completed projects available, this replay did not "
              "establish a steady point under that rule.")


def main():
    projects = load_customers("nasa93dem.csv").sort_values("YearX", kind="stable")
    # Use whole years for the train/replay boundary.
    history = projects.loc[projects["YearX"] <= 1984].dropna(subset=TARGETS)
    incoming = projects.loc[projects["YearX"] > 1984]
    history_inputs = proposal_inputs(history)
    incoming_inputs = proposal_inputs(incoming)

    # Fix the demo limits before seeing any incoming proposals.
    limits = history[TARGETS].iloc[:START].median().round().to_numpy()
    outcomes = history[TARGETS].to_numpy() / limits
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(min_samples_leaf=5, random_state=42),
    )
    sizes = [*range(START, len(history), STEP), len(history)]
    estimates = np.array([
        model.fit(history_inputs.iloc[:size], outcomes[:size]).predict(incoming_inputs)
        * limits
        for size in sizes
    ])

    print("Should Morgan approve, question, or reject each incoming proposal?")
    print(f"Demo limits are {limits[0]:,.0f} staff-months and {limits[1]:,.0f} "
          f"expected defects, based on the median of the first {START} projects.")
    print("Approve with at least 20% headroom on both limits. Reject if either "
          "limit is exceeded. Question the rest.")
    print(f"The replay treats {len(incoming)} later projects as incoming proposals. "
          f"Each gets a decision from its ratings using {len(history)} earlier projects.")
    print("The defect figures in this dataset represent expected defect counts.")
    for line, estimate in zip(incoming.index, estimates[-1]):
        decision, reason = advice(estimate, limits)
        print(f"  Project {projects.at[line, 'idX']} (CSV line {line}) — {decision}. "
              f"About {estimate[0]:,.0f} staff-months and {estimate[1]:,.0f} "
              f"expected defects ({reason}).")

    report_stability(sizes, estimates)


if __name__ == "__main__":
    main()
