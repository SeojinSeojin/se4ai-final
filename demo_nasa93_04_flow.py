"""Replay NASA93 proposals and check whether effort and defect estimates settle."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
OUTCOMES = ["Effort-", "Defects-"]
SIZE = "Kloc+"
STARTING_HISTORY = 25
REFERENCE_COUNT = 10
CHECK_EVERY = 5
TOLERANCE = 0.10
CHECKS_REQUIRED = 3


def read_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace({"?": np.nan, "": np.nan})
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects


def fit_model(inputs, outcomes):
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
        ), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = TransformedTargetRegressor(
        regressor=make_pipeline(preprocess, Ridge(alpha=5, solver="lsqr")),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return model.fit(inputs, outcomes)


def estimates(model, inputs):
    return np.maximum(model.predict(inputs), 0)


def decision(prediction, approve_limit, reject_limit):
    if np.all(prediction <= approve_limit):
        return "APPROVE", "both estimates are within the lower limits"
    exceeded = prediction > reject_limit
    if np.any(exceeded):
        reasons = ["effort", "defects"]
        high = " and ".join(label for label, above in zip(reasons, exceeded) if above)
        return "REJECT", f"{high} above the upper limit"
    return "QUESTION", "review the estimates against the proposal's budget and quality targets"


def main():
    projects = read_projects()
    inputs = projects[[name for name in projects
                       if name == SIZE or not name.endswith(("+", "-", "X"))]].copy()
    inputs[SIZE] = np.log1p(inputs[SIZE])
    outcomes = projects[OUTCOMES]

    # The file has no proposal arrival dates. Use a reproducible simulated order.
    order = np.random.default_rng(93).permutation(len(projects))
    reference = inputs.iloc[order[:REFERENCE_COUNT]]
    history = [row for row in order[REFERENCE_COUNT:]
               if outcomes.iloc[row].notna().all()][:STARTING_HISTORY]
    seeded = set(history)
    arrivals = [row for row in order[REFERENCE_COUNT:] if row not in seeded]
    approve_limit, reject_limit = outcomes.iloc[history].quantile([0.5, 0.75]).to_numpy()
    model = fit_model(inputs.iloc[history], outcomes.iloc[history])
    previous = estimates(model, reference)
    checks = []
    last_checked = len(history)

    print("Morgan, here is the budget and quality screening decision for each replayed proposal.")
    print(f"The replay starts with {len(history)} completed projects in a simulated arrival order.")
    print("I treat the recorded code size as the proposed size. The defect figures are")
    print("estimates based on the dataset's modeled counts of defects.")
    print("With no proposal-specific limits supplied, I use these historical screening limits.")
    print("The lower limits are historical medians, and the upper limits are 75th percentiles.")
    print(f"  Approve at or below both lower limits ({approve_limit[0]:,.1f} staff-months"
          f" and {approve_limit[1]:,.0f} defects).")
    print(f"  Reject above either upper limit ({reject_limit[0]:,.1f} staff-months"
          f" or {reject_limit[1]:,.0f} defects).")
    print("  Question anything in between. The limits stay fixed throughout the replay.")
    print("Each decision uses only the details on arrival and outcomes already revealed.")
    print("For this replay, each project's outcomes arrive after its decision and before the next proposal.")
    print()

    for arrival, row in enumerate(arrivals, start=1):
        prediction = estimates(model, inputs.iloc[[row]])[0]
        action, reason = decision(prediction, approve_limit, reject_limit)
        print(f"  Proposal {projects['idX'].iloc[row]}  {action:8}  "
              f"{prediction[0]:8,.1f} staff-months  {prediction[1]:8,.0f} defects  "
              f"({reason})")

        if outcomes.iloc[row].notna().all():
            history.append(row)
            model = fit_model(inputs.iloc[history], outcomes.iloc[history])

        added = len(history) - last_checked
        if added >= CHECK_EVERY or (added and arrival == len(arrivals)):
            current = estimates(model, reference)
            movement = np.abs(current - previous) / np.maximum(previous, 1)
            checks.append((len(history), movement.max(axis=0)))
            previous = current
            last_checked = len(history)

    print(f"\nHow many completed projects did it take for the estimates to settle?")
    print(f"I re-estimated the same {len(reference)} separate proposals every {CHECK_EVERY} "
          "completed projects and after the final addition.")
    print(f"I call estimates steady when every effort and defect estimate moves by at most "
          f"{TOLERANCE:.0%} for {CHECKS_REQUIRED} checks in a row.")
    print("For estimates below one unit, I measure movement against one unit.")
    print("  Completed projects    Largest effort change    Largest defect change")
    streak = 0
    steady_at = None
    for count, (effort_change, defect_change) in checks:
        print(f"  {count:18}    {effort_change:21.1%}    {defect_change:21.1%}")
        if max(effort_change, defect_change) <= TOLERANCE:
            streak += 1
            if streak == CHECKS_REQUIRED:
                steady_at = count
        else:
            streak = 0
            steady_at = None

    if steady_at is None:
        print(f"The estimates had yet to meet and hold that rule after {len(history)} completed projects.")
    else:
        print(f"The estimates met the rule at {steady_at} completed projects and held through "
              f"the final check at {len(history)}.")
    print("This measures how much the estimates move as records are added. "
          "Accuracy against future outcomes is a separate question.")


if __name__ == "__main__":
    main()
