"""Replay NASA93 proposals and measure how much estimates move as history grows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
OUTCOMES = ["Effort-", "Defects-"]
WARMUP = 25
BENCHMARK = 12
CHECK_EVERY = 8
TOLERANCE = 0.10
REQUIRED_CHECKS = 2


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def estimator(columns):
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if name[0].islower()]
    features = ColumnTransformer([
        ("size", make_pipeline(
            SimpleImputer(strategy="median"),
            FunctionTransformer(np.log1p, validate=True),
            StandardScaler(),
        ), [SIZE]),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         [name for name in numeric if name != SIZE]),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(
        features,
        TransformedTargetRegressor(regressor=Ridge(alpha=10), func=np.log1p, inverse_func=np.expm1),
    )


def verdict(estimate, size, routine, high, size_range):
    if pd.isna(size) or size <= 0:
        return "QUESTION", "ask for the proposed software size"
    if not size_range[0] <= size <= size_range[1]:
        return "QUESTION", "scope is outside the range of completed projects"
    rates = estimate / size
    measures = np.array(["effort", "defects"])
    if np.any(rates > high):
        return "REJECT", "high projected " + " and ".join(measures[rates > high]) + " for this scope"
    if np.all(rates <= routine):
        return "APPROVE", "both estimates are within routine limits for this scope"
    return "QUESTION", "review projected " + " and ".join(measures[rates > routine]) + " for this scope"


def print_decision(project, index, estimate, history, routine, high):
    sizes = history.loc[history[SIZE] > 0, SIZE]
    decision, reason = verdict(estimate, project[SIZE], routine, high, (sizes.min(), sizes.max()))
    print(f"Project {project['idX']:>2} (record {index + 1:>2})  {decision:<8}  "
          f"{estimate[0]:>7,.1f} staff-months  {estimate[1]:>7,.0f} defects  ({reason})")


def main():
    projects = read_projects()
    # Kloc+ represents the scope the proposal promises to deliver.
    columns = [name for name in projects if not name.endswith(("X", "+", "-"))] + [SIZE]
    replay, benchmark = projects.iloc[:-BENCHMARK], projects.iloc[-BENCHMARK:]
    history = replay.iloc[:WARMUP].dropna(subset=OUTCOMES)
    reference = history.loc[history[SIZE] > 0]
    rates = reference[OUTCOMES].div(reference[SIZE], axis=0)
    routine, high = rates.quantile([0.50, 0.80]).to_numpy()
    model = estimator(columns)
    model.fit(history[columns], history[OUTCOMES])

    print("Proposal decisions in CSV order")
    print("Each decision uses only earlier completed projects. Recorded size stands in for proposed scope.")
    print("The first 25 projects set the review thresholds. These are historical reference points.")
    print(f"Per 1,000 lines, routine limits are {routine[0]:.1f} staff-months and {routine[1]:.1f} defects.")
    print(f"Above {high[0]:.1f} staff-months or {high[1]:.1f} defects per 1,000 lines means reject.")
    print("Review estimates between the thresholds, or proposals with missing or unfamiliar scope.")

    previous = model.predict(benchmark[columns]).clip(min=0)
    checks = [(len(history), None)]
    consecutive = 0
    stable_since = None
    last_check = len(history)

    for index in replay.index[WARMUP:]:
        proposal = replay.loc[[index], columns]
        estimate = model.predict(proposal)[0].clip(min=0)
        print_decision(replay.loc[index], index, estimate, history, routine, high)

        # Reveal the outcomes only after scoring this proposal.
        completed = replay.loc[[index]].dropna(subset=OUTCOMES)
        if completed.empty:
            continue
        history = pd.concat([history, completed])
        model.fit(history[columns], history[OUTCOMES])
        if len(history) - last_check < CHECK_EVERY and index != replay.index[-1]:
            continue
        current = model.predict(benchmark[columns]).clip(min=0)
        change = np.abs(current - previous) / np.maximum(previous, 1)
        movement = np.quantile(change, 0.90, axis=0)
        checks.append((len(history), movement))
        if np.all(movement <= TOLERANCE):
            consecutive += 1
            if consecutive == REQUIRED_CHECKS:
                stable_since = len(history)
        else:
            consecutive = 0
            stable_since = None
        previous = current
        last_check = len(history)

    print("\nWhen the estimates settle")
    print(f"Every {CHECK_EVERY} completed projects and at the end of the replay, compare estimates "
          f"for the same {BENCHMARK} reserved proposals.")
    print(f"Call estimates stable when the 90th-percentile change for each outcome is "
          f"at most {TOLERANCE:.0%} for {REQUIRED_CHECKS} checks in a row.")
    for count, movement in checks:
        if movement is None:
            print(f"{count:>3} completed projects   starting estimates")
        else:
            print(f"{count:>3} completed projects   effort moved {movement[0]:>5.1%}   "
                  f"defects moved {movement[1]:>5.1%}")
    if stable_since is None:
        print(f"After {len(history)} completed projects, estimates have yet to meet the stability rule.")
    else:
        print(f"Estimates met the stability rule at {stable_since} completed projects "
              "and stayed within tolerance through the end of the replay.")

    print("\nDecisions on the 12 reserved proposals using the final model")
    final_estimates = model.predict(benchmark[columns]).clip(min=0)
    for index, estimate in zip(benchmark.index, final_estimates):
        print_decision(benchmark.loc[index], index, estimate, history, routine, high)
    errors = np.abs(final_estimates - benchmark[OUTCOMES].to_numpy())
    typical_error = np.nanmedian(errors, axis=0)
    print(f"Median absolute error on those proposals was {typical_error[0]:,.1f} staff-months "
          f"and {typical_error[1]:,.0f} defects.")


if __name__ == "__main__":
    main()
