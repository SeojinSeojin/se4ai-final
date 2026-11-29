"""Compare NASA project estimates and staffing advice with simple rules."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from demo_nasa93_01_remember import load_customers
from demo_nasa93_02_guess import proposal_model
from demo_nasa93_07_choose import DEFECTS, EFFORT, SIZE, TARGETS, estimate


STAFF = ["acap", "pcap"]
TOP = "vh"


def staffing_comparison(model, history, held_out):
    pairs = history[STAFF].dropna().drop_duplicates()
    for line, profile in held_out.iterrows():
        plans = pd.DataFrame([profile] * (len(pairs) + 1)).reset_index(drop=True)
        plans.loc[0, STAFF] = TOP
        plans.loc[1:, STAFF] = pairs.to_numpy()
        forecasts = estimate(model, plans)
        top = forecasts.iloc[0]
        advice = forecasts.loc[forecasts[EFFORT].le(top[EFFORT])].sort_values(
            [DEFECTS, EFFORT], kind="stable"
        ).iloc[0]
        yield advice - top


def main():
    projects = load_customers("nasa93dem.csv").dropna(subset=[SIZE, *TARGETS])
    projects = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)]
    profiles, model = proposal_model(projects)
    size_only = np.empty(len(projects))
    full = np.empty((len(projects), len(TARGETS)))
    staffing = []
    for train, test in KFold(n_splits=5, shuffle=True, random_state=42).split(projects):
        history, held_out = profiles.iloc[train], profiles.iloc[test]
        outcomes = projects.iloc[train][TARGETS]
        baseline = LinearRegression().fit(np.log(history[[SIZE]]), np.log(outcomes[EFFORT]))
        size_only[test] = np.exp(baseline.predict(np.log(held_out[[SIZE]])))
        model.fit(history, outcomes)
        full[test] = estimate(model, held_out)
        staffing.extend(staffing_comparison(model, history, held_out))

    size_error = mean_absolute_error(projects[EFFORT], size_only)
    effort_error, defect_error = mean_absolute_error(
        projects[TARGETS], full, multioutput="raw_values"
    )
    print(f"Each of {len(projects)} historical projects was held out once. "
          "Both estimates used the same five training and test splits.")
    print("\n1. Does the effort estimate beat code size alone?")
    answer = ("Yes." if effort_error < size_error else
              "No." if effort_error > size_error else "They tied.")
    print(f"{answer} On average, the size-and-ratings estimate missed by "
          f"{effort_error:,.1f} staff-months per project. The size-only rule "
          f"missed by {size_error:,.1f}.")
    print("The size-only rule fits a power curve to historical size and effort. "
          "The test uses recorded code size as a stand-in for planned size.")

    differences = pd.DataFrame(staffing)
    fewer_defects = differences[DEFECTS].lt(0).sum()
    less_effort = differences[EFFORT].lt(0).sum()
    top_count = profiles[STAFF].eq(TOP).all(axis=1).sum()
    print("\n2. Is the staffing advice better than always assigning top-rated people?")
    print("We treat very high analyst and programmer capability as top-rated. "
          "For each held-out profile, we keep scope and all other ratings fixed. "
          "We pick the fewest predicted defects within the top team's estimated effort, "
          "using lower effort to break ties.")
    print(f"The model favored the advice on predicted defects for {fewer_defects} of "
          f"{len(projects)} projects and on predicted effort for {less_effort}. "
          f"Across all projects, the forecast savings averaged "
          f"{-differences[EFFORT].mean():,.1f} staff-months and "
          f"{-differences[DEFECTS].mean():,.1f} recorded defects per project.")
    print(f"Whether it works better in practice is unknown. Only {top_count} projects "
          "actually used top-rated analysts and programmers, and the archive records "
          "one staffing choice per project. On actual held-out staffing profiles, "
          f"defect forecasts missed by {defect_error:,.0f} defects on average.")


if __name__ == "__main__":
    main()
