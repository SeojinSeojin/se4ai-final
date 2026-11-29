"""Compare effort estimates and staffing scenarios for the NASA93 archive."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = [EFFORT, DEFECTS]
STAFF = ["acap", "pcap"]
RATINGS = ("vl", "l", "n", "h", "vh", "xh")


def load_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.loc[:, ~projects.columns.str.endswith("X")].replace("?", np.nan)
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects


def size_transform():
    return make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p))


def project_model(features):
    numeric = [name for name in features if name[0].isupper() and name != SIZE]
    symbolic = [name for name in features if not name[0].isupper()]
    encode = ColumnTransformer([
        ("size", make_pipeline(size_transform(), StandardScaler()), [SIZE]),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(encode, Ridge(alpha=4))


def staffing_predictions(model, train, test):
    observed = train[STAFF].dropna()
    highest = tuple(max(observed[name], key=RATINGS.index) for name in STAFF)
    # Include the benchmark first so it wins exact ties.
    options = [highest]
    options.extend(profile for profile in observed.drop_duplicates().itertuples(
        index=False, name=None
    ) if profile != highest)
    estimates = np.array([
        model.predict(test.assign(**dict(zip(STAFF, profile))))
        for profile in options
    ])
    # Summed log outcomes give effort and defects equal weight on a proportional scale.
    preferred = np.maximum(estimates, 0).sum(axis=2).argmin(axis=0)
    choice = estimates[preferred, np.arange(len(test))]
    return estimates[0], choice, np.count_nonzero(preferred), highest


def original_units(logged):
    return np.expm1(logged).clip(min=0)


def compare(projects):
    features = [name for name in projects if not name.endswith(("+", "-"))] + [SIZE]
    inputs = projects[features]
    context = inputs.drop(columns=STAFF)
    groups = pd.util.hash_pandas_object(context, index=False)
    actual = projects[OUTCOMES].to_numpy()
    size_only = np.empty(len(projects))
    full = np.empty_like(actual)
    top_staff = np.empty_like(actual)
    advice = np.empty_like(actual)
    switches = 0
    benchmarks = set()
    for train, test in GroupKFold(n_splits=5).split(inputs, groups=groups):
        training, held_out = inputs.iloc[train], inputs.iloc[test]
        logged = np.log1p(actual[train])
        baseline = make_pipeline(size_transform(), LinearRegression())
        baseline.fit(training[[SIZE]], logged[:, 0])
        size_only[test] = baseline.predict(held_out[[SIZE]])
        model = project_model(features).fit(training, logged)
        full[test] = model.predict(held_out)
        top_staff[test], advice[test], changed, highest = staffing_predictions(
            model, training, held_out
        )
        switches += changed
        benchmarks.add(highest)

    return (
        mean_absolute_error(actual[:, 0], original_units(size_only)),
        mean_absolute_error(actual, original_units(full), multioutput="raw_values"),
        original_units(top_staff).mean(axis=0),
        original_units(advice).mean(axis=0),
        switches,
        benchmarks,
    )


def main():
    projects = load_projects().dropna(subset=OUTCOMES)
    baseline_error, errors, top, advised, switches, benchmarks = compare(projects)
    print("NASA93 software budget and staffing review")
    print(f"Five held-out groups cover {len(projects)} projects with recorded effort and defects.")
    print("Projects with identical scope and non-staff ratings stayed in the same group.")
    print("Recorded code size stands in for the size estimate available at budgeting time.")

    print("\n1. Does the effort estimate beat code size alone?")
    if errors[0] < baseline_error:
        print("Yes, on these held-out projects.")
    elif errors[0] > baseline_error:
        print("No, code size alone had the smaller average error.")
    else:
        print("The two estimates tied on average error.")
    print(f"Average miss in either direction: {baseline_error:,.1f} staff-months for "
          f"the fitted size-only rule and {errors[0]:,.1f} for size plus project ratings.")

    print("\n2. Is the staffing advice better than always assigning top-rated people?")
    print("Top-rated means the highest analyst and programmer capability ratings in "
          "the training records.")
    if len(benchmarks) == 1:
        highest = next(iter(benchmarks))
        known = projects[STAFF].eq(dict(zip(STAFF, highest))).all(axis=1).sum()
        print(f"Only {known} projects actually used that combination.")
    print("Each comparison keeps scope and other ratings fixed. The model chooses "
          "among staffing combinations seen in training, weighing proportional "
          "changes in staff-months and defects equally.")
    print(f"Top-rated staffing projects {top[0]:,.1f} staff-months and {top[1]:,.0f} "
          "defects per project on average.")
    print(f"Model advice projects {advised[0]:,.1f} staff-months and {advised[1]:,.0f} "
          f"defects, choosing a different pairing for {switches} of {len(projects)} projects.")
    if np.all(advised <= top) and np.any(advised < top):
        print("The projections favor the model's advice.")
    elif np.all(top <= advised) and np.any(top < advised):
        print("The projections favor top-rated staffing.")
    elif np.array_equal(advised, top):
        print("The two rules tie in the projections.")
    else:
        print("The projections show a trade-off between effort and defects.")
    print(f"With actual staffing entered, the model missed by {errors[1]:,.0f} defects "
          "per held-out project on average.")
    print("Whether the advice actually beats top-rated staffing remains unknown. "
          "The archive records one staffing decision per project, and the same model "
          "both chooses and scores the alternatives.")


if __name__ == "__main__":
    main()
