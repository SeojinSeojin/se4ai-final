"""Compare NASA93 effort forecasts and staffing scenarios on held-out projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
STAFF = ["acap", "pcap"]
RATING_ORDER = ("vl", "l", "n", "h", "vh", "xh")


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str, skipinitialspace=True)
    projects = projects.loc[:, ~projects.columns.str.endswith("X")]
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def forecast_model(inputs, size_only=False):
    categories = [name for name in inputs if name[0].islower()]
    size = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p),
    )
    transforms = [("size", size, [SIZE])]
    if categories:
        ratings = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        )
        transforms.append(("ratings", ratings, categories))
    regression = LinearRegression() if size_only else Ridge(alpha=1.0)
    return TransformedTargetRegressor(
        regressor=make_pipeline(ColumnTransformer(transforms), regression),
        func=np.log1p,
        inverse_func=np.expm1,
    )


def predict(model, projects):
    return np.maximum(model.predict(projects), 0)


def staffing_scenarios(train, test, model, top):
    # Consider alternatives with at least five historical examples in the
    # training fold. Always include the client's rule for comparison.
    counts = train.groupby(STAFF).size()
    profiles = [top] + [
        profile for profile, count in counts.items() if count >= 5 and profile != top
    ]
    forecasts = []
    for analyst, programmer in profiles:
        scenario = test.assign(acap=analyst, pcap=programmer)
        forecasts.append(predict(model, scenario))
    forecasts = np.stack(forecasts, axis=1)
    best_people = forecasts[:, 0]
    acceptable = forecasts[:, :, 1] <= best_people[:, None, 1]
    effort = np.where(acceptable, forecasts[:, :, 0], np.inf)
    choices = effort.argmin(axis=1)
    return best_people, forecasts[np.arange(len(test)), choices], choices != 0


def main():
    projects = load_projects().dropna(subset=[EFFORT, DEFECTS]).reset_index(drop=True)
    # Size is a planning input even though MOOT marks it as a maximize goal.
    inputs = [
        name for name in projects if name == SIZE or not name.endswith(("+", "-"))
    ]
    top = tuple(
        max(projects[name].dropna(), key=RATING_ORDER.index) for name in STAFF
    )
    actual = projects[[EFFORT, DEFECTS]].to_numpy()
    size_only = np.empty(len(projects))
    full = np.empty_like(actual)
    best_people = np.empty_like(actual)
    advice = np.empty_like(actual)
    switched = np.zeros(len(projects), dtype=bool)

    folds = KFold(n_splits=5, shuffle=True, random_state=93)
    for training, held_out in folds.split(projects):
        train, test = projects.iloc[training], projects.iloc[held_out]
        baseline = forecast_model([SIZE], size_only=True).fit(train, train[EFFORT])
        model = forecast_model(inputs).fit(train[inputs], train[[EFFORT, DEFECTS]])
        size_only[held_out] = predict(baseline, test)
        full[held_out] = predict(model, test[inputs])
        best_people[held_out], advice[held_out], switched[held_out] = staffing_scenarios(
            train, test[inputs], model, top
        )

    size_error = mean_absolute_error(actual[:, 0], size_only)
    effort_error, defect_error = mean_absolute_error(actual, full, multioutput="raw_values")
    wins = np.count_nonzero(abs(full[:, 0] - actual[:, 0]) < abs(size_only - actual[:, 0]))
    answer = "Yes" if effort_error < size_error else "No"
    print(f"NASA93 budget check | {len(projects)} historical projects, five held-out folds")
    print("Each project was forecast by models trained on other projects.")
    print()
    print(f"1. Does the estimate beat code size alone? {answer}, on average in this test.")
    print(f"   Size-only rule fitted to the historical data   {size_error:,.1f} staff-months off")
    print(f"   Size plus project and staffing ratings         {effort_error:,.1f} staff-months off")
    print(f"   The richer estimate was closer on {wins} of {len(projects)} projects.")
    print()
    print("2. Is tailored staffing better than always using top-rated people?")
    print("   This history cannot establish that it is. Here is what the model projects.")
    print("   Top-rated staffing means the highest recorded analyst and programmer ratings.")
    print("   Tailored staffing picks the lowest forecast effort without raising forecast")
    print("   defects, holding planned size and all other ratings fixed.")
    print(f"   The model picked a different staffing profile for {switched.sum()} projects.")
    print("                              Mean staff-months   Mean defects")
    for label, estimates in [("Always top-rated", best_people), ("Tailored staffing", advice)]:
        effort, defects = estimates.mean(axis=0)
        print(f"   {label:24} {effort:15,.1f} {defects:14,.1f}")
    observed_top = (projects[STAFF] == pd.Series(top, index=STAFF)).all(axis=1).sum()
    print(f"   Only {observed_top} projects actually used the top-rated pairing. With recorded")
    print("   staffing, the model missed by an average of")
    print(f"   {effort_error:,.1f} staff-months and {defect_error:,.0f} defects.")
    print("   The projects were staffed only once, so projected savings are unverified.")


if __name__ == "__main__":
    main()
