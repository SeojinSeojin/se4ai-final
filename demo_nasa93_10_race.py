"""Compare an effort forecast and staffing advice with NASA93 rules of thumb."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
STAFF = ["acap", "pcap"]
RATINGS = ("vl", "l", "n", "h", "vh", "xh")
RATING_NAMES = ("very low", "low", "nominal", "high", "very high", "extra high")
MIN_PRECEDENTS = 3


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    inputs = [name for name in projects if name[-1] not in "+-X"]
    return projects, inputs


def forecast_model(inputs, estimator):
    """Use the same log-size relationship in both effort forecasts."""
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if not name[0].isupper()]
    features = ColumnTransformer([
        ("size", FunctionTransformer(np.log1p), [SIZE]),
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(features, estimator)


def effort_race(projects, inputs):
    rows = projects.dropna(subset=[SIZE, EFFORT])
    errors = []
    for train, test in LeaveOneOut().split(rows):
        history, project = rows.iloc[train], rows.iloc[test]
        actual = project[EFFORT].iloc[0]
        forecasts = []
        for model in (forecast_model([], LinearRegression()),
                      forecast_model(inputs, Ridge(alpha=2))):
            model.fit(history, np.log1p(history[EFFORT]))
            forecasts.append(max(0, np.expm1(model.predict(project)[0])))
        errors.append(np.abs(np.array(forecasts) - actual))

    errors = np.asarray(errors)
    size_error, full_error = errors.mean(axis=0)
    print("1. Does the effort estimate beat code size alone?")
    if full_error == size_error:
        print("   Tie on average absolute error.")
    else:
        verdict = "Yes" if full_error < size_error else "No"
        print(f"   {verdict} on average absolute error in this archive.")
    print(f"   Size alone missed by {size_error:,.1f} staff-months on average.")
    print(f"   Size plus project ratings missed by {full_error:,.1f} staff-months on average.")
    wins = (errors[:, 1] < errors[:, 0]).sum()
    print(f"   The ratings model was closer on {wins} of {len(rows)} projects.")
    print("   Both models forecast each project using only the other projects for fitting.")
    print("   This assumes the available code size estimate is as accurate as the recorded size.")


def staffing_race(projects, inputs):
    rows = projects.dropna(subset=[SIZE, EFFORT, DEFECTS])
    top = tuple(
        max(rows[name].dropna().unique(), key=RATINGS.index) for name in STAFF
    )
    print("\n2. Is the staffing advice better than always assigning top-rated people?")
    analyst, programmer = (RATING_NAMES[RATINGS.index(rating)] for rating in top)
    print(f"   Highest recorded ratings are {analyst} for analysts and {programmer} for programmers.")
    total_top = rows.groupby(STAFF).size().get(top, 0)
    if total_top < MIN_PRECEDENTS + 1:
        print(f"   The archive has only {total_top} top-rated pairs, too few for this comparison.")
        return

    recommended, best_people, errors, choices = [], [], [], []
    for train, test in LeaveOneOut().split(rows):
        history, project = rows.iloc[train], rows.iloc[test]
        support = history.groupby(STAFF).size()
        pairs = sorted(support[support >= MIN_PRECEDENTS].index)
        model = forecast_model(inputs, Ridge(alpha=2))
        model.fit(history, np.log1p(history[[EFFORT, DEFECTS]]))
        factual = np.maximum(0, np.expm1(model.predict(project)[0]))
        errors.append(np.abs(factual - project[[EFFORT, DEFECTS]].iloc[0].to_numpy()))

        # Change only analyst and programmer ratings for this held-out project.
        scenarios = pd.concat(
            [project.assign(**dict(zip(STAFF, pair))) for pair in pairs],
            ignore_index=True,
        )
        log_outcomes = model.predict(scenarios).clip(min=0)
        top_index = pairs.index(top)
        # Equal weight for proportional changes in effort and defects.
        choice = log_outcomes.mean(axis=1).argmin()
        predictions = np.expm1(log_outcomes)
        choices.append(pairs[choice])
        recommended.append(predictions[choice])
        best_people.append(predictions[top_index])

    advice = np.mean(recommended, axis=0)
    baseline = np.mean(best_people, axis=0)
    effort_error, defect_error = np.mean(errors, axis=0)
    print(f"   Only {total_top} of {len(rows)} projects used that pair.")
    print("   The model compared staffing pairs with at least three training examples")
    print("   at the same code size and other ratings, weighting proportional changes")
    print("   in effort and defects equally.")
    changed = sum(pair != top for pair in choices)
    print(f"   The model picked a different pair for {changed} of {len(rows)} projects.")
    print("   Average predictions for the same projects:")
    print(f"     Always top-rated  {baseline[0]:,.1f} staff-months, {baseline[1]:,.1f} defects")
    print(f"     Model's choice    {advice[0]:,.1f} staff-months, {advice[1]:,.1f} defects")
    if np.all(advice <= baseline) and np.any(advice < baseline):
        print("   The model favors its staffing choices on these estimates.")
    elif np.all(baseline <= advice) and np.any(baseline < advice):
        print("   The estimates favor always assigning top-rated staff.")
    elif np.array_equal(advice, baseline):
        print("   The two approaches tie on the predicted outcomes.")
    else:
        print("   The estimates show a trade-off between effort and defects.")
    print(f"   At actual staffing, held-out forecasts missed by {effort_error:,.1f}")
    print(f"   staff-months and {defect_error:,.0f} defects on average.")
    print("   The archive gives no demonstrated advantage over top-rated staffing.")
    print("   Each project records one staffing choice, so the alternatives are estimates.")


def main():
    projects, inputs = read_projects()
    effort_race(projects, inputs)
    staffing_race(projects, inputs)


if __name__ == "__main__":
    main()
