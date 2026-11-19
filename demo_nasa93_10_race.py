"""Compare NASA93 effort forecasts and staffing policies on held-out projects."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
STAFF = ["acap", "pcap"]
TOP = ("vh", "vh")
RATING_NAMES = {"n": "nominal", "h": "high", "vh": "very high"}


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])
    return projects


def fit(history, features, outcome, regression):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  FunctionTransformer(np.log1p), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    model = TransformedTargetRegressor(
        regressor=make_pipeline(prepare, regression), func=np.log1p, inverse_func=np.expm1
    )
    observed = history.dropna(subset=[outcome])
    return model.fit(observed[features], observed[outcome])


def fit_outcomes(history, features):
    return [fit(history, features, outcome, Ridge(alpha=5, solver="lsqr"))
            for outcome in (EFFORT, DEFECTS)]


def predict(models, rows):
    return np.maximum(0, np.column_stack([model.predict(rows) for model in models]))


def forecast_race(projects, features, folds):
    errors = []
    for train, test in folds:
        history, held_out = projects.iloc[train], projects.iloc[test].dropna(subset=[EFFORT])
        baseline = fit(history, [SIZE], EFFORT, LinearRegression())
        richer = fit(history, features, EFFORT, Ridge(alpha=5, solver="lsqr"))
        predictions = predict([baseline, richer], held_out)
        errors.extend(np.abs(predictions - held_out[[EFFORT]].to_numpy()))
    size_error, full_error = np.mean(errors, axis=0)
    answer = "Yes" if full_error < size_error else "No"
    print("1. Does the effort estimate beat a size-only rule?")
    print(f"   {answer}. On {len(errors)} held-out projects, using size and project ratings "
          f"missed by {full_error:,.1f} staff-months on average. "
          f"The size-only curve missed by {size_error:,.1f}.")
    print("   Both estimates use the same five test groups and assume code size is "
          "available when the budget is set.")


def staffing_race(projects, features, folds):
    comparisons = []
    selections = Counter()
    for train, test in folds:
        # Keep recommendation fitting, scoring, and the projects being scored disjoint.
        # Split within each rating pair to retain rare staffing profiles in both samples.
        history = projects.iloc[train]
        groups = list(history.groupby(STAFF).indices.values())
        recommend = np.concatenate([positions[::2] for positions in groups])
        score = np.setdiff1d(np.arange(len(history)), recommend)
        recommendation_history, scoring_history = history.iloc[recommend], history.iloc[score]
        profiles = set(map(tuple, recommendation_history[STAFF].dropna().to_numpy()))
        profiles &= set(map(tuple, scoring_history[STAFF].dropna().to_numpy()))
        if TOP not in profiles:
            continue
        profiles = [TOP, *sorted(profiles - {TOP})]
        adviser = fit_outcomes(recommendation_history, features)
        evaluator = fit_outcomes(scoring_history, features)
        for _, project in projects.iloc[test][features].iterrows():
            options = pd.DataFrame([project.to_dict()] * len(profiles))
            options[STAFF] = pd.DataFrame(profiles, columns=STAFF)
            # Minimize the sum of the two log outcomes, weighting proportional
            # differences in effort and defects equally. Ties favor top staffing.
            choice = np.log1p(predict(adviser, options)).sum(axis=1).argmin()
            selections[profiles[choice]] += 1
            comparisons.append(predict(evaluator, options.iloc[[0, choice]]))

    print("\n2. Is tailored staffing better than always assigning top-rated people?")
    if not comparisons:
        print("   The history gives too few examples of top staffing to run the comparison.")
        return
    top, tailored = np.mean(comparisons, axis=0)
    verdict = (
        "The tailored policy scored better on both measures."
        if np.all(tailored < top)
        else "The tailored policy did not improve on top staffing on either measure."
        if np.all(tailored >= top)
        else "The tailored policy scored better on one measure and tied or trailed on the other."
    )
    print(f"   {verdict} These are model estimates for {len(comparisons)} held-out projects, "
          "with size and other project ratings fixed.")
    print(f"   Always use very-high-rated analysts and programmers: "
          f"{top[0]:,.1f} staff-months and {top[1]:,.0f} defects per project.")
    print(f"   Tailor analyst and programmer ratings to the project: "
          f"{tailored[0]:,.1f} staff-months and {tailored[1]:,.0f} defects per project.")
    print("   The advice gives equal weight to proportional changes in effort and defects.")
    for (analyst, programmer), count in selections.most_common():
        print(f"   Recommended {RATING_NAMES.get(analyst, analyst)} analyst and "
              f"{RATING_NAMES.get(programmer, programmer)} programmer ratings "
              f"for {count} of {len(comparisons)} projects.")
    top_count = projects[STAFF].eq(list(TOP)).all(axis=1).sum()
    print(f"   Only {top_count} historical projects used both top ratings. Separate models "
          "recommended and scored staffing choices. A staffing trial or comparable "
          "observed assignments would be needed to establish what the choices actually change.")


def main():
    projects = read_projects()
    # Size is a known input in both comparisons, despite its MOOT goal marker.
    features = [SIZE] + [name for name in projects if not name.endswith(("+", "-", "X"))]
    folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(projects))
    forecast_race(projects, features, folds)
    staffing_race(projects, features, folds)


if __name__ == "__main__":
    main()
