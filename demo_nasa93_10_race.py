"""Compare effort forecasts and staffing scenarios on NASA93 projects."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
CAPABILITY = ["acap", "pcap"]
RATINGS = ("vl", "l", "n", "h", "vh", "xh")
UNITS = {EFFORT: "staff-months", DEFECTS: "defects"}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    projects = projects.loc[:, ~projects.columns.str.endswith("X")].copy()
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.dropna(subset=[SIZE, EFFORT, DEFECTS]).reset_index(drop=True)


def fit_forecast(training, features, target, size_only=False):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    prepare = ColumnTransformer([
        ("size", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = TransformedTargetRegressor(
        regressor=make_pipeline(prepare, LinearRegression() if size_only else Ridge(alpha=5)),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return model.fit(training[features], training[target])


def staffing_scenarios(training, held_out, features, models, top):
    observed_pairs = training[CAPABILITY].dropna()
    pairs = observed_pairs.value_counts()
    if top not in pairs:
        return None
    # Restrict the comparison to sizes spanned by historical top-staffed projects.
    top_rows = observed_pairs.index[(observed_pairs == top).all(axis=1)]
    top_sizes = training.loc[top_rows, SIZE]
    eligible = held_out.loc[held_out[SIZE].between(top_sizes.min(), top_sizes.max())]
    if eligible.empty:
        return None

    # Keep scope and every other rating fixed. Offer only jointly observed pairs.
    ordered_pairs = [top, *(pair for pair in pairs.index if pair != top)]
    scenarios = pd.concat([
        eligible[features].assign(acap=analyst, pcap=programmer)
        for analyst, programmer in ordered_pairs
    ])
    estimates = np.stack([
        models[target].predict(scenarios).clip(min=0).reshape(len(ordered_pairs), -1)
        for target in UNITS
    ], axis=-1)
    top_estimates = estimates[0]
    # Equal weight for proportional changes in effort and defects, on a log scale.
    scores = (np.log1p(estimates) - np.log1p(top_estimates)).mean(axis=-1)
    best = scores.argmin(axis=0)
    return top_estimates, estimates[best, np.arange(len(eligible))], best != 0


def main():
    projects = load_projects()
    features = [name for name in projects if name == SIZE or not name.endswith(("+", "-"))]
    top = tuple(max(projects[name].dropna(), key=RATINGS.index) for name in CAPABILITY)
    top_count = (projects[CAPABILITY] == top).all(axis=1).sum()

    forecasts = pd.DataFrame(index=projects.index, columns=["size only", *UNITS], dtype=float)
    comparisons = []
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    for train_rows, test_rows in folds.split(projects):
        training, held_out = projects.iloc[train_rows], projects.iloc[test_rows]
        baseline = fit_forecast(training, [SIZE], EFFORT, size_only=True)
        forecasts.loc[held_out.index, "size only"] = baseline.predict(held_out[[SIZE]]).clip(min=0)
        models = {}
        for target in UNITS:
            models[target] = fit_forecast(training, features, target)
            forecasts.loc[held_out.index, target] = (
                models[target].predict(held_out[features]).clip(min=0)
            )
        comparison = staffing_scenarios(training, held_out, features, models, top)
        if comparison is not None:
            comparisons.append(comparison)

    baseline_error = mean_absolute_error(projects[EFFORT], forecasts["size only"])
    model_error = mean_absolute_error(projects[EFFORT], forecasts[EFFORT])
    defect_error = mean_absolute_error(projects[DEFECTS], forecasts[DEFECTS])
    print(f"NASA93 budget review | {len(projects)} historical projects")
    print("Every project's forecasts came from models trained on other projects (five groups).")
    print("\n1. Does the effort estimate beat code size alone?")
    answer = "Yes" if model_error < baseline_error else "No"
    change = abs(model_error - baseline_error)
    print(f"   {answer} on these projects. The average forecast missed by {model_error:,.1f} "
          f"staff-months with project ratings and {baseline_error:,.1f} with code size alone.")
    print(f"   That is a difference of {change:,.1f} staff-months per project. "
          "The size-only rule fits a power-style curve to past size and effort.")

    print("\n2. Is the staffing advice better than always assigning top-rated people?")
    print(f"   Top-rated means the highest observed analyst and programmer capability "
          f"({top[0]} and {top[1]}, both very high in NASA93). "
          f"Only {top_count} projects recorded both.")
    if comparisons:
        top_estimates, recommended, changed = (
            np.concatenate(items) for items in zip(*comparisons)
        )
        print(f"   For {len(changed)} of {len(projects)} projects, past top-staffed projects "
              "covered the same size range.")
        print(f"   Giving proportional changes in effort and defects equal weight, the model "
              f"preferred another staffing combination in {changed.sum()} of those "
              f"{len(changed)} cases.")
        print("   Average projected outcome per project (model advice vs. always top-rated):")
        for column, unit in enumerate(UNITS.values()):
            print(f"     {recommended[:, column].mean():,.1f} vs. "
                  f"{top_estimates[:, column].mean():,.1f} {unit}")
    print(f"   Defect forecasts for recorded staffing missed by {defect_error:,.1f} "
          "defects per project on average.")
    print("   Bottom line: NASA93 cannot establish that the advice works better in practice. "
          "Each project records one staffing choice, so outcomes under different staffing "
          "are projections. The comparison holds code size fixed and has no staffing pay "
          "or availability data.")


if __name__ == "__main__":
    main()
