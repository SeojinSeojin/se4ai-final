"""Backtest effort estimates and staffing choices on NASA93 projects."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT, DEFECTS = "Effort-", "Defects-"
OUTCOMES = [EFFORT, DEFECTS]
STAFF = ["acap", "pcap", "pcon", "apex", "plex", "ltex"]
RANK = {rating: rank for rank, rating in enumerate(("vl", "l", "n", "h", "vh", "xh"))}
MAX_SIZE_RATIO = 2


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    projects.columns = projects.columns.str.strip()
    for name in projects.columns:
        if name.endswith("X"):
            continue
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.drop(columns=[name for name in projects if name.endswith("X")])


def project_model(inputs):
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if not name[0].isupper()]
    features = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         numeric),
        ("ratings", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                  OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    return make_pipeline(features, Ridge(alpha=5, solver="lsqr"))


def staffing_choices(test, groups, inputs, effort_model, defect_model):
    """Compare the two rules on matched pairs using recorded outcomes."""
    eligible = test.dropna(subset=OUTCOMES + STAFF)
    comparisons = []
    for group, peers in eligible.groupby(groups):
        for first, second in combinations(peers.index, 2):
            pair = peers.loc[[first, second]]
            size = pair[SIZE]
            if size.max() / size.min() > MAX_SIZE_RATIO:
                continue
            ratings = pair[STAFF].apply(lambda column: column.map(RANK))
            top_scores = ratings.sum(axis=1)
            if ratings.isna().any().any() or top_scores.nunique() != 2:
                continue

            # Give both staffing profiles the same scope for the model's decision.
            scenarios = pair[inputs].assign(**{SIZE: np.log(size).mean()})
            model_scores = effort_model.predict(scenarios) + defect_model.predict(scenarios)
            model_pick = pair.index[model_scores.argmin()]
            top_pick = top_scores.idxmax()
            # Score the chosen historical records in comparable per-KLOC units.
            rates = pair[OUTCOMES].div(size, axis=0)
            comparisons.append((
                group, model_pick == top_pick, rates.loc[model_pick], rates.loc[top_pick]
            ))
    return comparisons


def report_staffing(comparisons):
    print("\n2. Is the model's staffing advice better than picking the top-rated people?")
    print("The top-rated rule gives equal weight to analyst and programmer capability, "
          "staff continuity, and three kinds of experience.")
    print("Each matchup uses two held-out projects with the same recorded non-staff "
          "settings and code sizes within a factor of two. Tied staff ratings are skipped.")
    print("The model compares the two staff profiles at a common size and gives equal "
          "weight to proportional changes in effort and defects.")
    if not comparisons:
        print("The records contain no eligible matchups. They cannot answer this question.")
        return

    groups, same_pick, model_rates, top_rates = zip(*comparisons)
    model, top = np.asarray(model_rates), np.asarray(top_rates)
    print(f"The rules picked the same team in {sum(same_pick)} of {len(comparisons)} "
          f"matchups, drawn from {len(set(groups))} distinct project settings.")
    print("The combined measure multiplies staff-months per thousand lines by "
          "defects per thousand lines. Lower is better.")
    # Use the same proportional trade-off to judge the recorded rates.
    model_score = model.prod(axis=1)
    top_score = top.prod(axis=1)
    ties = np.isclose(model_score, top_score)
    wins = np.count_nonzero((model_score < top_score) & ~ties)
    losses = np.count_nonzero((model_score > top_score) & ~ties)
    if wins > losses:
        verdict = "The model won more historical matchups on the combined measure."
    elif wins < losses:
        verdict = "The top-rated rule won more historical matchups on the combined measure."
    else:
        verdict = "Neither rule won more historical matchups on the combined measure."
    print(f"{verdict} Model wins {wins}, top-rated wins {losses}, "
          f"ties {ties.sum()} across {len(comparisons)} matchups.")
    for index, unit in enumerate(("staff-months", "defects")):
        print(f"  Average recorded {unit} per thousand lines of code "
              f"was {model[:, index].mean():,.1f} for the model's picks "
              f"and {top[:, index].mean():,.1f} for the top-rated picks.")
    print("Some projects appear in multiple matchups. These records show what happened "
          "with the teams actually assigned. They cannot establish what would happen "
          "if a different team staffed the same project.")


def main():
    projects = load_projects().dropna(subset=[SIZE, EFFORT])
    projects = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)].copy()
    projects[DEFECTS] = projects[DEFECTS].where(projects[DEFECTS].ge(0))
    inputs = [SIZE] + [name for name in projects if not name.endswith(("+", "-"))]
    context = [name for name in inputs if name != SIZE and name not in STAFF]
    groups = projects.groupby(context, dropna=False).ngroup()
    observed, size_estimates, model_estimates, comparisons = [], [], [], []

    # Hold out entire project contexts so matched candidates share a test fold.
    for train_index, test_index in GroupKFold(n_splits=5).split(projects, groups=groups):
        train, test = projects.iloc[train_index].copy(), projects.iloc[test_index]
        train[SIZE] = np.log(train[SIZE])
        known_defects = train.dropna(subset=[DEFECTS])
        logged_effort = np.log(train[EFFORT])
        size_model = LinearRegression().fit(train[[SIZE]], logged_effort)
        effort_model = project_model(inputs).fit(train[inputs], logged_effort)
        defect_model = project_model(inputs).fit(
            known_defects[inputs], np.log1p(known_defects[DEFECTS])
        )

        features = test[inputs].assign(**{SIZE: np.log(test[SIZE])})
        observed.extend(test[EFFORT])
        size_estimates.extend(np.exp(size_model.predict(features[[SIZE]])))
        model_estimates.extend(np.exp(effort_model.predict(features)))
        comparisons.extend(staffing_choices(test, groups, inputs, effort_model, defect_model))

    size_error = mean_absolute_error(observed, size_estimates)
    model_error = mean_absolute_error(observed, model_estimates)
    print("NASA93 budget and staffing backtest")
    print(f"Each of {len(observed)} projects was tested using models trained on other "
          "project groups. Historical code size stands in for the size known at planning time.")
    print("\n1. Does the effort estimate beat the code-size rule?")
    if np.isclose(size_error, model_error):
        print("The approaches tied on average absolute error.")
    elif model_error < size_error:
        print("Yes. Including the project ratings reduced average absolute error.")
    else:
        print("No. The code-size rule had lower average absolute error.")
    print(f"  Average miss in staff-months was {size_error:,.1f} for the size-only "
          f"rule and {model_error:,.1f} for the model with project ratings.")
    print("  The size-only rule learns how effort scales with lines of code from the "
          "same training projects.")
    report_staffing(comparisons)


if __name__ == "__main__":
    main()
