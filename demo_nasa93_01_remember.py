"""Find historical trade-offs and project types in the NASA93 records."""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
TYPES = [
    "Smaller jobs with nominal computing constraints",
    "Larger jobs with nominal computing constraints",
    "Large jobs with tight computing constraints",
    "High-complexity jobs",
]


def show_leaders(projects):
    objectives = [name for name in projects if name.endswith(("+", "-"))]
    complete = projects.dropna(subset=objectives)
    scores = complete[objectives] * [
        1 if name.endswith("+") else -1 for name in objectives
    ]
    leaders = complete.loc[
        [not (scores.ge(row).all(axis=1) & scores.gt(row).any(axis=1)).any()
         for _, row in scores.iterrows()]
    ].sort_values(SIZE)

    print("1. Which projects delivered the best trade-offs?")
    print(f"Across {len(complete)} projects with all three results, these {len(leaders)} "
          "are the benchmarks.")
    print("Each has no peer that delivered at least as much code with at most as much")
    print("effort and at most as many defects, and did strictly better on one or more.")
    print(f"{'Project ID':>10} {'CSV line':>9} {'1,000 lines':>12}"
          f" {'Staff-months':>14} {'Defects':>10}")
    for line, project, size, effort, defects in leaders[
        ["idX", SIZE, EFFORT, DEFECTS]
    ].itertuples(name=None):
        print(f"{project:>10} {line:>9} {size:>12,.1f} {effort:>14,.1f} {defects:>10,.0f}")


def show_types(projects):
    drivers = [name for name in projects if not name.endswith(("+", "-", "X"))]
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if name[0].islower()]
    preprocess = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder()), symbolic),
    )
    model = make_pipeline(preprocess, KMeans(n_clusters=4, random_state=42, n_init=20))
    with threadpool_limits(limits=1):
        groups = projects.groupby(model.fit_predict(projects[drivers]))
    by_effort = sorted((group for _, group in groups), key=lambda g: g[EFFORT].median())

    print("\n2. Which project types can Morgan budget for differently?")
    print(f"Four types cover all {len(projects)} projects. Membership comes from recorded")
    print("project ratings such as complexity, team capability, and computing constraints.")
    print("Use the historical median effort as an initial staff-month benchmark.")
    print("The middle half of observed effort shows how much budgets can vary within a type.")
    duplicate_ids = projects["idX"].duplicated(keep=False)
    for name, group in zip(TYPES, by_effort):
        size, effort, defects = group[[SIZE, EFFORT, DEFECTS]].median()
        low, high = group[EFFORT].quantile([0.25, 0.75])
        print(f"\n  {name} ({len(group)} projects)")
        print(f"  Median effort {effort:,.0f} staff-months, with the middle half "
              f"between {low:,.0f} and {high:,.0f}.")
        print(f"  Median delivery {size:,.1f} thousand lines and "
              f"{defects:,.1f} recorded defects.")
        ids = [
            f"{project} (CSV line {line})" if duplicate_ids[line] else str(project)
            for line, project in group["idX"].items()
        ]
        print("  Project IDs " + ", ".join(ids))


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2  # The header is on CSV line 1.
    show_leaders(projects)
    show_types(projects)


if __name__ == "__main__":
    main()
