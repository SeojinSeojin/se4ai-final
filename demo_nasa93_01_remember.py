"""Find historical software delivery benchmarks and budget profiles."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from demo_marketing_01_remember import load_customers


GOALS = ["Kloc+", "Effort-", "Defects-"]


def show_benchmarks(projects):
    outcomes = projects[GOALS].dropna()
    preferred = outcomes.mul([1 if name.endswith("+") else -1 for name in GOALS])
    values = preferred.to_numpy()
    better_or_equal = values[:, None] >= values[None, :]
    strictly_better = values[:, None] > values[None, :]
    dominated = (better_or_equal.all(axis=2) & strictly_better.any(axis=2)).any(axis=0)
    scores = preferred.rank(pct=True).mean(axis=1)
    leaders = scores.loc[~dominated].nlargest(5, keep="all")

    print("1. Which projects delivered the most software for the least effort and fewest bugs?")
    print(f"{len(outcomes)} of {len(projects)} projects have all three measures.")
    print(f"For {(~dominated).sum()} of those projects, no other project did at least as well "
          "on all three measures and better on one.")
    print("The five highest-scoring projects among those trade-offs are below, including ties.")
    print("The ranking averages each project's percentile for size, low effort and low defects.")
    print(f"{'Project ID':>10}  {'CSV line':>8}  {'1,000 lines':>11}  {'Staff-months':>12}  {'Defects':>8}")
    for line, (size, effort, defects) in outcomes.loc[leaders.index].iterrows():
        print(f"{projects.at[line, 'idX']:>10}  {line:>8}  {size:>11,.1f}  "
              f"{effort:>12,.1f}  {defects:>8,.0f}")
    for goal, label, unit in zip(
        GOALS, ("Largest delivery", "Lowest effort", "Fewest defects"),
        ("thousand lines", "staff-months", "defects"),
    ):
        best = preferred[goal].eq(preferred[goal].max())
        lines = preferred.index[best]
        if len(lines):
            ids = ", ".join(projects.loc[lines, "idX"].astype(str))
            print(f"{label} was {outcomes.at[lines[0], goal]:,g} {unit} (project IDs {ids}).")


def show_budget_types(projects):
    # The planning fields in this file are all symbolic under the MOOT convention.
    ratings = projects[[name for name in projects
                        if name[0].islower() and not name.endswith(("+", "-", "X"))]]
    ratings = ratings.apply(lambda column: column.str.strip()).replace("?", np.nan)
    model = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="ignore"),
        KMeans(n_clusters=4, n_init=20, random_state=42),
    )
    with threadpool_limits(limits=1):
        labels = model.fit_predict(ratings)

    print("\n2. Four project types for budget planning")
    print("Groups use planning ratings such as complexity, reliability and hardware constraints.")
    print("Use the historical medians as starting points when the planned scope is comparable.")
    groups = projects.groupby(labels)
    for group in groups["Effort-"].median().sort_values().index:
        members = groups.get_group(group)
        typical = ratings.loc[members.index].mode().iloc[0]
        if typical["time"] == "vh" and typical["stor"] == "vh":
            name = "Tight runtime and memory limits"
            budget = "Include time for performance tuning and memory tests."
        elif typical["cplx"] in ("vh", "xh"):
            name = "Very complex, high-reliability work"
            budget = "Allow extra staff time for integration and reliability testing."
        elif typical["data"] == "l":
            name = "Low data demand, high reliability"
            budget = "Start with a smaller staffing baseline and include reliability checks."
        else:
            name = "High complexity with standard hardware limits"
            budget = "Start with the middle staffing baseline and include integration testing."
        size, effort, defects = members[GOALS].median()
        print(f"\n{name} ({len(members)} projects)")
        print(f"Historical medians were {size:,.1f} thousand lines, {effort:,.1f} staff-months "
              f"and {defects:,.1f} recorded defects.")
        print(budget)


def main():
    projects = load_customers("nasa93dem.csv")
    show_benchmarks(projects)
    show_budget_types(projects)


if __name__ == "__main__":
    main()
