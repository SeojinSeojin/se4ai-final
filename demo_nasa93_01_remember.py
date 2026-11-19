"""Compare NASA projects and find historical effort bands for budgeting."""

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from demo_marketing_01_remember import load_customers


def show_tradeoffs(projects):
    outcomes = ["Kloc", "Effort", "Defects"]
    complete = projects.dropna(subset=outcomes)
    values = complete[outcomes].to_numpy() * [1, -1, -1]
    dominates = (values[:, None] >= values).all(axis=2) & (
        values[:, None] > values
    ).any(axis=2)
    leaders = complete.loc[~dominates.any(axis=0), outcomes].sort_values("Kloc")

    print("WHICH PROJECTS DELIVERED THE BEST TRADE-OFFS?")
    print("Every project below is on the trade-off frontier. To improve on one")
    print("of its three outcomes, you would have to give up ground on another.")
    print(f"{len(leaders)} standouts among {len(complete)} projects with all three outcomes.")
    largest = leaders["Kloc"].idxmax()
    leanest = leaders.sort_values(["Effort", "Defects"]).index[0]
    print(f"Most code delivered was on CSV line {largest}.")
    print(f"Lowest effort and fewest defects were both on CSV line {leanest}.")
    print(leaders.rename(columns={
        "Kloc": "Thousands of lines", "Effort": "Staff-months", "Defects": "Defects",
    }).rename_axis("CSV line").to_string())
    print("CSV line numbers count the header as line 1.")


def show_budget_groups(projects):
    history = projects.dropna(subset=["Kloc", "Effort"])
    size = history[["Kloc"]]
    model = DecisionTreeRegressor(max_leaf_nodes=4, min_samples_leaf=10, random_state=42)
    model.fit(size, np.log1p(history["Effort"]))
    groups = history.groupby(model.apply(size))

    print("\nPROJECT TYPES FOR BUDGETING")
    print(f"The size bands group {len(history)} past projects by historical effort.")
    print("Use estimated lines of code to choose a band for a new budget.")
    print("Start with the median effort and use the middle half of past efforts")
    print("to explore budget scenarios. Defects are historical counts.")

    bands = sorted((group for _, group in groups), key=lambda group: group["Kloc"].min())
    cutoffs = sorted(model.tree_.threshold[model.tree_.feature >= 0])
    for name, group, lower, upper in zip(
        ["Small", "Mid-sized", "Large", "Very large"], bands,
        [None, *cutoffs], [*cutoffs, None],
    ):
        if lower is None:
            size_range = f"up to {upper:g}"
        elif upper is None:
            size_range = f"over {lower:g}"
        else:
            size_range = f"over {lower:g} and up to {upper:g}"
        low, median, high = group["Effort"].quantile([0.25, 0.5, 0.75])
        print(f"\n{name} ({size_range} thousand lines, {len(group)} projects)")
        print(f"  {median:,.0f} staff-months median, {low:,.0f}–{high:,.0f} middle half")
        print(f"  {group['Defects'].median():,.0f} recorded defects at the median")


def main():
    projects = load_customers("nasa93dem.csv")
    show_tradeoffs(projects)
    show_budget_groups(projects)


if __name__ == "__main__":
    main()
