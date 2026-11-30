"""Compare historical NASA projects and summarize budget reference groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extremely high",
}
DRIVERS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "time": "runtime constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "tool support",
    "sced": "schedule rating",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        projects[name] = projects[name].str.strip().replace("?", np.nan)
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])
    # Preserve the recorded ID and disambiguate repeated IDs using CSV row numbers.
    repeated = projects["idX"].duplicated(keep=False)
    projects.loc[repeated, "idX"] = [
        f"{project_id} (row {index + 2})"
        for index, project_id in projects.loc[repeated, "idX"].items()
    ]
    return projects


def report_tradeoffs(projects, goals):
    print("\n1. Which projects delivered the best trade-offs?")
    complete = projects.dropna(subset=goals)
    if complete.empty:
        print("No project has all three outcomes recorded.")
        return

    directions = [1 if name.endswith("+") else -1 for name in goals]
    benefits = complete[goals].to_numpy() * directions
    # The first axis in the comparison is the potential dominating project.
    better = benefits[:, None, :] > benefits[None, :, :]
    worse = benefits[:, None, :] < benefits[None, :, :]
    dominated = (better.any(axis=2) & ~worse.any(axis=2)).any(axis=0)

    scaled = MinMaxScaler().fit_transform(benefits)
    distance = np.linalg.norm(1 - scaled, axis=1)
    frontier = complete.assign(distance=distance).iloc[~dominated]
    frontier = frontier.sort_values("distance", kind="stable")

    for goal, label, unit in [
        ("Kloc+", "Most software", "thousand lines of code"),
        ("Effort-", "Least effort", "staff-months"),
        ("Defects-", "Fewest defects", "defects"),
    ]:
        observed = complete[goal]
        best = observed.max() if goal.endswith("+") else observed.min()
        ids = ", ".join(complete.loc[observed.eq(best), "idX"])
        print(f"{label}: {best:,g} {unit} (project IDs: {ids}).")

    print(f"{len(frontier)} of {len(complete)} projects with all outcomes recorded "
          "are on the trade-off frontier.")
    print("Every project below has a trade-off worth considering. Any peer "
          "that improves on one of its outcomes does worse on another.")
    print("The first row is the closest to the best observed size, effort and defect "
          "count, giving each outcome equal weight across its observed range.")
    print(f"{'Project':>7} {'K lines of code':>16} {'Staff-months':>14} {'Defects':>9}")
    for _, row in frontier.iterrows():
        print(f"{row['idX']:>7} {row['Kloc+']:>16,.1f} "
              f"{row['Effort-']:>14,.1f} {row['Defects-']:>9,.0f}")
    if len(complete) < len(projects):
        print(f"Projects with incomplete outcomes excluded: {len(projects) - len(complete)}")


def describe_group(group, drivers):
    descriptions = []
    for name in drivers.select_dtypes(exclude="number"):
        shares = group[name].value_counts(normalize=True, dropna=False)
        if shares.empty or pd.isna(shares.index[0]):
            continue
        value = shares.index[0]
        share = shares.iloc[0]
        lift = share - drivers[name].eq(value).mean()
        if lift > 0:
            descriptions.append((lift, name, value, share))
    return sorted(descriptions, key=lambda item: -item[0])[:3]


def report_budget_groups(projects, drivers):
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if name[0].islower()]
    encode = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(),
        ), symbolic),
    ])
    features = encode.fit_transform(drivers)
    labels = KMeans(n_clusters=4, random_state=93, n_init=20).fit_predict(features)
    groups = [group for _, group in projects.groupby(labels)]
    groups.sort(key=lambda group: group["Effort-"].median())

    print("\n2. Four project types for budget planning")
    print("The groups use project ratings such as complexity, platform constraints "
          "and team capability. The recorded outcomes provide the budget benchmarks.")
    print("Use the median effort as a starting point and the middle 50% of past "
          "efforts to see how widely budgets varied within each type.")

    for group in groups:
        profile = describe_group(group, drivers)
        title = "Mixed project ratings"
        if profile:
            _, name, value, _ = profile[0]
            title = f"{RATINGS.get(value, value).capitalize()} {DRIVERS.get(name, name)}"
        print(f"\n{title} ({len(group)} projects)")
        for _, name, value, share in profile:
            print(f"  {DRIVERS.get(name, name).capitalize()}: "
                  f"{RATINGS.get(value, value)} on {share:.0%} of projects")
        effort = group["Effort-"]
        low, high = effort.quantile([0.25, 0.75])
        print(f"  Effort: {effort.median():,.1f} staff-months median "
              f"(middle 50%: {low:,.1f} to {high:,.1f})")
        print(f"  Median size: {group['Kloc+'].median():,.1f} thousand lines of code. "
              f"Median defects: {group['Defects-'].median():,.0f}.")
        print(f"  Project IDs: {', '.join(group['idX'])}")


def main():
    projects = read_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    drivers = projects[[name for name in projects if not name.endswith(("X", "+", "-"))]]
    drivers = drivers.loc[:, drivers.nunique(dropna=False) > 1]
    print(f"NASA project history ({len(projects)} projects)")
    report_tradeoffs(projects, goals)
    report_budget_groups(projects, drivers)


if __name__ == "__main__":
    main()
