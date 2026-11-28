"""Identify historical trade-offs and group NASA93 projects for budget discussions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


DRIVERS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "time": "runtime constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "sced": "required schedule",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def load_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in projects:
        values = projects[column].str.strip().replace({"?": np.nan, "": np.nan})
        projects[column] = pd.to_numeric(values) if column[0].isupper() else values
    ids = projects.pop("idX")
    repeated = ids.duplicated(keep=False)
    for row in ids.index[repeated | ids.isna()]:
        project_id = ids.at[row]
        # The source repeats an ID. Include the CSV line to identify each record.
        ids.at[row] = (f"{project_id} (CSV line {row + 2})" if pd.notna(project_id)
                       else f"CSV line {row + 2}")
    return projects.set_index(ids)


def print_standouts(projects, goals):
    complete = projects[goals].dropna()
    directions = np.array([1 if name.endswith("+") else -1 for name in goals])
    scores = complete.to_numpy() * directions
    # A project dominates another if it is at least as good on every goal
    # and strictly better on at least one.
    competitors = scores[:, None, :]
    candidates = scores[None, :, :]
    dominated = ((competitors >= candidates).all(axis=2)
                 & (competitors > candidates).any(axis=2)).any(axis=0)
    frontier = complete.loc[~dominated].sort_values("Kloc+", ascending=False)

    print("1. Which projects delivered the most software for the least effort and fewest bugs?")
    print(f"{len(frontier)} of {len(complete)} comparable projects sit on the trade-off frontier.")
    print("For each one, no other project matched or beat it on all three measures")
    print("while improving at least one. Choose among them based on the size you need.")
    largest = frontier.index[0]
    fewest_defects = frontier["Defects-"].idxmin()
    least_effort = frontier.index[frontier["Effort-"] == frontier["Effort-"].min()]
    print(f"Most software: project {largest}. Fewest defects: project {fewest_defects}.")
    print("Least effort on the frontier: " + ", ".join(least_effort) + ".")
    if len(complete) < len(projects):
        print(f"{len(projects) - len(complete)} projects lacked at least one outcome.")
    print(f"{'Project':>8} {'1,000 lines':>13} {'Staff-months':>14} {'Defects':>10}")
    for project_id, row in frontier.iterrows():
        print(f"{project_id:>8} {row['Kloc+']:>13,.1f} {row['Effort-']:>14,.1f}"
              f" {row['Defects-']:>10,.0f}")


def cluster_projects(projects, features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    encode = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(sparse_output=False),
        ), symbolic),
    ])
    encoded = encode.fit_transform(projects[features])

    candidates = []
    for count in range(3, 6):
        labels = AgglomerativeClustering(n_clusters=count).fit_predict(encoded)
        if np.bincount(labels).min() >= 5:
            candidates.append((silhouette_score(encoded, labels), labels))
    # Prefer groups with enough history for a budget comparison, when available.
    if candidates:
        return max(candidates, key=lambda candidate: candidate[0])[1]
    return AgglomerativeClustering(n_clusters=3).fit_predict(encoded)


def describe_group(group, projects, features):
    signatures = []
    for name in features:
        if name[0].isupper():
            continue
        shares = group[name].value_counts(normalize=True, dropna=False)
        baseline = projects[name].value_counts(normalize=True, dropna=False)
        for level, share in shares.items():
            if pd.notna(level) and share >= 0.5 and share > baseline[level]:
                phrase = f"{RATINGS.get(level, level)} {DRIVERS.get(name, name)}"
                signatures.append((share - baseline[level], phrase, share))
    return sorted(signatures, reverse=True)[:2]


def print_project_types(projects, features, labels):
    groups = sorted(projects.groupby(labels), key=lambda item: item[1]["Effort-"].median())
    print("\n2. Project types for budgeting")
    print(f"{len(groups)} types based on project ratings you can use to compare similar work.")
    print("Size, effort, defects, and fields marked X were excluded from grouping.")
    print("Use each type's historical median as a starting point and its middle 50%")
    print("of effort as a range for budget discussions. Check the size and defect")
    print("history alongside effort when choosing which past projects to compare.")
    for number, (_, group) in enumerate(groups, start=1):
        signatures = describe_group(group, projects, features)
        name = " / ".join(phrase for _, phrase, _ in signatures) or "mixed project ratings"
        effort = group["Effort-"]
        low, high = effort.quantile([0.25, 0.75])
        print(f"\nType {number} — {name.capitalize()} ({len(group)} projects)")
        for _, phrase, share in signatures:
            print(f"  {phrase.capitalize()} on {share:.0%} of these projects.")
        print(f"  Median effort {effort.median():,.1f} staff-months"
              f" (middle 50% {low:,.1f}–{high:,.1f}).")
        print(f"  Median size {group['Kloc+'].median():,.1f} thousand lines."
              f" Median defects {group['Defects-'].median():,.0f}.")
        print("  Project IDs " + ", ".join(group.index))


def main():
    projects = load_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    features = [name for name in projects if not name.endswith(("+", "-", "X"))]
    print_standouts(projects, goals)
    print_project_types(projects, features, cluster_projects(projects, features))


if __name__ == "__main__":
    main()
