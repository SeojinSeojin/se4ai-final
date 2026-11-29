"""Summarize the NASA93 project trade-offs and historical budgeting groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
DRIVERS = {
    "pmat": "process maturity",
    "rely": "reliability requirement",
    "data": "database size rating",
    "cplx": "software complexity",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "sced": "schedule constraint rating",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def load_projects():
    projects = pd.read_csv(DATA, dtype=str, keep_default_na=False)
    for name in projects:
        projects[name] = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])
    return projects


def describe_project(projects, row):
    project = projects.loc[row]
    return (f"ID {project['idX']} (record {row + 1})  "
            f"{project['Kloc+']:,.1f} KLOC  |  "
            f"{project['Effort-']:,.1f} staff-months  |  "
            f"{project['Defects-']:,.0f} defects")


def report_tradeoffs(projects, goals):
    complete = projects[goals].dropna()
    print("\nWhich projects delivered the most software with the least effort and fewest defects?")
    print(f"Compared {len(complete)} of {len(projects)} records with all three outcomes.")
    print("KLOC means thousands of lines of code. Record numbers start after the header.")
    if complete.empty:
        return

    # Put the goals on a common scale where 1 is the best observed value.
    scaled = MinMaxScaler().fit_transform(complete)
    minimize = np.array([name.endswith("-") for name in goals])
    scaled[:, minimize] = 1 - scaled[:, minimize]

    # Use raw values to preserve exact ties in the dominance comparison.
    directed = complete.to_numpy() * np.where(minimize, -1, 1)
    at_least_as_good = (directed[:, None, :] >= directed[None, :, :]).all(axis=2)
    better_on_one = (directed[:, None, :] > directed[None, :, :]).any(axis=2)
    frontier = np.flatnonzero(~(at_least_as_good & better_on_one).any(axis=0))
    distance = np.linalg.norm(1 - scaled, axis=1)
    ordered = frontier[np.argsort(distance[frontier], kind="stable")]

    print(f"Closest overall to the observed best on all three measures "
          f"(equal weight after scaling) — {describe_project(projects, complete.index[ordered[0]])}")
    for goal, label in (("Kloc+", "Most software"), ("Effort-", "Least effort"),
                        ("Defects-", "Fewest defects")):
        values = complete[goal]
        best = values.max() if goal.endswith("+") else values.min()
        for row in values.index[values.eq(best)]:
            print(f"{label} — {describe_project(projects, row)}")
    print(f"All {len(ordered)} best observed trade-offs, listed closest to that ideal first.")
    print("For each, no other comparable project matched or improved all three outcomes "
          "and improved at least one.")
    for position in ordered:
        print(f"  {describe_project(projects, complete.index[position])}")


def describe_drivers(group, drivers):
    profiles = []
    for name in drivers:
        overall = drivers[name].dropna()
        counts = group[name].value_counts()
        if counts.empty or name not in DRIVERS:
            continue
        rating = counts.index[0]
        share = counts.iloc[0] / len(group)
        overall_share = overall.eq(rating).sum() / len(drivers)
        if share > overall_share:
            label = f"{RATINGS.get(rating, rating)} {DRIVERS[name]}"
            profiles.append((share - overall_share, label, share))
    return sorted(profiles, reverse=True)


def report_budget_groups(projects, inputs, goals):
    drivers = projects[inputs].loc[:, projects[inputs].nunique() > 1]
    numeric = [name for name in drivers if name[0].isupper()]
    symbolic = [name for name in drivers if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    # A symbolic mismatch has squared distance 1 after weighting.
    preprocess.set_params(transformer_weights={"symbolic": 1 / np.sqrt(2)})
    model = make_pipeline(preprocess, KMeans(n_clusters=4, n_init=20, random_state=42))
    with threadpool_limits(limits=1):
        labels = model.fit_predict(drivers)

    print("\nFour historical project types for budgeting")
    print("Projects were grouped by their recorded project ratings. "
          "Size, effort and defects summarize what each group delivered.")
    print("Use the median effort as a historical planning reference and the middle 50% "
          "to see how much effort varied within each type.")

    groups = list(projects.groupby(labels))
    groups.sort(key=lambda entry: entry[1]["Effort-"].median())
    for number, (_, group) in enumerate(groups, start=1):
        medians = group[goals].median()
        quartiles = group["Effort-"].quantile([0.25, 0.75])
        profile = describe_drivers(drivers.loc[group.index], drivers)[:3]
        name = " / ".join(label for _, label, _ in profile[:2])
        print(f"\n{number}. {name.capitalize()} ({len(group)} projects)")
        print("   Common ratings — " + ", ".join(
            f"{label} ({share:.0%})" for _, label, share in profile
        ))
        print(f"   Median project — {medians['Kloc+']:,.1f} KLOC, "
              f"{medians['Effort-']:,.1f} staff-months, {medians['Defects-']:,.0f} defects")
        print(f"   Effort for the middle 50% — {quartiles.loc[0.25]:,.1f} to "
              f"{quartiles.loc[0.75]:,.1f} staff-months")


def main():
    projects = load_projects()
    goals = [name for name in projects if name.endswith(("+", "-"))]
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    print(f"NASA93 software project review — {len(projects)} records")
    report_tradeoffs(projects, goals)
    report_budget_groups(projects, inputs, goals)


if __name__ == "__main__":
    main()
