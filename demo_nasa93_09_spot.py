"""Screen NASA93 records and compare effort with similar projects."""

import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_nasa93_02_guess import load_customers, planning_ratings

SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
PEERS = 5


def show_review(projects):
    print("1. Which records should Morgan check for possible typos?")
    print("Check for invalid values and unusually high or low effort or defect counts "
          "per thousand lines of code. The screen uses two interquartile ranges "
          "beyond the middle half of each rate, measuring differences by ratios.")
    reasons = {}
    for field, label in [(SIZE, "thousand lines"), (EFFORT, "staff-months"),
                         (DEFECTS, "defects")]:
        invalid = projects[field].lt(0) if field == DEFECTS else projects[field].le(0)
        for index, value in projects.loc[invalid, field].items():
            reasons.setdefault(index, []).append(f"invalid value of {value:g} {label}")
        if field == SIZE:
            continue
        measured = projects.loc[projects[SIZE].gt(0) & projects[field].gt(0)]
        rate = measured[field] / measured[SIZE]
        log_rate = np.log(rate)
        low, high = log_rate.quantile([.25, .75])
        spread = high - low
        for index, value in rate[~log_rate.between(low - 2 * spread, high + 2 * spread)].items():
            reasons.setdefault(index, []).append(
                f"{projects.at[index, field]:,.1f} {label} ({value:,.1f} per thousand lines)"
            )

    print(f"{len(reasons)} records to verify against the source. Extreme rates can be genuine.")
    for index in sorted(reasons):
        row = projects.loc[index]
        print(f"  Project {row['idX']} (CSV line {row['csv_line']}, "
              f"{row[SIZE]:g} thousand lines) — " + ", ".join(reasons[index]))


def show_effort(projects):
    print("\n2. Which projects used much more or less effort than similar projects?")
    print(f"Typical effort is the median recorded effort of up to {PEERS} other projects "
          "within half to twice the delivered code size. Choose the closest by relative "
          "size and project ratings, such as complexity and required reliability.")
    print("A comparison requires three peers. Show projects at least twice or at most "
          "half their peer median, including records flagged above with positive size and effort.")
    eligible = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)].copy()
    if len(eligible) < 4:
        print("Too few projects with recorded positive size and effort to compare.")
        return

    sizes = eligible[SIZE].to_numpy()
    effort = eligible[EFFORT].to_numpy()
    ratings = planning_ratings(eligible)
    numeric = [name for name in ratings if name[0].isupper()]
    symbolic = ratings.columns.difference(numeric).tolist()
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (OneHotEncoder(handle_unknown="ignore"), symbolic),
        sparse_threshold=0,
    )
    # A size doubling contributes as much squared distance as four rating mismatches.
    features = np.column_stack((np.sqrt(8) * np.log2(sizes), prepare.fit_transform(ratings)))
    neighbors = NearestNeighbors().fit(features)
    baselines = []
    for size, ordered in zip(sizes, neighbors.kneighbors(
        n_neighbors=len(eligible) - 1, return_distance=False
    )):
        within_size = (sizes[ordered] >= size / 2) & (sizes[ordered] <= size * 2)
        peers = ordered[within_size][:PEERS]
        baselines.append(np.median(effort[peers]) if len(peers) >= 3 else np.nan)

    eligible["typical"] = baselines
    eligible["ratio"] = eligible[EFFORT] / eligible["typical"]
    print(f"Compared {eligible['typical'].count()} of {len(projects)} projects.")
    for heading, selected, ascending in [
        ("Used at least twice the typical effort", eligible.loc[eligible["ratio"].ge(2)], False),
        ("Used half the typical effort or less", eligible.loc[eligible["ratio"].le(.5)], True),
    ]:
        print(heading)
        if selected.empty:
            print("  None.")
        for _, row in selected.sort_values("ratio", ascending=ascending).iterrows():
            print(f"  Project {row['idX']} (CSV line {row['csv_line']}, {row[SIZE]:g} thousand lines) "
                  f"— {row[EFFORT]:,.1f} vs. {row['typical']:,.1f} staff-months "
                  f"({row['ratio']:.2f} times typical).")


def main():
    projects = load_customers("nasa93dem.csv")
    show_review(projects)
    show_effort(projects)


if __name__ == "__main__":
    main()
