"""Show delivery trade-offs and budget reference groups for NASA93 projects."""

from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import cluster_rows


SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
PROFILE_FIELDS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "software complexity",
    "time": "runtime constraints",
    "stor": "memory constraints",
    "acap": "analyst capability",
    "apex": "application experience",
    "plex": "platform experience",
}


def show_delivery(projects):
    goals = [column for column in projects if column.endswith(("+", "-"))]
    observed = projects.dropna(subset=goals)
    # Orient every objective so that larger is better, then compare each pair.
    direction = [1 if column.endswith("+") else -1 for column in goals]
    values = observed[goals].to_numpy() * direction
    rivals = values[:, None, :]
    candidates = values[None, :, :]
    dominates = (rivals >= candidates).all(axis=2) & (rivals > candidates).any(axis=2)
    leaders = observed.loc[~dominates.any(axis=0)].sort_values([SIZE, EFFORT, DEFECTS])

    print("1. Which projects delivered the best trade-offs?")
    print(f"Compared {len(observed)} of {len(projects)} projects with all three outcomes.")
    print(f"These {len(leaders)} projects set the benchmark. Any project that did better "
          "on one of the three measures did worse on at least one other.")
    smallest_defects = leaders.loc[leaders[DEFECTS].idxmin()]
    largest_delivery = leaders.loc[leaders[SIZE].idxmax()]
    for reason, row in [("Fewest defects", smallest_defects),
                        ("Most code delivered", largest_delivery)]:
        print(f"{reason} was project {row['Project ID labelX']}, with {row[SIZE]:g} thousand "
              f"lines, {row[EFFORT]:,.1f} staff-months and {row[DEFECTS]:,g} defects.")
    print(leaders[["Project ID labelX", SIZE, EFFORT, DEFECTS]].rename(columns={
        "Project ID labelX": "Project ID", SIZE: "Thousand lines of code",
        EFFORT: "Staff-months", DEFECTS: "Recorded defects",
    }).to_string(index=False))


def show_groups(projects):
    features = [column for column in projects if not column.endswith(("X", "+", "-"))]
    numeric = [column for column in features if column[0].isupper()]
    symbolic = [column for column in features if column[0].islower()]
    encode = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (OneHotEncoder(), symbolic),
    )
    groups = projects.groupby(cluster_rows(projects[features], encode))

    print("\n2. Four project types for budgeting")
    print("The groups use project ratings available for planning. Staff-months, "
          "delivered size and defects come from the historical projects in each group.")
    for group_id in groups[EFFORT].median().sort_values().index:
        group = groups.get_group(group_id)
        clues = []
        for column, label in PROFILE_FIELDS.items():
            for rating, share in group[column].value_counts(normalize=True).items():
                overall_share = projects[column].eq(rating).mean()
                if share >= 0.5:
                    clues.append((share - overall_share, f"{RATINGS[rating]} {label}"))
        name = " / ".join(label for _, label in sorted(clues, reverse=True)[:2])
        low, median, high = group[EFFORT].quantile([0.25, 0.5, 0.75])
        print(f"\n{name.capitalize()} ({len(group)} projects)")
        print(f"  Budget reference is {median:,.1f} staff-months. The middle half ran "
              f"from {low:,.1f} to {high:,.1f} staff-months.")
        print(f"  Median delivery was {group[SIZE].median():,.1f} thousand lines of code "
              f"and {group[DEFECTS].median():,g} recorded defects.")
        print("  Project IDs " + ", ".join(group["Project ID labelX"]))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = pd.read_csv(path, skipinitialspace=True)
    for column in projects.select_dtypes(include="object"):
        projects[column] = projects[column].str.strip().replace("?", float("nan"))
    for column in projects:
        if column[0].isupper():
            projects[column] = pd.to_numeric(projects[column])
    projects["Project ID labelX"] = projects["idX"].astype(str)
    for index in projects.index[projects["idX"].duplicated(keep=False)]:
        projects.at[index, "Project ID labelX"] += f" (CSV line {index + 2})"
    show_delivery(projects)
    show_groups(projects)


if __name__ == "__main__":
    main()
