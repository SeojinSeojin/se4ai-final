"""Find strong historical projects and group projects for budget planning."""

from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers

OUTCOMES = {
    "Kloc+": "Thousands of lines",
    "Effort-": "Staff-months",
    "Defects-": "Defects",
}


TYPE_NAMES = [
    "Smaller projects with low data demands",
    "Nominal maturity and schedule",
    "Storage-constrained projects with experienced teams",
    "Very complex, high-reliability software",
]
RATING_NAMES = {
    "acap": "analyst capability", "apex": "application experience",
    "data": "database size", "pmat": "process maturity",
    "stor": "storage constraint", "sced": "schedule constraint",
    "pcap": "programmer capability", "cplx": "product complexity",
    "rely": "required reliability",
}
LEVELS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
          "vh": "very high", "xh": "extra high"}


def show_shortlist(projects):
    complete = projects.dropna(subset=list(OUTCOMES))
    goals = complete[list(OUTCOMES)].copy()
    for column in goals:
        if column.endswith("-"):
            goals[column] = -goals[column]

    # A project dominates another if it matches or beats all three outcomes
    # and improves at least one.
    values = goals.to_numpy()
    dominates = ((values[:, None] >= values).all(axis=2)
                 & (values[:, None] > values).any(axis=2))
    shortlist = complete.loc[~dominates.any(axis=0)].sort_values("Kloc+", ascending=False)

    print("1. Which past projects delivered the best trade-offs?")
    print(f"Compared {len(complete)} of {len(projects)} projects with all three outcomes.")
    print(f"These {len(shortlist)} projects are the standouts. No other project delivered")
    print("at least as much code with no more effort or defects and improved any of the three.")
    balanced = goals.rank(pct=True).mean(axis=1)
    example = shortlist.loc[balanced.loc[shortlist.index].idxmax()]
    print(f"Start with project {example['idX']} for an equally weighted comparison.")
    print(f"It delivered {example['Kloc+']:g} thousand lines in {example['Effort-']:g} "
          f"staff-months with {example['Defects-']:g} defects. It leads the standouts "
          "on average percentile rank across the three outcomes.")
    print("CSV line numbers distinguish records that share a project ID.")
    print(shortlist[["idX", "csv_line", *OUTCOMES]].rename(
        columns={"idX": "Project", "csv_line": "CSV line", **OUTCOMES}
    ).to_string(index=False))


def show_types(projects):
    features = projects[[column for column in projects
                         if column != "csv_line" and not column.endswith(("+", "-", "X"))]]
    numeric = [column for column in features if column[0].isupper()]
    symbolic = features.columns.difference(numeric)
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (OneHotEncoder(handle_unknown="ignore"), symbolic),
    )
    model = make_pipeline(prepare, KMeans(n_clusters=4, random_state=42, n_init=10))
    groups = projects.groupby(model.fit_predict(features))
    overall_shares = features.stack().groupby(level=1).value_counts(normalize=True)

    print("\n2. Four project types for budget planning")
    print("Groups use project ratings available for comparison during planning.")
    print("Use the median effort as a historical starting point and the upper quartile")
    print("as a higher-effort scenario (roughly three in four past projects were at or below it).")
    ordered = groups["Effort-"].median().sort_values().index
    for name, group in zip(TYPE_NAMES, ordered):
        members = groups.get_group(group)
        shares = features.loc[members.index].stack().groupby(level=1).value_counts(normalize=True)
        markers = (shares - overall_shares).dropna().nlargest(3)
        median = members[list(OUTCOMES)].median()
        print(f"\n{name} ({len(members)} projects)")
        print("  Distinctive ratings: " + ", ".join(
            f"{LEVELS.get(rating, rating)} {RATING_NAMES.get(field, field)} "
            f"({shares[field, rating]:.0%} here, "
            f"{overall_shares[field, rating]:.0%} overall)"
            for field, rating in markers.index))
        print(f"  Median project: {median['Kloc+']:g} thousand lines, "
              f"{median['Effort-']:g} staff-months, {median['Defects-']:g} defects.")
        print(f"  Upper-quartile effort: {members['Effort-'].quantile(.75):g} staff-months.")
        print("  Project CSV lines: " + ", ".join(members["csv_line"].astype(str)))


def main():
    projects = load_customers("nasa93dem.csv")
    for column in projects:
        if not column[0].isupper() and not column.endswith("X") and column != "csv_line":
            projects[column] = projects[column].str.strip().replace("?", float("nan"))
    show_shortlist(projects)
    show_types(projects)


if __name__ == "__main__":
    main()
