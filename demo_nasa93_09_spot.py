"""Flag suspect NASA93 records and compare effort with similar projects."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import load_customers
from demo_nasa93_05_blame import LEVELS, RATINGS


def review_records(projects):
    valid_size = projects["Kloc"].gt(0)
    flagged = projects["Kloc"].le(0)
    for line, size in projects.loc[flagged, "Kloc"].items():
        print(f"  CSV line {line} has a nonpositive code size ({size:g} thousand lines).")

    for column, units in [("Effort", "staff-months"), ("Defects", "defects")]:
        values = projects[column]
        invalid = values.le(0) if column == "Effort" else values.lt(0)
        for line, value in values[invalid].items():
            print(f"  CSV line {line} has an invalid count ({value:g} {units}).")
        flagged |= invalid

        rate = values.div(projects["Kloc"].where(valid_size))
        log_rate = np.log(rate.where(rate.gt(0)))
        low, high = log_rate.quantile([0.25, 0.75])
        spread = high - low
        unusual = log_rate.lt(low - 3 * spread) | log_rate.gt(high + 3 * spread)
        for line in rate.index[unusual]:
            print(f"  CSV line {line} reports {values[line]:,.1f} {units} for "
                  f"{projects.at[line, 'Kloc']:g} thousand lines "
                  f"({rate[line]:.1f} {units} per thousand lines).")
        flagged |= unusual

    print(f"Records flagged for review: {flagged.sum()}. The screen looks for invalid counts or "
          "extreme effort or defect counts for the amount of code.")
    if flagged.any():
        print("Check the original records for entry or unit errors. Extreme values "
              "can also reflect real projects.")
    return flagged


def compare_effort(projects):
    history = projects.dropna(subset=["Kloc", "Effort"])
    peer_count = min(5, len(history) - 1)
    if peer_count < 1:
        print("Too few eligible projects to compare effort.")
        return

    grades = {level: rank for rank, level in enumerate(LEVELS)}
    ratings = history[list(RATINGS)].apply(lambda col: col.str.strip().map(grades))
    ratings = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(ratings)
    features = np.column_stack([
        np.log(history["Kloc"]),
        ratings / np.sqrt(len(RATINGS)),
    ])
    model = NearestNeighbors(n_neighbors=peer_count).fit(features)
    peers = model.kneighbors(return_distance=False)  # Excludes each project's own record.
    typical = np.median(history["Effort"].to_numpy()[peers], axis=1)
    compared = history.assign(typical=typical, ratio=history["Effort"] / typical)

    print(f"Compared {len(history)} eligible projects. Typical effort is the median "
          f"among each project's {peer_count} closest peers by code size and project "
          "ratings, such as complexity and team experience. Records flagged for "
          "review and rows missing size or effort are skipped.")
    print("The lists show up to five projects per side, ranked by the size of "
          "the difference in percentage terms.")
    for heading, rows in [
        ("Used more effort than peers", compared[compared.ratio.gt(1)].nlargest(5, "ratio")),
        ("Used less effort than peers", compared[compared.ratio.lt(1)].nsmallest(5, "ratio")),
    ]:
        print(f"\n{heading}")
        if rows.empty:
            print("  No projects on this side of the comparison.")
        for line, row in rows.iterrows():
            print(f"  CSV line {line} ({row.Kloc:g} thousand lines) used "
                  f"{row.Effort:,.1f} staff-months vs. {row.typical:,.1f} typical "
                  f"({row.ratio - 1:+.0%}).")


def main():
    projects = load_customers("nasa93dem.csv")
    print("WHICH RECORDS SHOULD WE CHECK FOR POSSIBLE TYPOS?")
    print("CSV line numbers count the header as line 1.")
    flagged = review_records(projects)

    print("\nWHICH PROJECTS USED MORE OR LESS EFFORT THAN SIMILAR PROJECTS?")
    compare_effort(projects.loc[~flagged])


if __name__ == "__main__":
    main()
