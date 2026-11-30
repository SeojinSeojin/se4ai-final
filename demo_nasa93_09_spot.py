"""Screen NASA project records and compare effort with similar projects."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from demo_nasa93_01_remember import DRIVERS, NASA_DATA, OUTCOMES, load_customers
from demo_nasa93_07_choose import DEFECTS, EFFORT, SIZE


def spot_records(projects):
    print("\nWhich records should we check for possible typos?")
    invalid = projects[[SIZE, EFFORT, DEFECTS]].lt(0)
    invalid[[SIZE, EFFORT]] |= projects[[SIZE, EFFORT]].eq(0)
    flagged = invalid.any(axis=1)
    for row in flagged.index[flagged]:
        fields = ", ".join(invalid.columns[invalid.loc[row]])
        print(f"  CSV row {row} has a nonpositive size or effort, or negative defects ({fields}).")

    known = projects.loc[~flagged].dropna(subset=[SIZE, EFFORT])
    print("  Check effort above four times or below one quarter of the usual effort")
    print("  for that code size. Each estimate uses a robust fit to the other projects.")
    if len(known) >= 4:
        typical = np.exp(cross_val_predict(
            HuberRegressor(), np.log(known[[SIZE]]), np.log(known[EFFORT]),
            cv=LeaveOneOut(),
        ))
        ratio = known[EFFORT] / typical
        for row in ratio.index[(ratio > 4) | (ratio < 0.25)]:
            flagged.at[row] = True
            project = known.loc[row]
            print(f"  CSV row {row}, {project[SIZE]:g} thousand lines of code. "
                  f"Recorded {project[EFFORT]:,.1f} staff-months "
                  f"({ratio.at[row]:.2f} times usual for its size).")
    else:
        print("  Too few projects with usable size and effort for the size check.")
    print(f"  {flagged.sum()} records to verify against the source. "
          "Unusual effort can reflect genuine project differences.")
    return flagged


def compare_effort(projects, flagged):
    print("\nWhich projects used far more or far less effort than similar projects?")
    eligible = projects.loc[~flagged].dropna(subset=[SIZE, EFFORT]).copy()
    peers = min(5, len(eligible) - 1)
    if peers < 1:
        print("  Too few projects with usable size and effort for a comparison.")
        return

    ratings = list(DRIVERS)
    eligible[ratings] = eligible[ratings].apply(
        lambda column: column.str.strip().replace("?", np.nan)
    ).fillna("Unknown")
    encoder = ColumnTransformer([
        ("size", FunctionTransformer(np.log2), [SIZE]),
        ("ratings", OneHotEncoder(), ratings),
    ], transformer_weights={"ratings": 1 / np.sqrt(2 * len(ratings))})
    features = encoder.fit_transform(eligible)
    neighbors = NearestNeighbors(n_neighbors=peers).fit(features)
    # Omitting the query excludes each project from its own peer set.
    indices = neighbors.kneighbors(return_distance=False)
    actual = eligible[EFFORT].to_numpy()
    sizes = eligible[SIZE].to_numpy()
    peer_sizes = sizes[indices]
    close = (peer_sizes >= sizes[:, None] / 2) & (peer_sizes <= sizes[:, None] * 2)
    comparable = close.sum(axis=1) >= 3
    typical = np.full(len(eligible), np.nan)
    typical[comparable] = np.nanmedian(
        np.where(close, actual[indices], np.nan)[comparable], axis=1
    )
    ratio = eligible[EFFORT] / typical

    print(f"  Compared {comparable.sum()} of {len(eligible)} projects with usable size and effort")
    print("  after leaving out records flagged above.")
    print(f"  Typical effort is the median among up to {peers} closest other projects.")
    print("  Peers are matched on code size and ratings such as complexity, reliability")
    print("  and team capability. Doubling size counts as much as differing on every rating.")
    print("  A comparison needs at least three peers within half to twice the project's size.")
    print("  Showing up to five projects in each direction, ranked by effort relative to peers.")
    for label, rows in [
        ("Used at least twice the typical effort", ratio[ratio.ge(2)].nlargest(5)),
        ("Used at most half the typical effort", ratio[ratio.le(0.5)].nsmallest(5)),
    ]:
        print(f"\n  {label}")
        if rows.empty:
            print("    No projects met this cutoff.")
        for row, multiple in rows.items():
            position = eligible.index.get_loc(row)
            matched_sizes = peer_sizes[position, close[position]]
            print(f"    CSV row {row}, {eligible.at[row, SIZE]:g} thousand lines. "
                  f"{actual[position]:,.1f} vs {typical[position]:,.1f} typical "
                  f"staff-months ({multiple:.2f} times typical). "
                  f"Peers span {matched_sizes.min():g}–{matched_sizes.max():g} thousand lines.")


def main():
    projects = load_customers(NASA_DATA)
    projects[OUTCOMES] = projects[OUTCOMES].apply(pd.to_numeric, errors="coerce")
    print("CSV row numbers count the header as row 1.")
    flagged = spot_records(projects)
    compare_effort(projects, flagged)


if __name__ == "__main__":
    main()
