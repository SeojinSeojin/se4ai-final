"""Screen NASA project records and compare recorded effort with similar projects."""

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_01_remember import DATA, DRIVERS, MEASURES
from demo_nasa93_04_flow import OUTCOMES, SIZE, make_model


EFFORT, DEFECTS = OUTCOMES
PEERS = 5


def check_records(projects):
    invalid = projects[[SIZE, EFFORT]].le(0).reindex(columns=MEASURES, fill_value=False)
    invalid[DEFECTS] = projects[DEFECTS].lt(0)
    usable = projects.loc[~invalid.any(axis=1)].dropna(subset=[SIZE, EFFORT])
    unusual = pd.Series(False, index=projects.index)
    expected = pd.Series(dtype=float)
    if len(usable) >= 5 and usable[SIZE].nunique() > 1:
        size = np.log(usable[[SIZE]])
        effort = np.log(usable[EFFORT])
        baseline = HuberRegressor().fit(size, effort).predict(size)
        residual = effort - baseline
        center = residual.median()
        spread = 1.4826 * (residual - center).abs().median()
        expected = pd.Series(np.exp(baseline + center), index=usable.index)
        unusual.loc[usable.index] = (residual - center).abs().gt(max(3.5 * spread, np.log(4)))

    flagged = invalid.any(axis=1) | unusual
    print("1. Records to verify for possible entry errors")
    print("  We flag nonpositive size or effort, negative defect estimates, and extreme")
    print("  effort for the recorded code size. The size check requires at least a")
    print("  fourfold difference and accounts for the usual variation around the size trend.")
    print(f"  {flagged.sum()} of {len(projects)} records flagged. "
          f"{projects[[SIZE, EFFORT]].isna().any(axis=1).sum()} lack size or effort.")
    for line, row in projects.loc[flagged].iterrows():
        reasons = [f"{MEASURES[field]} = {row[field]:,g}" for field in invalid if invalid.at[line, field]]
        if unusual.at[line]:
            reasons.append(f"{row[EFFORT]:,.1f} staff-months for {row[SIZE]:g} thousand lines "
                           f"(size trend: {expected.at[line]:,.1f} staff-months)")
        print(f"  Project {row['idX']} (CSV line {line}) | {'; '.join(reasons)}")
    if flagged.any():
        print("  Check the original records and units before treating these entries as errors.")
    return usable.loc[~unusual.loc[usable.index]]


def compare_effort(projects):
    print("\n2. Projects that used far more or far less effort than peers")
    print("  We use up to five other projects with the closest code sizes and ratings.")
    print("  A doubling in size counts as one rating mismatch. Missing ratings use the")
    print("  most common value for that rating. Flagged records and records missing size")
    print("  or effort are excluded. The benchmark is the peers' median recorded effort.")
    if len(projects) < 2:
        print("  Too few usable records for comparison.")
        return

    inputs = projects[[SIZE, *DRIVERS]].copy()
    inputs[SIZE] = np.log2(inputs[SIZE])
    preprocessing = make_model()[0].set_params(transformer_weights={"ratings": 2 ** -.5})
    features = preprocessing.fit_transform(inputs)
    neighbors = NearestNeighbors(n_neighbors=len(projects)).fit(features)
    ids = projects["idX"].to_numpy()
    effort = projects[EFFORT].to_numpy()
    comparisons = []
    for row, nearest in enumerate(neighbors.kneighbors(features, return_distance=False)):
        other_projects = projects.iloc[nearest[ids[nearest] != ids[row]]]
        peers = other_projects.drop_duplicates("idX").head(PEERS)
        if not peers.empty:
            typical = peers[EFFORT].median()
            comparisons.append((projects.index[row], typical, effort[row] / typical,
                                ", ".join(peers["idX"].astype(str))))
    if not comparisons:
        print("  No records with a different project ID are available as peers.")
        return
    benchmarks = pd.DataFrame(comparisons, columns=["line", "typical", "ratio", "peers"])
    ranked = projects.join(benchmarks.set_index("line"), how="inner")
    high = ranked.loc[ranked.ratio.ge(2)]
    low = ranked.loc[ranked.ratio.le(.5)]
    print(f"  Compared {len(ranked)} records, excluding the same project ID from its own peers.")
    for heading, results, count in [
        ("At least twice peer effort", high.sort_values("ratio", ascending=False), len(high)),
        ("At most half peer effort", low.sort_values("ratio"), len(low)),
    ]:
        print(f"\n  {heading} ({count} records)")
        for line, row in results.iterrows():
            gap = row[EFFORT] - row.typical
            print(f"  Project {row['idX']} (CSV line {line}) | {row[SIZE]:g} thousand lines | "
                  f"{row[EFFORT]:,.1f} vs {row.typical:,.1f} staff-months "
                  f"({gap:+,.1f}, {row.ratio:.2f}×) | Peers {row.peers}")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    projects.index += 2
    compare_effort(check_records(projects))


if __name__ == "__main__":
    main()
