"""Recommend observed NASA93 setups using a limited historical review."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
INITIAL_FILES = 5
MAX_FILES = 16
PATIENCE = 4
FLIGHT_SIZE = 60
SIZE_TOLERANCE = 0.20
FLIGHT_BUDGET = 1800

RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
SETUP = {
    "team": "team cohesion", "pmat": "process maturity",
    "acap": "analyst capability", "pcap": "programmer capability",
    "pcon": "staff continuity", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "tool support", "site": "multisite coordination",
    "prec": "precedent", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "rely": "required reliability",
    "data": "database size rating", "cplx": "product complexity",
    "ruse": "required reuse", "docu": "documentation",
    "time": "runtime constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "sced": "schedule constraint",
}


def read_archive():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    archive = pd.read_csv(path, dtype=str).apply(lambda column: column.str.strip())
    archive = archive.replace("?", np.nan)
    for name in archive:
        if name[0].isupper():
            archive[name] = pd.to_numeric(archive[name])
    return archive


def encode_setups(index):
    settings = index[[name for name in index if name[-1] not in "+-X"]]
    numeric = [name for name in settings if name[0].isupper()]
    symbolic = list(settings.columns.difference(numeric))
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbolic),
    ])
    return transformer.fit_transform(settings)


def review_for_balance(index, review):
    features = encode_setups(index)
    distances = pairwise_distances(features)
    remaining = list(range(len(index)))
    opened = []
    scored = {}
    best = None
    since_improvement = 0

    while remaining and len(opened) < MAX_FILES:
        if not opened:
            choice = int(np.argmin(distances.mean(axis=1)))
        else:
            novelty = distances[np.ix_(remaining, opened)].min(axis=1)
            acquisition = novelty
            if len(opened) >= INITIAL_FILES and len(scored) >= 2:
                known = list(scored)
                values = np.array(list(scored.values()))
                model = Ridge(alpha=2).fit(features[known], values)
                # Give unexplored setups a chance even when early fits rank them low.
                acquisition = model.predict(features[remaining]) + 0.20 * novelty
            choice = remaining[int(np.argmax(acquisition))]

        remaining.remove(choice)
        opened.append(choice)
        outcome = review(choice)
        since_improvement += 1
        if outcome.notna().all() and (outcome >= 0).all():
            # Equal weight on proportional changes. The +1 offsets allow zeros.
            score = (np.log1p(outcome[SIZE]) - np.log1p(outcome[EFFORT])
                     - np.log1p(outcome[DEFECTS]))
            scored[choice] = score
            if best is None or score > scored[best]:
                best = choice
                since_improvement = 0
        if best is not None and len(opened) >= INITIAL_FILES + PATIENCE:
            if since_improvement >= PATIENCE:
                break

    return best, len(opened)


def review_for_flight(index, review):
    nearby = index[SIZE].between(
        FLIGHT_SIZE * (1 - SIZE_TOLERANCE), FLIGHT_SIZE * (1 + SIZE_TOLERANCE)
    )
    candidates = index.index[nearby & index["rely"].eq("vh")]
    affordable = []
    for candidate in candidates:
        outcome = review(candidate)
        effort, defects = outcome[EFFORT], outcome[DEFECTS]
        if 0 <= effort <= FLIGHT_BUDGET and defects >= 0:
            affordable.append((defects, effort, candidate))
    best = min(affordable)[2] if affordable else None
    return best, len(candidates), len(affordable)


def print_setup(row, outcome):
    print(f"  Use project {row['idX']} as the reference setup.")
    print(f"  It delivered {outcome[SIZE]:,.2f} thousand lines with "
          f"{outcome[EFFORT]:,.1f} staff-months and {outcome[DEFECTS]:,.0f} defects.")
    items = []
    for key, label in SETUP.items():
        value = row[key]
        rating = "unknown" if pd.isna(value) else RATINGS.get(value, value)
        items.append(f"{label} {rating}")
    print("  Team and process — " + ", ".join(items[:10]) + ".")
    print("  Project conditions — " + ", ".join(items[10:]) + ".")


def main():
    archive = read_archive()
    index = archive.drop(columns=[EFFORT, DEFECTS])
    opened = {}

    def review(candidate):
        # The CSV stands in for an index and its files. Charge one review per
        # project whose outcomes are inspected, and reuse it across both asks.
        if candidate not in opened:
            opened[candidate] = archive.loc[candidate, [SIZE, EFFORT, DEFECTS]]
        return opened[candidate]

    print("1. Which setup gave the best balance with a small file review?")
    best, reviewed = review_for_balance(index, review)
    print(f"  Reviewed {reviewed} of {len(index)} historical files. "
          f"The search stops after {PATIENCE} reviews without improvement "
          f"after its initial search, or at {MAX_FILES} files.")
    print("  Started with varied setups, then used reviewed results to choose "
          "which files to open next.")
    print("  The ranking rewards more software delivered and penalizes more "
          "staff time and defects, weighting proportional changes equally.")
    if best is None:
        print("  No reviewed file had all three outcomes needed to rank it.")
    else:
        print_setup(index.loc[best], review(best))
    print("  This is the strongest result found in the limited review.")

    print("\n2. Which setup should we use for a failure-critical flight project?")
    print(f"  Planning assumptions are {FLIGHT_SIZE} thousand lines of code "
          f"(within {SIZE_TOLERANCE:.0%}) and a cap of {FLIGHT_BUDGET:,} staff-months.")
    print("  The archive has no flight label. Very high required reliability "
          "is the screening criterion for comparable projects.")
    before_flight = len(opened)
    best, compared, affordable = review_for_flight(index, review)
    print(f"  Compared {compared} projects in that scope and reliability band "
          f"using {len(opened) - before_flight} additional files. "
          f"{affordable} met the cap with a known defect count.")
    if best is None:
        print("  There is no supported recommendation under those assumptions.")
    else:
        print("  Pick the setup with the fewest recorded defects within the cap.")
        print_setup(index.loc[best], review(best))
        headroom = FLIGHT_BUDGET - review(best)[EFFORT]
        print(f"  The reference project came in {headroom:,.1f} staff-months under the cap.")
    print("  These historical outcomes are planning references. "
          "Actual effort and defects can differ on the new project.")


if __name__ == "__main__":
    main()
