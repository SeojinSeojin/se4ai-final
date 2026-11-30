"""Find project ratings associated with unusually high effort and defect density."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from demo_nasa93_01_remember import DRIVERS, LEVELS, NASA_DATA, OUTCOMES, load_customers


def show_rating(ratings, flagged, values=None):
    """Select one rating on training projects and report it on the check projects."""
    train, check = train_test_split(
        ratings.index, test_size=0.40, random_state=42, stratify=flagged
    )
    encoder = OneHotEncoder(handle_unknown="ignore")
    encoded = encoder.fit_transform(ratings.loc[train])
    tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=5, random_state=42)
    tree.fit(encoded, flagged.loc[train])
    feature = tree.tree_.feature[0]
    if feature < 0:
        print("  No project rating gave a usable split in the training projects.")
        return

    field, level = [
        (field, level)
        for field, levels in zip(ratings.columns, encoder.categories_)
        for level in levels
    ][feature]
    matches = ratings.loc[check, field].eq(level)
    driver = "limits on software execution time" if field == "time" else DRIVERS[field]
    print(f"  The strongest split in the training projects was a "
          f"{LEVELS.get(level, level)} rating for {driver}.")
    for label, group in [("With that rating", matches), ("With other ratings", ~matches)]:
        rows = group.index[group]
        if rows.empty:
            print(f"  {label}, there were no projects in the separate check group.")
            continue
        count = flagged.loc[rows].sum()
        detail = "" if values is None else (
            f", with a median of {values.loc[rows].median():.1f} reported defects "
            "per thousand lines"
        )
        print(f"  {label}, {count} of {len(rows)} check projects ({count / len(rows):.0%}) "
              f"were in the high group{detail}.")


def main():
    projects = load_customers(NASA_DATA)
    projects[OUTCOMES] = projects[OUTCOMES].apply(pd.to_numeric, errors="coerce")
    projects = projects.loc[projects["Kloc"].gt(0)]
    ratings = projects[list(DRIVERS)].apply(
        lambda column: column.str.strip().replace("?", pd.NA)
    ).fillna("Unknown")

    effort = projects.loc[projects["Effort"].gt(0)]
    size = np.log(effort[["Kloc"]].to_numpy())
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    log_effort = np.log1p(effort["Effort"].to_numpy())
    # Each project's size-based benchmark comes from other projects.
    predicted = cross_val_predict(LinearRegression(), size, log_effort, cv=folds)
    ratio = effort["Effort"] / np.expm1(predicted).clip(1)
    cutoff = ratio.quantile(0.75)
    high = ratio.ge(cutoff) & ratio.gt(1)
    on_budget = ratio.le(1)
    compare = high | on_budget

    print("What do the projects furthest over their effort benchmark have in common?")
    print("  The CSV has no approved budgets. We use expected staff-months for the "
          "recorded code size, estimated from other projects, as a stand-in.")
    print(f"  Of {len(effort)} projects, we compared {high.sum()} in the highest quarter "
          f"(at least {cutoff:.2f} times expected effort) with {on_budget.sum()} "
          "at or below their benchmark.")
    show_rating(ratings.loc[effort.index[compare]], high.loc[compare])

    defects = projects.loc[projects["Defects"].ge(0)]
    density = defects["Defects"] / defects["Kloc"]
    cutoff = density.quantile(0.75)
    print("\nWhy do some projects report far more defects per thousand lines?")
    print(f"  The highest quarter started at {cutoff:.1f} reported defects per thousand "
          f"lines, versus a median of {density.median():.1f} across {len(density)} projects.")
    show_rating(ratings.loc[density.index], density.ge(cutoff), density)
    print("  These are historical associations among project ratings. The records cannot "
          "establish causes or tell us which defects were present at shipment.")


if __name__ == "__main__":
    main()
