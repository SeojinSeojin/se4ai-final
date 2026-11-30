"""Screen proposals and track how much their estimates move as projects finish."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from demo_nasa93_01_remember import DATA, DEFECTS, DRIVERS, EFFORT
from demo_nasa93_02_guess import effort_defect_model

TARGETS = [EFFORT, DEFECTS]
FEATURES = list(DRIVERS)
TOLERANCE = 0.10
CHECKS_NEEDED = 3
CHECK_EVERY = 5


def recommendation(estimate, lower, upper):
    if (estimate > upper).any():
        return "Reject"
    if (estimate <= lower).all():
        return "Approve"
    return "Question"


def main():
    records = pd.read_csv(DATA, skipinitialspace=True, na_values="?").dropna(subset=TARGETS)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    available, monitor = next(splitter.split(records, groups=records["idX"]))
    pool, profiles = records.iloc[available], records.iloc[monitor]
    project_ids = np.random.default_rng(42).permutation(pool["idX"].unique())
    seed_count = 20
    history = pool[pool["idX"].isin(project_ids[:seed_count])]
    lower, upper = history.groupby("idX")[TARGETS].median().quantile([0.5, 0.8]).to_numpy()

    model = effort_defect_model()
    model.fit(history[FEATURES], history[TARGETS])
    reference = model.predict(profiles[FEATURES])

    print("What should I do as each proposal arrives?")
    print("  This demo replays past projects in shuffled order, starting with "
          f"{seed_count} completed projects.")
    print("  We estimate staff-months and defects from proposal ratings. We score")
    print("  each project before learning its recorded effort and defect count.")
    print("  The file records total defects. It does not say which shipped.")
    print("  With no office limits supplied, we use fixed screening limits from the starting history.")
    print(f"  Approve if both estimates are at or below {lower[0]:,.0f} staff-months "
          f"and {lower[1]:,.0f} defects (historical medians).")
    print(f"  Reject if either exceeds {upper[0]:,.0f} staff-months "
          f"or {upper[1]:,.0f} defects (historical 80th percentiles).")
    print("  Question the rest.")
    print("  Project | CSV line | Staff-months | Defects | Advice")

    checks = []
    streak = 0
    settled_at = None
    for seen, project_id in enumerate(project_ids[seed_count:], seed_count + 1):
        proposal = pool[pool["idX"] == project_id]
        for index, estimate in zip(proposal.index, model.predict(proposal[FEATURES])):
            advice = recommendation(estimate, lower, upper)
            print(f"  {project_id:7} | {index + 2:8} | {estimate[0]:12,.0f} | "
                  f"{estimate[1]:7,.0f} | {advice}")

        history = pd.concat([history, proposal])
        model.fit(history[FEATURES], history[TARGETS])
        if (seen - seed_count) % CHECK_EVERY == 0 or seen == len(project_ids):
            current = model.predict(profiles[FEATURES])
            change = (np.abs(current - reference) / np.maximum(np.abs(reference), 1)).max(axis=0)
            checks.append((seen, *change))
            if (change <= TOLERANCE).all():
                streak += 1
                if streak == CHECKS_NEEDED:
                    settled_at = seen
            else:
                reference = current
                streak = 0
                settled_at = None

    print("\nHow many completed projects before estimates settle?")
    print(f"  Every {CHECK_EVERY} projects and at the end, we score the same "
          f"{profiles['idX'].nunique()} reserved projects.")
    print(f"  Estimates count as steady when every profile's effort and defects stay within "
          f"{TOLERANCE:.0%} of the same baseline for {CHECKS_NEEDED} checks in a row.")
    print("  A larger move resets the baseline. The table shows the largest moves at each check.")
    print("  Completed projects | Effort move | Defect move")
    for seen, effort, defects in checks:
        print(f"  {seen:18} | {effort:11.1%} | {defects:11.1%}")
    if settled_at is None:
        print(f"  The estimates had yet to settle after {len(project_ids)} completed projects.")
    else:
        print(f"  The estimates met the stability rule after {settled_at} completed projects "
              "and held through the end of the replay.")


if __name__ == "__main__":
    main()
