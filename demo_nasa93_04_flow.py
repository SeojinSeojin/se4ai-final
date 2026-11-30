"""Review incoming NASA-style software proposals and track estimate stability."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import NASA_DATA, OUTCOMES, load_customers


REVIEW_MARGIN = 0.20
CHECK_EVERY = 5
MAX_CHANGE = 0.10
STABLE_CHECKS = 3


def estimate(model, sizes):
    return np.expm1(model.predict(np.log(np.asarray(sizes).reshape(-1, 1)))).clip(0)


def review(model, size, caps, size_range):
    """Assess a proposal using its planned size and the office's two limits."""
    if not np.isfinite(size) or not size_range[0] <= size <= size_range[1]:
        return "QUESTION", None
    forecasts = estimate(model, [size])[0]
    if (forecasts > caps * (1 + REVIEW_MARGIN)).any():
        return "REJECT", forecasts
    if (forecasts <= caps * (1 - REVIEW_MARGIN)).all():
        return "APPROVE", forecasts
    return "QUESTION", forecasts


def main():
    projects = load_customers(NASA_DATA)[OUTCOMES].astype(float).dropna()
    projects = projects.loc[projects["Kloc"].gt(0)]
    history, check = train_test_split(projects, test_size=0.20, random_state=42)
    seed_count = 20
    caps = history.iloc[:seed_count][OUTCOMES[1:]].quantile(0.75).to_numpy()
    features = np.log(history[["Kloc"]].to_numpy())
    outcomes = np.log1p(history[OUTCOMES[1:]].to_numpy())
    model = LinearRegression().fit(features[:seed_count], outcomes[:seed_count])
    previous = estimate(model, check["Kloc"])
    changes = []

    print("Should I approve this proposal?")
    print(f"Replaying {len(history) - seed_count} historical projects in shuffled order, "
          f"starting with {seed_count} completed projects.")
    print("Each proposal is scored from planned size before its outcomes are revealed. "
          "The replay uses recorded size as a stand-in for planned size.")
    print(f"Example limits are {caps[0]:,.0f} staff-months and {caps[1]:,.0f} reported defects "
          "(the starting projects' 75th percentiles).")
    print(f"Approve when both estimates are at least {REVIEW_MARGIN:.0%} below their limits. "
          f"Reject when either is more than {REVIEW_MARGIN:.0%} above.")
    print("Question proposals in between or with size outside the completed-project range.")
    print("CSV row numbers count the header as row 1.")

    for count in range(seed_count, len(history)):
        row = history.iloc[count]
        known_sizes = history["Kloc"].iloc[:count]
        decision, forecasts = review(model, row["Kloc"], caps,
                                     (known_sizes.min(), known_sizes.max()))
        detail = ("size outside prior experience" if forecasts is None else
                  f"{forecasts[0]:,.0f} staff-months and {forecasts[1]:,.0f} reported defects")
        print(f"  Row {row.name:>2} | {row['Kloc']:>7g} thousand lines | {decision:<8} | {detail}")

        # In the replay, each project's results arrive before the next proposal.
        seen = count + 1
        model.fit(features[:seen], outcomes[:seen])
        if (seen - seed_count) % CHECK_EVERY == 0 or seen == len(history):
            current = estimate(model, check["Kloc"])
            change = np.max(np.abs(current - previous) / np.maximum(previous, 1))
            changes.append((seen, change))
            previous = current

    print("\nWhen have I seen enough completed projects for the estimates to settle?")
    print(f"We re-estimate the same {len(check)} separate projects every {CHECK_EVERY} completions "
          "and at the end. Their outcomes are kept out of training.")
    print(f"Steady means every effort and defect estimate moves by at most {MAX_CHANGE:.0%} "
          f"for {STABLE_CHECKS} checks in a row, with no later breach in the replay.")
    print("Changes are relative to the previous estimate, with a minimum baseline of one unit.")
    for seen, change in changes:
        print(f"  {seen:>2} completed projects | largest change {change:>5.1%}")
    last_large_move = max(
        (i for i, (_, change) in enumerate(changes) if change > MAX_CHANGE), default=-1
    )
    confirmation = last_large_move + STABLE_CHECKS
    if confirmation < len(changes):
        print(f"Estimates met this rule after {changes[confirmation][0]} completed projects "
              "in this replay.")
    else:
        print(f"The {len(history)} completed projects used for learning were insufficient "
              "to establish stability in this replay.")


if __name__ == "__main__":
    main()
