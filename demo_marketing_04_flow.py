"""Replay coupon decisions using registration details and later outcomes."""

from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = {"INCOME", "KIDHOME", "TEENHOME", "AGE"}
HISTORY_SIZE = 200
CALIBRATION_SIZE = 200
PROBE_SIZE = 200
BATCH_SIZE = 100
COUPON_SHARE = 0.20
MAX_CHANGED_SHARE = 0.02
REQUIRED_CHECKS = 3


def signup_profile(row, model):
    """Expose only the fields available when a customer signs up."""
    profile = ["?"] * len(row)
    for col in model.x:
        profile[col.at] = row[col.at]
    return profile


def fit_adviser(history, calibration):
    """Learn an outcome score and set a cutoff using separate profiles."""
    rank = ezr.ranker(history)
    scores = sorted(rank(profile) for profile in calibration)
    cutoff = scores[int(len(scores) * COUPON_SHARE)]

    def send_coupon(profile):
        # Hold back customers tied at the cutoff to stay within the reference share.
        return rank(profile) < cutoff

    return send_coupon


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    # Keep the MOOT goals and hide all fields that require purchase or campaign history.
    model_names = [
        name if name in SIGNUP_FIELDS or name.endswith(("+", "-", "!", "X"))
        else name + "X"
        for name in names
    ]
    history = ezr.Tbl([model_names])
    rows = list(source)
    Random(42).shuffle(rows)

    calibration_end = HISTORY_SIZE + CALIBRATION_SIZE
    probe_end = calibration_end + PROBE_SIZE
    calibration = [signup_profile(row, history) for row in rows[HISTORY_SIZE:calibration_end]]
    probe = [signup_profile(row, history) for row in rows[calibration_end:probe_end]]
    arrivals = rows[probe_end:]

    def record_outcomes(row):
        if all(row[col.at] != "?" for col in history.y):
            ezr.addRow(history, row)

    for row in rows[:HISTORY_SIZE]:
        record_outcomes(row)

    advise = fit_adviser(history, calibration)
    previous = [advise(profile) for profile in probe]
    changes = []
    sent = 0

    print("Coupon advice for Sam")
    print(f"I start with {HISTORY_SIZE} past customers, then replay new sign-ups in a fixed, shuffled order.")
    print("In this replay, each customer's later results become available after their coupon decision.")
    print("Each decision uses income, age, and the numbers of children and teens at home.")
    print("The score combines the recorded buying, response, tenure, and other marked goals.")
    print("I set the cutoff to target up to 1 coupon per 5 customers in a separate reference group.")
    print("The share of new sign-ups who qualify can vary.")
    print("The records support prioritizing likely good customers. They do not show who buys because of a coupon.")
    print()

    for count, row in enumerate(arrivals, 1):
        send = advise(signup_profile(row, history))
        sent += send
        print(f"Sign-up {count:4d} — {'Send a coupon' if send else 'Skip the coupon'}")
        # Replay the later observation only after making the sign-up decision.
        record_outcomes(row)
        if count % BATCH_SIZE == 0 or count == len(arrivals):
            advise = fit_adviser(history, calibration)
            current = [advise(profile) for profile in probe]
            changed = sum(before != after for before, after in zip(previous, current))
            changes.append((count, changed))
            previous = current

    print(f"\nCoupon total — {sent} of {len(arrivals)} sign-ups ({sent / len(arrivals):.1%}).")
    print("\nWhen the advice settled")
    print(f"After each batch I checked the same {len(probe)} separate customer profiles.")
    print(f"I call the advice steady after {REQUIRED_CHECKS} consecutive checks with "
          f"at most {MAX_CHANGED_SHARE:.0%} of those recommendations changing.")
    consecutive = 0
    steady_at = None
    for count, changed in changes:
        print(f"After {count:4d} new sign-ups — {changed:3d} recommendations changed.")
        if changed / len(probe) <= MAX_CHANGED_SHARE:
            consecutive += 1
            if consecutive == REQUIRED_CHECKS:
                steady_at = count
        else:
            consecutive = 0
            steady_at = None

    if steady_at is None:
        print(f"The advice had not settled by the end of the replay ({len(arrivals)} new sign-ups).")
    else:
        print(f"The advice met the steady rule after {steady_at} new sign-ups "
              "and stayed within it at every remaining check.")


if __name__ == "__main__":
    main()
