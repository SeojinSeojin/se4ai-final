"""Replay sign-ups and update coupon advice as historical outcomes arrive."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SEED_SIZE = 300
BATCH_SIZE = 50
COUPON_SHARE = 0.20
MAX_SWITCH_SHARE = 0.02
STABLE_CHECKS = 3


def read_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 1  # Data row number, excluding the header.
    goals = [name for name in customers if name.endswith(("+", "-"))]
    # Use only fields we assume can be collected when a customer signs up.
    features = [
        name for name in customers
        if not name.endswith(("+", "-", "X"))
        and (
            name in {"INCOME", "AGE", "KIDHOME", "TEENHOME"}
            or name.startswith(("MARITAL_", "EDUCATION_"))
        )
    ]
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    for name in numeric + [name for name in goals if name[0].isupper()]:
        customers[name] = pd.to_numeric(customers[name])
    encoding = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbolic),
    ])
    return customers, features, goals, encoding


def main():
    customers, features, goals, encoding = read_customers()
    replay, panel = train_test_split(customers, test_size=0.20, random_state=42)
    seed = replay.iloc[:SEED_SIZE]
    stream = replay.iloc[SEED_SIZE:]
    model = make_pipeline(
        encoding, RandomForestRegressor(
            n_estimators=80, min_samples_leaf=15, random_state=42, n_jobs=-1
        )
    )

    # Freeze the outcome scales so the definition of customer value stays fixed.
    scales = MinMaxScaler(clip=True).fit(seed[goals])
    minimize = np.array([name.endswith("-") for name in goals])

    def fit(history):
        outcomes = scales.transform(history[goals])
        outcomes[:, minimize] = 1 - outcomes[:, minimize]
        # Average the available goals for each customer rather than treating
        # unknown outcomes as successes or failures.
        observed = np.isfinite(outcomes).any(axis=1)
        value = np.nanmean(outcomes[observed], axis=1)
        model.fit(history.loc[observed, features], value)
        panel_scores = model.predict(panel[features])
        cutoff = np.quantile(panel_scores, 1 - COUPON_SHARE)
        return cutoff, panel_scores >= cutoff

    cutoff, previous_advice = fit(seed)
    stable_checks = 0
    first_stable = None
    mailed = 0

    print("Coupon advice for Sam")
    print(f"Historical replay starts with {len(seed)} known customers. "
          "Sign-ups are replayed in a fixed random order.")
    print("At sign-up, advice uses only the customer profile. The score gives equal "
          "weight to the marked outcomes, including purchases, web visits, "
          "campaign response, customer tenure and fewer complaints.")
    print("Customer tenure stands in for retention. The data measures past outcomes "
          "and cannot tell us how many extra sales a coupon would cause.")
    print(f"Send when the score reaches the cutoff for the top {COUPON_SHARE:.0%} "
          "of a fixed reference group. The actual send rate can vary.")
    print(f"Check stability every {BATCH_SIZE} sign-ups. Advice is stable when at most "
          f"{MAX_SWITCH_SHARE:.0%} of the same {len(panel)} reference customers "
          f"switch decisions at each of {STABLE_CHECKS} consecutive checks.")
    print("The replay assumes each batch's outcomes become available after its "
          "coupon decisions. Reference customers stay outside model training.\n")

    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream.iloc[start:start + BATCH_SIZE]
        scores = model.predict(batch[features])
        for number, (row, score) in enumerate(zip(batch.index, scores), start + 1):
            send = score >= cutoff
            mailed += int(send)
            decision = "Send a coupon" if send else "Skip the coupon"
            print(f"Sign-up {number:4d} (CSV data row {row:4d})  {decision}")

        seen = start + len(batch)
        cutoff, advice = fit(replay.iloc[:SEED_SIZE + seen])
        switched = np.mean(advice != previous_advice)
        previous_advice = advice
        print(f"After {seen} sign-ups, {switched:.1%} of reference decisions changed.")
        if switched > MAX_SWITCH_SHARE:
            stable_checks = 0
            first_stable = None
        elif len(batch) == BATCH_SIZE:
            stable_checks += 1
            if stable_checks == STABLE_CHECKS:
                first_stable = seen
                print(f"Stability rule met after {seen} new sign-ups.")

    print(f"\nCoupon recommendation for {mailed} of {len(stream)} "
          f"new sign-ups ({mailed / len(stream):.1%}).")
    if first_stable is None:
        print("Keep checking. The advice had no confirmed stable run "
              "that lasted through the end of this replay.")
    else:
        print(f"The advice was confirmed stable after {first_stable} new sign-ups "
              "and stayed within the change limit through the end of the replay.")


if __name__ == "__main__":
    main()
