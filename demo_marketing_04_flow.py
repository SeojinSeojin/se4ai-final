"""Replay coupon decisions using only profile fields available at sign-up."""

import csv
import heapq
import math
from bisect import bisect_left, bisect_right
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME", "MARITAL_STATUS", "EDUCATION"
)
SEED_SIZE = 200
PANEL_SIZE = 100
BATCH_SIZE = 100
NEIGHBORS = 80
CONTACT_SHARE = 0.20
MAX_CHANGES = 2
STABLE_CHECKS = 3


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        customers = []
        for raw in reader:
            customer = {
                name: None if raw[name].strip() in {"?", ""} else
                float(raw[name]) if name[0].isupper() else raw[name].strip()
                for name in columns
            }
            for prefix, field in (("MARITAL_", "MARITAL_STATUS"),
                                  ("EDUCATION_", "EDUCATION")):
                active = [name[len(prefix):] for name in columns
                          if name.startswith(prefix) and customer[name] == 1]
                customer[field] = active[0] if len(active) == 1 else None
            customers.append(customer)
    return columns, customers


class CouponModel:
    def __init__(self, columns, seed):
        self.scales = {}
        for name in SIGNUP_FIELDS:
            values = sorted(row[name] for row in seed if row[name] is not None)
            if values and isinstance(values[0], float):
                low = values[len(values) // 20]
                high = values[len(values) * 19 // 20]
                self.scales[name] = (low, high - low or 1)

        self.goals = {}
        for name in columns:
            if name.endswith(("+", "-")) and name != "RESPONSE+":
                values = sorted(row[name] for row in seed if row[name] is not None)
                if values:
                    self.goals[name] = values

        self.history = []
        self.learn(seed)

    def profile(self, customer):
        values = []
        for name in SIGNUP_FIELDS:
            value = customer[name]
            if value is not None and name in self.scales:
                low, span = self.scales[name]
                value = min(1.0, max(0.0, (value - low) / span))
            values.append(value)
        return tuple(values)

    def learn(self, customers):
        for customer in customers:
            response = customer["RESPONSE+"]
            if response not in (0, 1):
                continue
            desirability = {}
            for name, values in self.goals.items():
                value = customer[name]
                if value is None:
                    desirability[name] = 0.5
                    continue
                rank = (bisect_left(values, value) + bisect_right(values, value)) / (2 * len(values))
                desirability[name] = rank if name.endswith("+") else 1 - rank

            # Give tenure its own share rather than counting it as one of many
            # purchase and engagement measures.
            tenure = desirability.pop("CUSTOMER_DAYS+", 0.5)
            activity = (sum(desirability.values()) / len(desirability)
                        if desirability else 0.5)
            reward = response * (0.75 + 0.125 * activity + 0.125 * tenure)
            self.history.append((self.profile(customer), response, reward))

    def estimate(self, profile):
        if all(value is None for value in profile) or not self.history:
            return None

        def distance(example):
            total = 0.0
            compared = 0
            for left, right in zip(profile, example[0]):
                if left is not None and right is not None:
                    total += abs(left - right) if isinstance(left, float) else left != right
                    compared += 1
            return total / compared if compared else math.inf

        neighbors = heapq.nsmallest(NEIGHBORS, self.history, key=distance)
        neighbors = [row for row in neighbors if math.isfinite(distance(row))]
        if not neighbors:
            return None
        return (sum(row[2] for row in neighbors) / len(neighbors),
                sum(row[1] for row in neighbors) / len(neighbors))


def panel_decisions(model, panel):
    scores = []
    for index, profile in enumerate(panel):
        estimate = model.estimate(profile)
        if estimate is not None and estimate[0] > 0:
            scores.append((estimate[0], -index))
    slots = math.floor(len(panel) * CONTACT_SHARE)
    ranked = sorted(scores, reverse=True)[:slots]
    if not ranked:
        return math.inf, set()
    threshold = ranked[-1][0]
    return threshold, {-index for score, index in scores if score >= threshold}


def main():
    columns, customers = read_customers()
    start = SEED_SIZE + PANEL_SIZE
    model = CouponModel(columns, customers[:SEED_SIZE])
    panel = [model.profile(row) for row in customers[SEED_SIZE:start]]
    threshold, previous = panel_decisions(model, panel)
    anchor = previous
    stable_checks = 0
    stable_at = None
    sends = 0

    print("Coupon decisions for Sam")
    print(f"Starting with {SEED_SIZE} past customers and a separate panel of "
          f"{len(panel)} profiles to check whether advice changes.")
    print("Each decision uses sign-up details and outcomes from earlier batches. "
          "Past response drives the score, with smaller weights for purchasing, engagement and tenure.")
    print("The cutoff targets roughly 1 in 5 contacts on the check panel. "
          "Actual sends can vary with who signs up.")
    print("This replay uses file order and assumes outcomes become available after each "
          "batch. Tenure is a proxy for staying, and past campaign response alone "
          "cannot tell us how many extra sales a coupon would generate.")
    print()

    stream = customers[start:]
    for offset in range(0, len(stream), BATCH_SIZE):
        batch = stream[offset:offset + BATCH_SIZE]
        for number, customer in enumerate(batch, offset + 1):
            estimate = model.estimate(model.profile(customer))
            if estimate is None:
                print(f"Sign-up {number:4d}  Skip coupon. Too little profile information.")
                continue
            score, response_rate = estimate
            send = score >= threshold
            sends += send
            decision = "Send coupon" if send else "Skip coupon"
            print(f"Sign-up {number:4d}  {decision}. "
                  f"{response_rate:.0%} of similar past customers responded.")

        model.learn(batch)
        threshold, current = panel_decisions(model, panel)
        if (len(previous ^ current) <= MAX_CHANGES
                and len(anchor ^ current) <= MAX_CHANGES):
            if len(batch) == BATCH_SIZE:
                stable_checks += 1
                if stable_checks == STABLE_CHECKS:
                    stable_at = offset + len(batch)
        else:
            stable_checks = 0
            stable_at = None
            anchor = current
        previous = current

    print()
    print(f"Coupon total: {sends} of {len(stream)} new sign-ups.")
    print(f"Stability rule: at most {MAX_CHANGES} decisions change on the same "
          f"{len(panel)} profiles, compared with both the prior check and the "
          f"start of the streak, for {STABLE_CHECKS} full batches of {BATCH_SIZE}.")
    if stable_at is None:
        print(f"Keep checking. The advice did not meet that rule at the end of "
              f"the {len(stream)}-sign-up replay.")
    else:
        print(f"The advice became steady after {stable_at} new sign-ups and "
              "stayed within that tolerance through the end of this replay.")


if __name__ == "__main__":
    main()
