"""Show Sam two predictions on customer records held out from training."""

from heapq import nsmallest
from random import Random
from statistics import mean

from demo_marketing_01_remember import read_customers


PROFILE = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
)
CAMPAIGN = PROFILE + tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
PURCHASES = ("NUMSTOREPURCHASES", "NUMWEBPURCHASES", "NUMCATALOGPURCHASES")


def similar_customers(training, examples, features, neighbors):
    """Yield the closest training records for each example."""
    columns = []
    for name in features:
        values = [row[name] for row in training if row[name] is not None]
        if values and min(values) != max(values):
            columns.append((name, max(values) - min(values)))

    # Treat marital status and education as single categories.
    groups = [
        [(name, scale) for name, scale in columns if name.startswith(prefix)]
        for prefix in ("MARITAL_", "EDUCATION_")
    ]
    groups = [
        [(name, scale)] for name, scale in columns
        if not name.startswith(("MARITAL_", "EDUCATION_"))
    ] + [group for group in groups if group]

    def distance(first, second):
        differences = []
        for group in groups:
            known = [
                abs(first[name] - second[name]) / scale
                for name, scale in group
                if first[name] is not None and second[name] is not None
            ]
            differences.append(max(known, default=1))
        return sum(differences)

    for example in examples:
        yield nsmallest(neighbors, training, key=lambda row: distance(example, row))


def predict(training, examples, features, targets, neighbors):
    """Average outcomes from customers with similar known details."""
    for closest in similar_customers(training, examples, features, neighbors):
        yield tuple(mean(row[target] for row in closest) for target in targets)


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    split = len(customers) // 5
    held_out, training = customers[:split], customers[split:]

    known_response = [row for row in training if row["RESPONSE"] in (0, 1)]
    campaign_test = [row for row in held_out if row["RESPONSE"] in (0, 1)]
    scores = predict(known_response, campaign_test, CAMPAIGN, ("RESPONSE",), 25)
    ranked = sorted(zip(scores, campaign_test), key=lambda pair: pair[0], reverse=True)
    (chance,), customer = ranked[0]
    guess = "yes" if chance >= 0.5 else "no"
    priority = ranked[:max(1, len(ranked) // 10)]
    priority_rate = mean(row["RESPONSE"] for _, row in priority)
    overall_rate = mean(row["RESPONSE"] for row in campaign_test)

    print("Will this customer say yes to the next campaign?")
    print(f"  Example customer (CSV record {customer['record']}): guess {guess.upper()}.")
    print(f"  {chance:.0%} of 25 similar customers said yes to the recorded campaign.")
    print(f"  In the check on separate records, {priority_rate:.0%} of the top-scoring")
    print(f"  {len(priority)} customers said yes, compared with {overall_rate:.0%} overall.")
    print("  If the call budget covers about 1 in 10 customers, start with the highest scores.")

    purchase_training = [
        row for row in training if all(row[target] is not None for target in PURCHASES)
    ]
    signup = held_out[0]
    counts, = predict(purchase_training, [signup], PROFILE, PURCHASES, 25)
    print("\nHow often will a new sign-up shop with us?")
    print(f"  Example sign-up (using only the profile from CSV record {signup['record']}):")
    for channel, count in zip(("In store", "Online", "By catalog"), counts):
        print(f"  {channel}: about {count:.1f} purchases.")
    print("  These are averages for 25 similar customers over the dataset's purchase")
    print("  history. The CSV does not specify a time window for the purchase counts.")


if __name__ == "__main__":
    main()
