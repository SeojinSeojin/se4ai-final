"""Estimate campaign response and shopping frequency from similar customers."""

from heapq import nsmallest
from random import Random
from statistics import pstdev

from demo_marketing_01_remember import (
    CHANNELS, FEATURES, RESPONSE, average, load_customers,
)


def similar_customers(train, examples, features, target, neighbors=35):
    """Yield the closest customers with known outcomes for each example."""
    known = [customer for customer in train if customer[target] is not None]
    scales = {}
    for field in features:
        values = [customer[field] for customer in known if customer[field] is not None]
        if values:
            scales[field] = pstdev(values) or 1

    for example in examples:
        available = [(field, example[field], scale) for field, scale in scales.items()
                     if example[field] is not None]

        def distance(customer):
            return sum(
                ((value - customer[field]) / scale) ** 2
                if customer[field] is not None else 1
                for field, value, scale in available
            )

        if available:
            similar = nsmallest(neighbors, known, key=distance)
        else:
            similar = known
        yield similar


def predict(train, examples, features, target, neighbors=35):
    """Average the observed outcomes of the closest customers."""
    for similar in similar_customers(train, examples, features, target, neighbors):
        yield average(similar, target)


def main():
    customers = load_customers()
    rows = list(range(len(customers)))
    Random(42).shuffle(rows)
    split = len(rows) // 5
    train = [customers[row] for row in rows[split:]]
    example_row = rows[0]
    example = customers[example_row]

    campaign_features = (*FEATURES, *(f"ACCEPTEDCMP{i}" for i in range(1, 6)))
    chance = next(predict(train, [example], campaign_features, RESPONSE))
    base_rate = average(train, RESPONSE)
    reply = "Yes" if chance > 0.5 else "No"
    print("Would this customer say yes to the next campaign?")
    print(f"Best guess for data row {example_row + 1}: {reply}.")
    print(f"{chance:.0%} of similar customers said yes in the recorded campaign,")
    print(f"compared with {base_rate:.0%} across the customers used for comparison.")
    print("Use the estimated response rate to rank calls when the budget is limited.")

    signup_features = (
        "AGE", "INCOME", "KIDHOME", "TEENHOME",
        *(field for field in example if field.startswith(("MARITAL_", "EDUCATION_"))),
    )
    print("\nHow often might a new sign-up shop with us?")
    print(f"Using only the sign-up details from data row {example_row + 1}:")
    for label, target in zip(("In store", "Online", "By catalog"), reversed(CHANNELS)):
        estimate = next(predict(train, [example], signup_features, target))
        print(f"  {label}: about {estimate:.1f} purchases")
    print("These counts cover the same recording period as the purchase data.")
    print("The CSV does not specify the length of that period.")


if __name__ == "__main__":
    main()
