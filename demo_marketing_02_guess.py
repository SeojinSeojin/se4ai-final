"""Estimate campaign response and shopping activity from similar customers."""

from statistics import mean

from demo_marketing_01_remember import CHANNELS, load_customers


SIGNUP_FIELDS = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CALL_FIELDS = SIGNUP_FIELDS + ("RECENCY", "CUSTOMER_DAYS+") + CHANNELS
RESPONSE = "RESPONSE+"
NEIGHBORS = 25


def similar_customers(customer, history, fields, targets):
    """Find neighbors using scaled differences across shared inputs."""
    eligible = [row for row in history if all(row[name] is not None for name in targets)]
    scales = {}
    for name in fields:
        values = [row[name] for row in eligible if row[name] is not None]
        if customer[name] is not None and values and max(values) > min(values):
            scales[name] = max(values) - min(values)

    def distance(row):
        differences = [
            abs(row[name] - customer[name]) / scale
            for name, scale in scales.items() if row[name] is not None
        ]
        return mean(differences) if differences else float("inf")

    ranked = sorted((distance(row), i) for i, row in enumerate(eligible))
    return [eligible[i] for score, i in ranked[:NEIGHBORS] if score < float("inf")]


def main():
    customers = iter(load_customers())
    example = next(customers, None)
    if example is None:
        print("There are no customer records for either estimate.")
        return
    line, customer = example
    history = [row for _, row in customers]
    print(f"Example customer from CSV line {line} (the header is line 1).")
    print("The example customer's recorded results are held out of both estimates.")

    print("\nWill this customer say yes to the next campaign?")
    neighbors = similar_customers(customer, history, CALL_FIELDS, (RESPONSE,))
    if neighbors:
        yes = sum(row[RESPONSE] == 1 for row in neighbors)
        share = yes / len(neighbors)
        overall = mean(row[RESPONSE] for row in history if row[RESPONSE] is not None)
        print(f"Best guess: {'Yes' if share > 0.5 else 'No'}. "
              f"{yes} of {len(neighbors)} similar customers said yes ({share:.0%}).")
        print(f"The overall past yes rate was {overall:.0%}. "
              "For a limited call budget, start with customers who score highest.")
    else:
        print("There is too little comparable campaign history to make a guess.")

    print("\nHow often might a new sign-up shop with us?")
    neighbors = similar_customers(customer, history, SIGNUP_FIELDS, CHANNELS)
    if neighbors:
        online, catalog, store = (mean(row[name] for row in neighbors) for name in CHANNELS)
        print(f"For a new sign-up with this customer's age, income and household profile, "
              f"the average across {len(neighbors)} similar customers was:")
        print(f"  In store: {store:.1f} | Online: {online:.1f} | By catalog: {catalog:.1f} purchases")
        print("These estimates cover the period represented by the recorded purchase counts.")
    else:
        print("There is too little comparable shopping history to make a guess.")


if __name__ == "__main__":
    main()
