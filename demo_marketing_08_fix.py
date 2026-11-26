"""Find the closest historical comparison for each customer in two groups."""

import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LAPSED_DAYS = 60
DEALS = "NUMDEALSPURCHASES+"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
PROFILE = {
    "AGE": "Age (years)",
    "INCOME": "Annual household income",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teens at home",
    "CUSTOMER_DAYS+": "Time as a customer (days)",
    "RECENCY": "Time since last purchase (days)",
}


@dataclass(frozen=True)
class Customer:
    line: int
    profile: tuple
    response: float | None
    days_since_purchase: float | None
    deals: float | None
    purchases: float | None

    @property
    def deal_share(self):
        if self.purchases and self.deals is not None and 0 <= self.deals <= self.purchases:
            return self.deals / self.purchases
        return None


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for row in reader:
            values = {
                name: None if value in ("?", "") else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            channels = [values[name] for name in CHANNELS]
            yield Customer(
                reader.line_num,
                tuple(values[name] for name in PROFILE),
                values["RESPONSE+"],
                values["RECENCY"],
                values[DEALS],
                None if None in channels else sum(channels),
            )


def profile_scales(customers):
    for column in zip(*(customer.profile for customer in customers)):
        values = sorted(value for value in column if value is not None)
        last = len(values) - 1
        # Scale by the middle 90% so extremes have little influence.
        spread = values[int(last * .95)] - values[int(last * .05)] if values else 0
        yield spread or 1


def distance(left, right, scales):
    return sum(
        1 if a is None or b is None else min(abs(a - b) / scale, 1)
        for a, b, scale in zip(left.profile, right.profile, scales)
    ) / len(scales)


def describe_matches(targets, references, scales):
    if not targets or not references:
        print("There are too few usable records to make this comparison.")
        return None

    matches = []
    for target in targets:
        gap, _, reference = min(
            (distance(target, candidate, scales), candidate.line, candidate)
            for candidate in references
        )
        matches.append((gap, target.line, target, reference))

    gap, _, target, reference = min(matches)
    print(f"Matched {len(targets):,} customers against {len(references):,} possible comparisons.")
    print(f"Closest example is on CSV lines {target.line:,} and {reference.line:,}.")
    print("The file has no customer IDs, so these are comparisons between records.")
    if gap == 0:
        print("The two records match on every profile measure below.")
    else:
        print("Here is how the closest pair compares (first customer, then comparison customer).")
    for label, left, right in zip(PROFILE.values(), target.profile, reference.profile):
        if gap != 0 and left == right and left is not None:
            continue
        first, second = ("unknown" if value is None else f"{value:,g}" for value in (left, right))
        print(f"  {label} — {first} vs. {second}")
    return target, reference


def main():
    customers = list(read_customers())
    scales = tuple(profile_scales(customers))

    print("1. How do lapsed customers compare with customers who responded?")
    print("Lapsed means more than 60 days since the last purchase.")
    lapsed = [
        customer for customer in customers
        if customer.days_since_purchase is not None and customer.days_since_purchase > LAPSED_DAYS
    ]
    responders = [customer for customer in customers if customer.response == 1]
    print(f"{sum(customer.response == 1 for customer in lapsed):,} of the {len(lapsed):,} "
          "lapsed customers responded to the recorded campaign.")
    match = describe_matches(
        [customer for customer in lapsed if customer.response == 0], responders, scales
    )
    if match:
        print("The first customer did not respond to the recorded campaign. The comparison customer did.")

    print("\n2. How do mostly-discount shoppers compare with mostly-full-price shoppers?")
    print("We count web, catalog and store purchases together and treat purchases without "
          "a recorded deal as full price.")
    discount = []
    full_price = []
    for customer in customers:
        share = customer.deal_share
        if share is None or share == .5:
            continue
        group = discount if share > .5 else full_price
        group.append(customer)
    match = describe_matches(discount, full_price, scales)
    if match:
        target, reference = match
        print(f"Discount purchases — {target.deals:g} of {target.purchases:g} "
              f"({target.deal_share:.1%}) vs. {reference.deals:g} of {reference.purchases:g} "
              f"({reference.deal_share:.1%}).")
        print(f"Typical discount share (median) — {median(c.deal_share for c in discount):.1%} "
              f"for mostly-discount shoppers and "
              f"{median(c.deal_share for c in full_price):.1%} for mostly-full-price shoppers.")

    print("\nThe closest pairs show what differed in these records. "
          "They cannot tell us which changes would make someone respond or pay full price.")


if __name__ == "__main__":
    main()
