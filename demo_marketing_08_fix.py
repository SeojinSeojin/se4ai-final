"""Compare each customer in two outreach groups with their closest observed peer."""

from statistics import median

from demo_marketing_01_remember import RESPONSE, read_customers
from demo_marketing_02_guess import CAMPAIGN_FIELDS, similar_customers


DEALS = "NUMDEALSPURCHASES+"
LAPSE_DAYS = 60
LABELS = {
    "AGE": "age in years",
    "INCOME": "income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "RECENCY": "days since last purchase",
    "purchases": "recorded purchases",
}


def discount_share(customer):
    deals, purchases = customer[DEALS], customer["purchases"]
    if deals is not None and purchases and 0 <= deals <= purchases:
        return deals / purchases
    return None


def compare(group, peers, fields, measure, label, gap_unit, value_format):
    if not group or not peers:
        print("There are too few records with known values to make this comparison.")
        return

    closest = similar_customers(peers, fields, ())
    matches = [(row, customer, *closest(customer)[0]) for row, customer in group]
    changes = [measure(peer) - measure(customer) for _, customer, _, peer in matches]
    typical = median(changes)
    print(f"Matched all {len(matches):,} customers to their closest recorded peer "
          f"from {len(peers):,} eligible peers. Peers can be reused.")
    print("Closeness uses household details, purchase activity and earlier campaign "
          "responses, with each matching field scaled to its range.")
    gap = 100 * typical if value_format == ".1%" else typical
    print(f"Median gap in {label} (peer minus customer): {gap:+.1f} {gap_unit}.")
    index = min(range(len(matches)), key=lambda i: abs(changes[i] - typical))
    row, customer, peer_row, peer = matches[index]
    print(f"Example near that gap, CSV row {row} and its closest peer, row {peer_row}:")
    print(f"  {label}: {measure(customer):{value_format}} → {measure(peer):{value_format}}")
    for field in fields:
        before, after = customer[field], peer[field]
        if before != after and before is not None and after is not None:
            if field.startswith("ACCEPTEDCMP"):
                campaign = field[-1]
                print(f"  Accepted earlier campaign {campaign}: "
                      f"{'yes' if before else 'no'} → {'yes' if after else 'no'}")
            else:
                print(f"  {LABELS[field]}: {before:,.0f} → {after:,.0f}")
        elif before is None or after is None:
            print(f"  {LABELS.get(field, field)}: missing for at least one customer")


def main():
    customers = list(read_customers())
    fields = tuple(field for field in CAMPAIGN_FIELDS if (field in LABELS and field != "RECENCY")
                   or field.startswith("ACCEPTEDCMP"))
    fields += ("purchases",)

    print("Customers who last bought more than 60 days ago")
    lapsed = [(row, c) for row, c in customers
              if c["RECENCY"] is not None and c["RECENCY"] > LAPSE_DAYS]
    responders = [(row, c) for row, c in customers
                  if c[RESPONSE] == 1 and c["RECENCY"] is not None]
    print(f"{sum(c[RESPONSE] == 1 for _, c in lapsed):,} of {len(lapsed):,} lapsed customers "
          "already said yes to the recorded offer.")
    print("For lapsed customers who did not respond, the closest peer can be any "
          "customer who said yes. Days since last purchase are compared after matching.")
    compare([(row, c) for row, c in lapsed if c[RESPONSE] == 0],
            responders, fields, lambda c: c["RECENCY"], "days since last purchase", "days", ".0f")

    print("\nCustomers who mostly buy on discount")
    print("Mostly means more than half of recorded purchases. Full-price purchases "
          "are estimated as total purchases minus recorded deal purchases.")
    shoppers = [(row, c, discount_share(c)) for row, c in customers]
    compare([(row, c) for row, c, share in shoppers if share is not None and share > 0.5],
            [(row, c) for row, c, share in shoppers if share is not None and share < 0.5],
            fields + ("RECENCY",), discount_share, "share of purchases on discount", "percentage points", ".1%")
    print("\nThese are differences between real customers in the CSV. "
          "The comparisons cannot establish what would change anyone’s behavior.")


if __name__ == "__main__":
    main()
