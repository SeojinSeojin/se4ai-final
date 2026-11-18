"""Explain a small outreach shortlist using recorded customer behavior."""

from demo_marketing_01_remember import RESPONSE, TENURE, percentiles, purchases, read_customers
from demo_marketing_02_guess import PAST_CAMPAIGNS, nearest_customers


BUDGET = 10
FEATURES = ("Purchases", "Earlier offers accepted", TENURE)
LABELS = ("recorded purchases", "earlier offers accepted", "days as a customer")


def describe(profile):
    return ", ".join(f"{profile[name]:,.0f} {label}" for name, label in zip(FEATURES, LABELS))


def main():
    customers = read_customers()
    profiles, incomplete = [], []
    for line, row in customers:
        offers = [row[name] for name in PAST_CAMPAIGNS]
        profile = dict(zip(FEATURES, (
            purchases(row),
            sum(offers) if all(value in (0, 1) for value in offers) else None,
            row[TENURE],
        )))
        profile[RESPONSE] = row[RESPONSE]
        if any(profile[name] is None for name in FEATURES):
            incomplete.append((line, profile))
        else:
            profiles.append((line, profile))

    print(f"Assumed budget: up to {BUDGET} customers for mail or phone outreach.")
    print("Customers earn equal credit for ranking higher in purchases, earlier")
    print("offer acceptances, and days as a customer. We break ties by CSV line.")
    print("Days as a customer measure past tenure. Future retention and the effect")
    print("of new outreach are unknown. Use the CSV line to look up each record.")

    ranks = {
        name: percentiles([profile[name] for _, profile in profiles])
        for name in FEATURES
    }

    def priority(customer):
        line, profile = customer
        return (-sum(ranks[name][profile[name]] for name in FEATURES), line)

    ranked = sorted(profiles, key=priority)
    selected, skipped = ranked[:BUDGET], ranked[BUDGET:]

    print("\n1. Why hold off on paid outreach?")
    if skipped:
        cutoff_line, cutoff = selected[-1]
        print(f"{len(skipped):,} customers fell below the available slots.")
        print(f"The last customer to get a slot (CSV line {cutoff_line:,}) had {describe(cutoff)}.")
        print("Here are examples from just below the cutoff and from the bottom of the list.")
        examples = skipped if len(skipped) <= 4 else skipped[:2] + skipped[-2:]
        for line, profile in examples:
            gaps = [
                f"{profile[name]:,.0f} {label} compared with {cutoff[name]:,.0f}"
                for name, label in zip(FEATURES, LABELS) if profile[name] < cutoff[name]
            ]
            reason = ", and ".join(gaps) if gaps else "tied at the cutoff and ranked later by CSV line"
            print(f"  Skip CSV line {line:,} for this round. {reason.capitalize()}.")
    else:
        print("Every customer with enough information fits within the budget.")
    if incomplete:
        print(f"Hold off on {len(incomplete):,} customers with incomplete shopping, offer, or tenure records.")
        for line, profile in incomplete[:2]:
            missing = ", ".join(label for name, label in zip(FEATURES, LABELS) if profile[name] is None)
            print(f"  CSV line {line:,} is missing {missing}.")

    print("\n2. Who should we contact, and how did similar customers respond?")
    print("We match on purchases, earlier offers accepted, and days as a customer.")
    print("Each match is another customer with a recorded latest-offer result.")
    history = [(line, profile) for line, profile in profiles if profile[RESPONSE] in (0, 1)]
    if not selected:
        print("No customers have all three measures needed for a recommendation.")
    for line, profile in selected:
        print(f"\nContact CSV line {line:,} ({describe(profile)}).")
        peers = nearest_customers(
            profile, [customer for customer in history if customer[0] != line],
            FEATURES, (RESPONSE,),
        )
        if not peers:
            print("  No similar customers with a recorded result are available.")
            continue
        accepted = sum(peer[RESPONSE] == 1 for _, peer in peers)
        print(f"  {accepted} of the {len(peers)} closest matches accepted the latest recorded offer.")
        print("  Closest individual examples")
        for peer_line, peer in peers[:3]:
            response = "accepted" if peer[RESPONSE] == 1 else "did not accept"
            print(f"    CSV line {peer_line:,} {response} ({describe(peer)}).")


if __name__ == "__main__":
    main()
