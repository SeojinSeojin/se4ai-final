"""Replay sign-ups and check whether coupon decisions settle as history grows."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import CHANNELS, load_customers, purchases
from demo_marketing_02_guess import NEIGHBORS, RESPONSE, SIGNUP_FIELDS, similar_customers


TENURE = "CUSTOMER_DAYS+"
TARGETS = (RESPONSE, TENURE, *CHANNELS)
WARM_UP = 200
CHECK_EVERY = 100
CHECK_SIZE = 30


def outcomes(history):
    return (
        mean(row[RESPONSE] for row in history),
        mean(purchases(row) for row in history),
        mean(row[TENURE] for row in history),
    )


def coupon(customer, history, baseline):
    """Return the decision using only information available at sign-up."""
    neighbors = similar_customers(
        {name: customer[name] for name in SIGNUP_FIELDS},
        history, SIGNUP_FIELDS, TARGETS,
    )
    if len(neighbors) < NEIGHBORS:
        return "Skip coupon (too few comparable customers)"
    response, orders, tenure = outcomes(neighbors)
    typical_response, typical_orders, typical_tenure = baseline
    if response >= 1.5 * typical_response and orders >= typical_orders and tenure >= typical_tenure:
        return "Send coupon"
    return "Skip coupon"


def main():
    records = list(load_customers())
    Random(42).shuffle(records)
    checks, arrivals = records[:CHECK_SIZE], records[CHECK_SIZE:]
    history = [
        row for _, row in arrivals[:WARM_UP]
        if all(row[name] is not None for name in TARGETS)
    ]
    if len(history) < NEIGHBORS or len(arrivals) <= WARM_UP:
        print("Skip coupons for now. There is too little history to test the advice.")
        print("We need more sign-ups with recorded outcomes to check when advice settles.")
        return

    baseline = outcomes(history)
    print("Should I send this customer a discount coupon?")
    print("Send when similar customers responded at least 1.5 times as often as the")
    print("starting group, and matched or beat its average purchases and recorded tenure.")
    print("Recorded tenure is a stand-in for staying. Past responses estimate who may")
    print("respond, while extra sales caused by coupons remain unmeasured.")
    print("This replay uses a shuffled file and assumes earlier customers' outcomes")
    print("are available before the next decision. CSV line numbers identify customers.")
    print(f"The first {WARM_UP} records supply starting history.")

    previous = None
    unchanged = 0
    approved = 0
    last_count = len(arrivals) - WARM_UP
    for seen, (line, customer) in enumerate(arrivals[WARM_UP:], start=1):
        decision = coupon(customer, history, baseline)
        print(f"Sign-up {seen:,} (CSV line {line:,}) — {decision}")
        approved += decision == "Send coupon"
        if all(customer[name] is not None for name in TARGETS):
            history.append(customer)
        if seen % CHECK_EVERY == 0 or seen == last_count:
            current = [coupon(row, history, baseline) == "Send coupon" for _, row in checks]
            unchanged = unchanged + 1 if current == previous else 0
            previous = current
            if unchanged == 0:
                settled_at = seen

    print(f"Recommended coupons for {approved:,} of {last_count:,} replayed sign-ups.")
    print("\nWhen has the advice settled?")
    print(f"We checked the same {len(checks)} profiles every {CHECK_EVERY} sign-ups")
    print("and at the end. We looked for three consecutive checks with identical decisions.")
    if unchanged >= 2:
        print(f"Advice matched the final decisions from sign-up {settled_at:,} onward.")
        print(f"It stayed the same for {unchanged + 1} checks through sign-up {last_count:,}.")
    else:
        print(f"After {last_count:,} sign-ups, the final decisions had matched for only")
        print(f"{unchanged + 1} consecutive checks. Keep collecting outcomes and checking.")


if __name__ == "__main__":
    main()
