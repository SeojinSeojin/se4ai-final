"""Compare long-tenure customers and examine paperless billing within risk groups."""

from collections import Counter, defaultdict

from demo_marketing_01_remember import load_moot
from demo_marketing_05_blame import show_profile
from demo_telco_01_remember import DATA, tenure_group
from demo_telco_04_remember_guess import BILL, peer_group
from demo_telco_05_blame import ELECTRONIC, OUTCOME, PAYMENT

PAPERLESS = "paperlessBilling"


def tenure_profile(customers):
    print("What separates customers who left after several years from those who stayed longer?")
    measures = (
        ("contract", "On a month-to-month contract", "Month_to_month"),
        ("internetService", "Have fiber internet", "Fiber_optic"),
        ("techSupport", "Have tech support", "Yes"),
        ("onlineSecurity", "Have online security", "Yes"),
        (PAYMENT, "Pay by electronic check", ELECTRONIC),
    )
    profiles = defaultdict(list)
    for row in customers:
        if "tenure" in row:
            group = tenure_group(row["tenure"]), row[OUTCOME]
            profile = {field: row[field] == value for field, _, value in measures if field in row}
            if BILL in row:
                profile[BILL] = row[BILL]
            profiles[group].append(profile)

    left = profiles["25–48 months", "Yes"]
    stayed = profiles["49+ months", "No"]
    if not left or not stayed:
        print("Too few accounts in one of the tenure groups to compare.")
        return
    print(f"Comparing {len(left):,} customers who left after 25–48 months with "
          f"{len(stayed):,} who were still customers at 49 months or more, in that order.")
    show_profile(left, stayed, (
        *((field, label, True) for field, label, _ in measures),
        (BILL, "Median monthly bill in dollars", False),
    ))
    print("Month-to-month contracts stand out. For a small retention pilot, try outreach "
          "to month-to-month customers before they reach four years and track who stays. "
          "These groups differ in tenure, so the profile alone cannot explain why people left.")


def billing_comparison(customers):
    print("\nDoes paperless billing increase churn risk among high-risk demographics?")
    baseline = sum(row[OUTCOME] == "Yes" for row in customers) / len(customers)
    print(f"Overall churn was {baseline:.1%}. The two demographic groups below can overlap.")
    segments = (
        ("Senior citizens", lambda row: row.get("SeniorCitizen") == 1),
        ("Customers without a partner or dependents",
         lambda row: row.get("partner") == row.get("dependents") == "No"),
    )
    for label, includes in segments:
        groups = defaultdict(Counter)
        totals = Counter()
        for row in customers:
            if includes(row) and row.get(PAPERLESS) in ("Yes", "No"):
                billing_outcome = row[PAPERLESS], row[OUTCOME]
                totals[billing_outcome] += 1
                peers = (*peer_group(row), row.get(PAYMENT))
                if None not in peers:
                    groups[peers][billing_outcome] += 1

        print(f"\n{label}")
        for billing, name in (("Yes", "Paperless"), ("No", "Paper bills")):
            left = totals[billing, "Yes"]
            total = left + totals[billing, "No"]
            if total:
                print(f"- {name} — {left / total:.1%} churn ({left:,} of {total:,} left).")

        count = weight = paperless = paper = 0
        for group in groups.values():
            a, b = group["Yes", "Yes"], group["No", "Yes"]
            n, m = a + group["Yes", "No"], b + group["No", "No"]
            if n and m:
                count += n + m
                # Use the same mix of comparable groups for both billing rates.
                weight += n * m / (n + m)
                paperless += a * m / (n + m)
                paper += b * n / (n + m)
        if weight:
            print(f"- Among {count:,} comparable accounts, weighted churn was "
                  f"{paperless / weight:.1%} with paperless billing and {paper / weight:.1%} "
                  f"with paper bills ({100 * (paperless - paper) / weight:+.1f} percentage points).")
        else:
            print("- Too few comparable accounts to estimate a difference.")

    print("\nThe comparison uses accounts with the same contract type, tenure band, "
          "internet service and payment method, where both billing options were observed. "
          "This snapshot cannot tell us whether changing a customer's billing preference "
          "would change their chance of leaving.")


def main():
    customers = [row for _, row in load_moot(DATA) if row.get(OUTCOME) in ("Yes", "No")]
    tenure_profile(customers)
    if customers:
        billing_comparison(customers)


if __name__ == "__main__":
    main()
