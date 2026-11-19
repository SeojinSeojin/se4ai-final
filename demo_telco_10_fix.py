"""Compare observed churn for customers similar on selected account details."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
MIN_PEERS = 10

INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}
TENURE = ("1–3 months", "4–6 months", "7–12 months", "13–24 months",
          "25–48 months", "49+ months")


@dataclass
class Comparison:
    eligible: int = 0
    covered: int = 0
    churned: int = 0
    peers: int = 0
    expected: float = 0.0

    @property
    def gap(self):
        return (self.churned - self.expected) / self.covered

    def describe(self):
        return (f"{self.churned / self.covered:.1%} observed vs "
                f"{self.expected / self.covered:.1%} among comparable customers "
                f"({self.gap * 100:+.1f} percentage points of reduction, "
                f"{self.covered:,}/{self.eligible:,} eligible customers covered, "
                f"{self.peers:,} peers)")


def compare(accounts, current, alternative, key, segment):
    """Weight peer churn rates by the current customers' mix within each segment."""
    current_counts = defaultdict(Counter)
    peer_counts = defaultdict(Counter)
    for account in accounts:
        if current(account):
            current_counts[segment(account), key(account)][account["churn"]] += 1
        if alternative(account):
            peer_counts[key(account)][account["churn"]] += 1

    results = defaultdict(Comparison)
    for (group, profile), counts in current_counts.items():
        result = results[group]
        size = sum(counts.values())
        result.eligible += size
        peers = peer_counts[profile]
        peer_size = sum(peers.values())
        if peer_size >= MIN_PEERS:
            result.covered += size
            result.churned += counts["Yes"]
            result.peers += peer_size
            result.expected += size * peers["Yes"] / peer_size
    return results


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    fields = ("tenure", "internetService", "contract", "techSupport", "churn")
    columns = {field: table.names.index(field) for field in fields}
    accounts = []
    for row in table.rows:
        account = {field: row[index] for field, index in columns.items()}
        months = account["tenure"]
        if (not isinstance(months, int) or months < 1
                or account["churn"] not in ("Yes", "No")
                or account["internetService"] not in INTERNET
                or account["contract"] == "?" or account["techSupport"] == "?"):
            continue
        account["band"] = sum(months > end for end in (3, 6, 12, 24, 48))
        accounts.append(account)

    def first_year_internet(account):
        return (account["contract"] == MONTHLY and account["tenure"] <= 12
                and account["internetService"] != "No")

    def profile(account):
        return account["internetService"], account["band"]

    support = compare(
        accounts,
        lambda a: first_year_internet(a) and a["techSupport"] == "No",
        lambda a: first_year_internet(a) and a["techSupport"] == "Yes",
        profile,
        lambda a: "first year",
    ).get("first year")
    print("1. Free tech support for first-year, month-to-month customers")
    print("   Eligible customers have internet service and do not already have tech support.")
    if support and support.covered:
        print(f"   {support.describe()}.")
        if support.gap > 0:
            print(f"   That's about {support.gap * 100:.0f} fewer churners per 100 "
                  "eligible customers in the historical comparison.")
    else:
        print("   There are too few comparable customers to estimate a gap.")

    contracts = compare(
        accounts,
        lambda a: a["contract"] == MONTHLY,
        lambda a: a["contract"] == "One_year",
        lambda a: (*profile(a), a["techSupport"]),
        profile,
    )
    print("\n2. Discount to switch to a one-year contract")
    print("   Largest historical churn gaps by internet service and time as a customer.")
    ranked = sorted(
        ((group, result) for group, result in contracts.items()
         if result.covered >= 50 and result.covered >= 0.5 * result.eligible
         and result.gap > 0),
        key=lambda item: item[1].gap,
        reverse=True,
    )
    for (internet, band), result in ranked[:5]:
        print(f"   {INTERNET[internet]}, {TENURE[band]}: {result.describe()}.")
    if not ranked:
        print("   No segment met the coverage requirements and showed lower peer churn.")

    print("\nHow to read these numbers")
    print("   Comparisons use the same internet service and tenure band. The contract")
    print("   comparison also matches on existing tech support. Each comparison needs")
    print("   at least 10 peers per matched group. Ranked segments cover at least 50")
    print("   eligible customers and at least half of their eligible segment.")
    print("   The gaps describe customers' existing choices. The actual effect of a free")
    print("   add-on or discount, and how many people would accept it, are unknown.")
    print("   For a small pilot, randomly assign eligible customers to receive the offer")
    print("   or keep their usual terms, then compare churn over the same period.")


if __name__ == "__main__":
    main()
