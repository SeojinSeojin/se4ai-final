"""Summarize customer priorities and shopping habits for Sam."""

from pathlib import Path

import ezr


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))
               if not name.endswith("X")}

    channels = {
        "Store-first shoppers": "NUMSTOREPURCHASES+",
        "Online-first shoppers": "NUMWEBPURCHASES+",
        "Catalog-first shoppers": "NUMCATALOGPURCHASES+",
    }
    plans = {
        "Occasional shoppers": "Save paid outreach for a small win-back test.",
        "Store-first shoppers": "Test a redeem-in-store offer.",
        "Online-first shoppers": "Lead with digital offers to save postage.",
        "Catalog-first shoppers": "Test a targeted catalog mailing.",
        "Mixed-channel shoppers": "Test a coupon shoppers can redeem in any channel.",
        "Unknown shopping habits": "Check purchase records before spending on outreach.",
    }
    groups = {name: [] for name in plans}
    eligible = []

    for number, row in enumerate(source, start=1):
        purchases = {name: row[columns[column]] for name, column in channels.items()}
        days, complaint, response, recency = (
            row[columns[name]]
            for name in ("CUSTOMER_DAYS+", "COMPLAIN-", "RESPONSE+", "RECENCY")
        )
        if "?" in purchases.values():
            group = "Unknown shopping habits"
        else:
            total = sum(purchases.values())
            if total <= 4:
                group = "Occasional shoppers"
            else:
                leaders = [name for name, count in purchases.items()
                           if count == max(purchases.values())]
                group = leaders[0] if len(leaders) == 1 else "Mixed-channel shoppers"
            if complaint == 0 and days != "?":
                eligible.append([number, days, total, response])

        groups[group].append((response, recency))

    print("Who are our best customers?")
    print("Among customers with no recorded complaints, give equal weight to")
    print("time as a customer and total store, web and catalog purchases.")
    print("Deal purchases may overlap those channels. Past campaign response breaks ties.")
    print("Customer numbers are data row numbers starting at 1 after the header.")
    table = ezr.Tbl([["RowX", "CustomerDays+", "Purchases+", "ResponseX"], *eligible])
    ranked = sorted(table.rows,
                    key=lambda row: (ezr.ydist(table, row), row[3] != 1, row[0]))
    print(f"\nTop {min(10, len(ranked))} of {len(ranked):,} eligible customers")
    print(f"{'Customer row':>12}  {'Years':>5}  {'Purchases':>9}  Last campaign response")
    for number, days, total, response in ranked[:10]:
        label = {0: "No", 1: "Yes"}.get(response, "Unknown")
        print(f"{number:>12}  {days / 365.25:>5.1f}  {total:>9}  {label}")

    responders = [str(row[0]) for row in ranked if row[3] == 1][:5]
    if responders:
        print("\nFor a small paid outreach test, start with these highest-ranked")
        print("customers who also responded to the last campaign.")
        print("Customer rows " + ", ".join(responders))

    print("\nWhat types of customers do we have?")
    print("Up to four purchases counts as occasional. Everyone else with")
    print("purchase records is grouped by their busiest channel. Ties go into mixed-channel.")
    for name, members in groups.items():
        if not members:
            continue
        responses = [response for response, _ in members if response != "?"]
        recencies = [recency for _, recency in members if recency != "?"]
        rate = f"{sum(responses) / len(responses):.0%}" if responses else "unknown"
        recency = f"{sum(recencies) / len(recencies):.0f} days" if recencies else "unknown"
        print(f"\n{name} ({len(members):,} customers)")
        print(f"  Last campaign response rate {rate}. Average time since last purchase {recency}.")
        print(f"  {plans[name]}")


if __name__ == "__main__":
    main()
