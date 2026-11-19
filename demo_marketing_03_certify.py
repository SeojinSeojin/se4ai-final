"""Check two customer segment claims against the marketing data."""

from random import Random
from statistics import mean, quantiles

from demo_marketing_01_remember import CHANNELS, read_customers
from demo_marketing_02_guess import RESPONSE


TRIALS = 4999


def compare(rows, segment, metric):
    """Return group summaries and a two-sided randomization p-value."""
    inside, outside = [], []
    for row in rows:
        group, value = segment(row), metric(row)
        if group is not None and value is not None:
            (inside if group else outside).append(value)
    if not inside or not outside:
        return None

    values = inside + outside
    total = sum(values)
    size = min(len(inside), len(outside))
    expected = total * size / len(values)
    observed = abs(sum(inside if len(inside) == size else outside) - expected)
    rng = Random(42)
    as_extreme = sum(
        abs(sum(rng.sample(values, size)) - expected) >= observed - 1e-9
        for _ in range(TRIALS)
    )
    return mean(inside), mean(outside), len(inside), len(outside), (as_extreme + 1) / (TRIALS + 1)


def show(label, result, format_value, cutoff):
    if result is None:
        print(f"  {label}: too few usable records for a comparison.")
        return False

    first, second, n_first, n_second, p = result
    finding = "clear difference" if p <= cutoff else "no clear difference"
    print(f"  {label}: {first:{format_value}} vs {second:{format_value}} "
          f"({n_first:,} vs {n_second:,} customers, {finding}).")
    return p <= cutoff


def main():
    rows = [row for _, row in read_customers()]
    print("1. Do households with teenagers shop differently?")
    print("  Comparing customers with at least one teen at home to those with none.")

    def has_teen(row):
        count = row["TEENHOME"]
        return None if count is None else count > 0

    measures = (
        ("Average total spend", "MNTTOTAL", ",.0f"),
        *((f"Average {label} purchases", column, ".1f")
          for label, column in zip(("online", "catalog", "in-store"), CHANNELS)),
    )
    differences = [
        show(label, compare(rows, has_teen, lambda row: row[column]), fmt, 0.05 / len(measures))
        for label, column, fmt in measures
    ]
    if any(differences):
        print("  Yes. The averages above show where their shopping differs.")
    else:
        print("  The records give no clear evidence of a difference in these shopping measures.")

    print("\n2. Do big wine buyers respond more often?")
    spending = [row["MNTWINES"] for row in rows if row["MNTWINES"] is not None]
    if len(spending) < 2:
        print("  Too few wine spending records to set a cutoff.")
        return
    cutoff = quantiles(spending, n=4, method="inclusive")[-1]
    print(f"  Comparing customers who spent {cutoff:,.2f} or more on wine "
          "(the top quarter, including ties) to everyone below that cutoff.")

    def big_wine_buyer(row):
        spend = row["MNTWINES"]
        return None if spend is None else spend >= cutoff

    def response(row):
        value = row[RESPONSE]
        return value if value in (0, 1) else None

    result = compare(rows, big_wine_buyer, response)
    if show("Recorded campaign response rate", result, ".1%", 0.05):
        first, second, *_ = result
        answer = "Yes, they responded more often" if first > second else "No, they responded less often"
        print(f"  {answer}. The gap was {abs(first - second) * 100:.1f} percentage points.")
        if first > second:
            print("  Big wine buyers are a promising group for a small test of the next offer.")
    elif result is not None:
        print("  The records give no clear evidence that big wine buyers respond more often.")

    print("\nDifferences are judged against random group assignments at the 5% level, "
          "with an adjustment for the four shopping comparisons.")
    print("These are patterns in past records. A new campaign test can measure how well they carry forward.")


if __name__ == "__main__":
    main()
