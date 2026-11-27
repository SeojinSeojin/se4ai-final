from lib import col, compare_shares, mean_where, read_csv, telco_sym_cols

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def _col(col_name): return col(header, rows, col_name)


def difference_leaving_or_not(header, rows):
    churn = _col('churn')
    target_cols = telco_sym_cols(header)
    churned = [i for i, c in enumerate(churn) if c == 'Yes']
    not_churned = [i for i, c in enumerate(churn) if c == 'No']
    res = compare_shares(header, rows, churned, not_churned, target_cols)
    print(f"\nDifference between churned and not churned customers, sorted by how much more common each trait is among those who left (top is most telling):")
    for r in res[:10]:
        print(f"{r[0]}_{r[1]}: Churned: {r[2]:.0%} /  Not churned: {r[3]:.0%}")


def faster_service_effect(header, rows):
    churn, internet_service = _col('churn'), _col("internetService")
    churn_int = [1 if c == 'Yes' else 0 for c in churn]
    churn_fiber = mean_where(
        churn_int,
        range(len(rows)),
        lambda i: internet_service[i] == 'Fiber_optic')
    churn_dsl = mean_where(
        churn_int,
        range(len(rows)),
        lambda i: internet_service[i] == 'DSL')
    print(
        f"faster service fiber_optic's churn rate was {churn_fiber:.2%} and slower service DSL's churn rate was {churn_dsl:.2%}")
    print(
        f"faster service's churn rate is {'higher' if churn_fiber>churn_dsl else 'lower'}.")


difference_leaving_or_not(header, rows)
faster_service_effect(header, rows)
