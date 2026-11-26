from lib import col, compare_shares, mean_where, read_csv, telco_sym_cols

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def _col(col_name): return col(header, rows, col_name)


def difference_leaving_or_not(header, rows):
    churn, tenure = _col('churn'), _col('tenure')
    target_cols = telco_sym_cols(header)
    churned = [
        i for i,
        c in enumerate(churn) if c == 'Yes' and int(
            tenure[i]) >= 24]
    not_churned = [
        i for i,
        c in enumerate(churn) if c == 'No' and int(
            tenure[i]) >= 24]
    res = compare_shares(header, rows, churned, not_churned, target_cols)
    print(f"\nDifference between long-term (24 months or more) churned and not churned customers, sorted by how much more common each trait is among those who left:")
    for r in res[:10]:
        print(f"{r[0]}_{r[1]}: Churned: {r[2]:.0%} /  Not churned: {r[3]:.0%}")


def paperless_billing_effect(header, rows):
    churn, paperless = _col('churn'), _col('paperlessBilling')
    senior, partner, dependents = _col(
        'SeniorCitizen'), _col('partner'), _col('dependents')

    def is_hr(
        i): return senior[i] == 1 and partner[i] == 'No' and dependents[i] == 'No'
    hr = [i for i in range(len(rows)) if is_hr(i)]
    not_hr = [i for i in range(len(rows)) if not is_hr(i)]
    churn_int = [1 if c == 'Yes' else 0 for c in churn]

    pc = mean_where(churn_int, hr, lambda i: paperless[i] == 'Yes')
    not_pc = mean_where(churn_int, hr, lambda i: paperless[i] == 'No')
    not_hr_pc = mean_where(churn_int, not_hr, lambda i: paperless[i] == 'Yes')
    not_hr_not_pc = mean_where(
        churn_int, not_hr, lambda i: paperless[i] == 'No')
    print(
        f"Among high-risk demographics (SeniorCitizen=1, Partner=No, Dependents=No):\nchurn rate for paperless billing: {pc:.2%}, for non-paperless billing: {not_pc:.2%}")
    print(
        f"Among not high-risk demographics:\nchurn rate for paperless billing: {not_hr_pc:.2%}, for non-paperless billing: {not_hr_not_pc:.2%}")

    if pc - not_pc > not_hr_pc - not_hr_not_pc:
        print(
            "Paperless billing has a greater effect on churn among high-risk demographics.")
    else:
        print("Paperless billing does not have a greater effect on churn among high-risk demographics.")


difference_leaving_or_not(header, rows)
paperless_billing_effect(header, rows)
