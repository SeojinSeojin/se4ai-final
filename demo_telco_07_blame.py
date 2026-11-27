from lib import (col, make_group, mean_where, percentile, read_csv,
                 telco_service_cols)

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def _col(col_name): return col(header, rows, col_name)


def monthly_costs_services_churn(header, rows):
    churn, monthly_charges = _col('churn'), _col('MonthlyCharges-')
    churn_int = [1 if c == 'Yes' else 0 for c in churn]
    c = telco_service_cols()
    service_groups = make_group(header, rows, c, len(c))
    res = []
    for g, x in service_groups.items():
        if len(x) < 30:
            continue
        mid = percentile([monthly_charges[i] for i in x], 0.5)
        less = mean_where(churn_int, x, lambda i: monthly_charges[i] < mid)
        more = mean_where(churn_int, x, lambda i: monthly_charges[i] >= mid)
        res.append((g, mid, less, more, more - less))
    res.sort(key=lambda x: x[4])
    print("lower payers churned more:")
    for x in res[:10]:
        print(
            f"customers paying less than mid(${x[1]:.2f} per month)'s churn rate {x[2]:.2%}, paying more's churn rate {x[3]:.2%}")

    more_churn_groups = sum(i[4] > 0 for i in res)
    print(f"{more_churn_groups} out of {len(res)} groups have more churned rate with higher payers")


def streaming_or_bill_increase(header, rows):
    itn_srv, stv, smv = _col('internetService'), _col(
        'streamingTV'), _col('streamingMovies')
    churn, mc = _col('churn'), _col('MonthlyCharges-')
    churn_int = [1 if c == 'Yes' else 0 for c in churn]
    itn_customers = [i for i in range(len(rows)) if itn_srv[i] != 'No']
    itn_mc = [mc[i] for i in itn_customers]

    def is_stm(i): return stv[i] == 'Yes' or smv[i] == 'Yes'
    stm_churn = mean_where(churn_int, itn_customers, is_stm)
    not_stm_churn = mean_where(
        churn_int,
        itn_customers,
        lambda i: not is_stm(i))
    print(
        f"churn rate of streaming customers: {stm_churn:.2%}, non-streaming customers {not_stm_churn:.2%}")

    mc_boundaries = [
        min(itn_mc), percentile(
            itn_mc, 0.25), percentile(
            itn_mc, 0.5), percentile(
                itn_mc, 0.75), max(itn_mc) + 1]
    res = []
    for i in range(len(mc_boundaries) - 1):
        low, high = mc_boundaries[i], mc_boundaries[i + 1]
        target = [i for i in itn_customers if mc[i] >= low and mc[i] < high]
        stm_churn = mean_where(churn_int, target, is_stm)
        not_stm_churn = mean_where(churn_int, target, lambda i: not is_stm(i))
        res.append((low, high, stm_churn, not_stm_churn))
    print(f"{len([i for i in res if i[2]>i[3]])} out of {len(res)} had higher churn rate with streaming services")
    for r in res:
        print(f"{r[0]}~{r[1]}: streaming service churn rate {r[2]:.2%} / non streaming service churn rate {r[3]:.2%}")


monthly_costs_services_churn(header, rows)
streaming_or_bill_increase(header, rows)
