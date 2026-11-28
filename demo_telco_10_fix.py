from lib import col, make_group, mean, mean_where, read_csv, telco_sym_cols

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def _col(col_name): return col(header, rows, col_name)


def mtm_event_affect(header, rows):
    churn, contract, tenure, ts = _col('churn'), _col(
        'contract'), _col('tenure'), _col('techSupport')
    churn_int = [1 if c == 'Yes' else 0 for c in churn]

    x = [
        i for i in range(
            len(rows)) if contract[i] == 'Month_to_month' and int(
            tenure[i]) <= 12]
    res = dict()
    for t in set(ts):
        churn_rate = mean_where(churn_int, x, lambda i: ts[i] == t)
        res[t] = churn_rate
    for t, cr in res.items():
        print(
            f"techSupport={t} customers in their first year: {cr:.2%} churn rate")
    print(
        f"No tech support and Yes tech support's difference: {res['No']-res['Yes']:.2%}")
    print("Based on customers who already have tech support. The real effect of giving it free may be smaller.")


def contract_churn_gap(header, rows):
    churn, contract = _col('churn'), _col('contract')
    churn_int = [1 if c == 'Yes' else 0 for c in churn]
    targets = [c for c in telco_sym_cols(header) if c != 'contract']
    groups = make_group(header, rows, targets, 1)

    res = []
    for h, g in groups.items():
        monthly = [i for i in g if contract[i] == 'Month_to_month']
        yearly = [i for i in g if contract[i] == 'One_year']
        if len(monthly) < 30 or len(yearly) < 30:
            continue
        monthly_churn = mean([churn_int[i] for i in monthly])
        yearly_churn = mean([churn_int[i] for i in yearly])
        res.append(
            (h,
             monthly_churn,
             yearly_churn,
             monthly_churn -
             yearly_churn))
    res.sort(key=lambda x: x[3], reverse=True)

    print("top 5 monthly contract churn and one year contract churn has high gap")
    for r in res[:5]:
        print(f"{r[0]} - Monthly:{r[1]:.2%}, One-Year:{r[2]:.2%}, Drop:{r[3]:.2%}")
    print("Existing one-year customers chose that contract themselves. Customers moved by a discount may not stay as well.")


mtm_event_affect(header, rows)
contract_churn_gap(header, rows)
