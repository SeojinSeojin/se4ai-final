"""Compare three outreach lists at the same contact budget."""

from sklearn.model_selection import train_test_split

from demo_marketing_01_remember import load_customers
from demo_marketing_04_flow import MAIL_SHARE, RESPONSE
from demo_marketing_07_choose import FIELDS, learn_from_few_responses, score


def report_comparison(question, baseline_name, baseline, model_contacts):
    baseline_yes = int(baseline[RESPONSE].sum())
    model_yes = int(model_contacts[RESPONSE].sum())
    difference = model_yes - baseline_yes
    verdict = (
        f"The model found {abs(difference)} {'more' if difference > 0 else 'fewer'} responders."
        if difference else "Both lists found the same number of responders."
    )
    print(f"\n{question}")
    for name, contacts in [(baseline_name, baseline), ("Response model", model_contacts)]:
        yes = int(contacts[RESPONSE].sum())
        print(f"  {name}: {yes} of {len(contacts)} said yes "
              f"({yes / len(contacts):.1%}).")
    print(f"  {verdict}")


def main():
    customers = load_customers()
    customers = customers.loc[customers[RESPONSE].isin([0, 1])]
    history, check = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers[RESPONSE]
    )

    fields = [*FIELDS, "ACCEPTEDCMPOVERALL"]
    model, looked_up = learn_from_few_responses(history[fields], history[RESPONSE])
    slots = max(1, int(len(check) * MAIL_SHARE))

    model_contacts = check.loc[score(model, check[fields]).nlargest(slots).index]
    richest = check.nlargest(slots, "INCOME")
    # Percentile ranks put spending and past yes counts on the same scale.
    current_score = check[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]].rank(
        pct=True, na_option="bottom"
    ).mean(axis=1)
    current_contacts = check.loc[current_score.nlargest(slots).index]

    print(f"We used {len(looked_up)} historical yes/no answers to build the model. "
          f"Each list gets {slots} contacts from the same {len(check)} other customers. "
          "We counted who said yes to the last recorded offer.")
    report_comparison("Would we do better than contacting the richest customers?",
                      "Highest recorded income", richest, model_contacts)
    report_comparison("Would we find more responders than with our current rule?",
                      "Spending and past yeses", current_contacts, model_contacts)
    print("\nFor the current rule, we gave equal weight to where each customer ranked "
          "on total spending and number of past offers accepted.")
    if current_contacts[RESPONSE].sum() >= model_contacts[RESPONSE].sum():
        print("Keep the current rule for response targeting based on this check.")
    else:
        print("Use the model for response targeting based on this check.")
    print("This check measures past offer acceptance. Future buying and retention "
          "would need to be measured after outreach.")


if __name__ == "__main__":
    main()
