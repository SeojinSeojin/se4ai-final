"""Explain a staffing estimate and show precedents for a rejection."""

from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from demo_marketing_01_remember import load_customers
from demo_nasa93_02_guess import size_model
from demo_nasa93_04_flow import TARGETS, review


def explain_effort(history, size):
    sizes = history[["Kloc"]].to_numpy()
    model = size_model().fit(sizes, history["Effort"])
    band = history.loc[model.apply(sizes) == model.apply([[size]])[0]]
    low, high = band["Kloc"].agg(["min", "max"])
    print(f"  Planned code size drives the staffing estimate. The proposal falls into")
    print(f"  a size group with {len(band)} past projects spanning {low:g} to {high:g} thousand lines.")
    print(f"  Those projects used {band['Effort'].median():,.1f} staff-months at the median,")
    print(f"  versus {history['Effort'].median():,.1f} across the full history used here.")


def show_precedents(history, size, staff_limit, defect_limit):
    neighbors = NearestNeighbors(n_neighbors=5).fit(history[["Kloc"]].to_numpy())
    positions = neighbors.kneighbors([[size]], return_distance=False)[0]
    similar = history.iloc[positions]
    print("  These five completed projects were closest in code size, the input")
    print("  used by the staffing and defect estimates. Their outcomes were:")
    display = similar[["Kloc", *TARGETS]].rename(columns={
        "Kloc": "Thousand lines", "Effort": "Staff-months", "Defects": "Recorded defects",
    })
    print(display.rename_axis("CSV line").to_string())
    print(f"  {(similar['Effort'] > staff_limit).sum()} of 5 would have exceeded this proposal's staffing budget.")
    print(f"  {(similar['Defects'] > defect_limit).sum()} of 5 recorded more defects than its QA capacity.")
    print("  CSV line numbers count the header as line 1.")


def main():
    projects = load_customers("nasa93dem.csv").dropna(subset=["Kloc", *TARGETS])
    history, examples = train_test_split(projects, test_size=0.2, random_state=42)
    example = (examples["Kloc"] - 100).abs().idxmin()
    size = examples.at[example, "Kloc"]
    staff_limit, defect_limit = 300, 2500
    print(f"Using the size from CSV line {example} as an example proposal, with illustrative limits.")
    print("That project and the other reserved examples are excluded from the estimates and comparisons.")
    print("\nWHY IS THE STAFFING ESTIMATE HIGH?")
    explain_effort(history, size)
    print("\nSHOULD WE REJECT IT, AND WHAT HAPPENED TO SIMILAR PROJECTS?")
    print("  Reject if either estimate still exceeds its limit after subtracting its")
    print("  typical error, measured on past projects held out during testing.")
    if review(history, size, staff_limit, defect_limit) == "Reject":
        show_precedents(history, size, staff_limit, defect_limit)


if __name__ == "__main__":
    main()
