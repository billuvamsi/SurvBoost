"""Cohort characteristics for Table 1: n (%) per category, plus age and outcome summary.
Run:  python experiments/cohort_table.py [path/to/Dataset_with_encodings.csv]
Writes cohort_table.csv and prints LaTeX-ready rows for an n (%) column."""
import sys
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/Dataset_with_encodings.csv"
df = pd.read_csv(DATA)
n = len(df)

labels = {
    "Race": {0: "White", 1: "Black", 2: "Other"},
    "Sex": {0: "Male", 1: "Female"},
    "Marital status": {0: "Married", 1: "Single", 2: "Divorced", 3: "Widowed", 4: "Separated"},
    "Grade": {1: "Well differentiated", 2: "Moderately differentiated",
              3: "Poorly differentiated", 4: "Undifferentiated"},
    "T stage": {1: "T1", 2: "T2", 3: "T3", 4: "T4a", 5: "T4b"},
    "N stage": {0: "N0", 1: "N1", 2: "N2a", 3: "N2b", 4: "N2c", 5: "N3"},
    "M stage": {0: "M0", 1: "M1"},
    "Radiation": {0: "No", 1: "Yes"},
    "Surgery": {0: "No", 1: "Yes"},
}

age = df["Age"]
deaths = int(df["Vital status"].sum())
print(f"Patients: {n}")
print(f"Age, median (IQR): {age.median():.0f} ({age.quantile(.25):.0f}-{age.quantile(.75):.0f}); "
      f"range {age.min():.0f}-{age.max():.0f}")
print(f"Deaths: {deaths} ({deaths / n:.1%}); censored: {n - deaths} ({(n - deaths) / n:.1%})")
print(f"Follow-up (months), median: {df['Survival months'].median():.0f}; max: {df['Survival months'].max():.0f}")
print(f"Deaths within 24 months: {int(((df['Vital status'] == 1) & (df['Survival months'] <= 24)).sum())}")

rows = []
for col, mapping in labels.items():
    unexpected = sorted(set(df[col].unique()) - set(mapping))
    if unexpected:
        print(f"  WARNING: {col} has codes not in Table 1: {unexpected}")
    for code, name in mapping.items():
        k = int((df[col] == code).sum())
        rows.append((col, name, k, 100 * k / n))
table = pd.DataFrame(rows, columns=["Variable", "Category", "n", "percent"])
table.to_csv("cohort_table.csv", index=False)

print("\nVariable / category / n (%)")
for var, g in table.groupby("Variable", sort=False):
    print(var)
    for _, r in g.iterrows():
        print(f"   {r.Category:26s} {r.n:6d} ({r.percent:.1f}%)")

print("\nLaTeX cells for an n (%) column, in Table 1 order:")
for var, g in table.groupby("Variable", sort=False):
    print(f"% {var}: " + "; ".join(f"{r.Category} {r.n:,} ({r.percent:.1f}\\%)" for _, r in g.iterrows()))
