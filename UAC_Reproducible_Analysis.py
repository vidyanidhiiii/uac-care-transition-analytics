"""
Reproducible descriptive analysis for the UAC care-transition project.
Input: HHS_Unaccompanied_Alien_Children_Program.csv
Outputs: cleaned dataset, audit/statistics workbook, and PNG charts.

Important:
- The input contains irregularly spaced reporting dates.
- Missing calendar dates are not filled with zero.
- Stocks and flows are kept conceptually separate.
- Ratios are descriptive comparisons, not cohort success rates.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

INPUT = Path("HHS_Unaccompanied_Alien_Children_Program.csv")
OUT = Path("UAC_Analysis_Output")
OUT.mkdir(exist_ok=True)

raw = pd.read_csv(INPUT)
df = raw.drop_duplicates().copy()
df.columns = df.columns.str.strip()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

numeric_cols = [c for c in df.columns if c != "Date"]
for col in numeric_cols:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce"
    )

# Fail visibly if the source has changed unexpectedly.
expected = [
    "Children apprehended and placed in CBP custody*",
    "Children in CBP custody",
    "Children transferred out of CBP custody",
    "Children in HHS Care",
    "Children discharged from HHS Care",
]
if numeric_cols != expected:
    raise ValueError(f"Unexpected numeric columns: {numeric_cols}")
if df[numeric_cols].isna().any().any():
    raise ValueError("Missing numeric values remain after cleaning; investigate before proceeding.")

app, cbp, transfers, hhs, discharges = expected
df["Days_Since_Previous_Observation"] = df["Date"].diff().dt.days
df["CBP_Stock_Change"] = df[cbp].diff()
df["HHS_Stock_Change"] = df[hhs].diff()
df["Combined_Stock"] = df[cbp] + df[hhs]
df["Combined_Stock_Change"] = df["Combined_Stock"].diff()
df["Year"] = df["Date"].dt.year
df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)
df["Month"] = df["Date"].dt.to_period("M").astype(str)
df["Weekday"] = df["Date"].dt.day_name()
df["Reporting_Gap_Flag"] = df["Days_Since_Previous_Observation"].fillna(1).gt(1)

# Diagnostic stock-flow residuals only; flow timing convention is not documented.
df["CBP_Residual_Diagnostic"] = df["CBP_Stock_Change"] - (df[app] - df[transfers])
df["HHS_Residual_Diagnostic"] = df["HHS_Stock_Change"] - (df[transfers] - df[discharges])

desc = df[numeric_cols].describe().T
desc["median"] = df[numeric_cols].median()
desc["q1"] = df[numeric_cols].quantile(.25)
desc["q3"] = df[numeric_cols].quantile(.75)
desc["IQR"] = desc["q3"] - desc["q1"]
desc["CV_pct"] = df[numeric_cols].std() / df[numeric_cols].mean() * 100
desc["skew"] = df[numeric_cols].skew()
desc["excess_kurtosis"] = df[numeric_cols].kurtosis()

annual = df.groupby("Year").agg(
    observations=("Date", "size"),
    apprehensions_total=(app, "sum"),
    transfers_total=(transfers, "sum"),
    discharges_total=(discharges, "sum"),
    mean_apprehensions=(app, "mean"),
    mean_transfers=(transfers, "mean"),
    mean_discharges=(discharges, "mean"),
    mean_cbp_stock=(cbp, "mean"),
    mean_hhs_stock=(hhs, "mean"),
)
monthly = df.groupby("Month").agg(
    observations=("Date", "size"),
    apprehensions_sum=(app, "sum"),
    transfers_sum=(transfers, "sum"),
    discharges_sum=(discharges, "sum"),
    mean_cbp_stock=(cbp, "mean"),
    mean_hhs_stock=(hhs, "mean"),
)

audit = pd.DataFrame({
    "Audit item": [
        "Initial rows", "Completely blank rows", "Valid observations",
        "Calendar days in date span", "Dates without observations",
        "Duplicate valid dates", "Negative numeric values", "Zero numeric values",
        "Saturday observations", "Friday observations", "Maximum gap in days"
    ],
    "Result": [
        len(raw), int(raw.isna().all(axis=1).sum()), len(df),
        (df.Date.max() - df.Date.min()).days + 1,
        (df.Date.max() - df.Date.min()).days + 1 - len(df),
        int(df.Date.duplicated().sum()), int((df[numeric_cols] < 0).sum().sum()),
        int((df[numeric_cols] == 0).sum().sum()),
        int((df.Date.dt.dayofweek == 5).sum()),
        int((df.Date.dt.dayofweek == 4).sum()),
        int(df["Days_Since_Previous_Observation"].max())
    ]
})

# Ratios are deliberately labelled descriptive.
aggregate_ratios = pd.DataFrame([
    ["Transfers / apprehensions (%)", df[trans].sum() / df[app].sum() * 100],
    ["Discharges / transfers (%)", df[discharges].sum() / df[trans].sum() * 100],
    ["Discharges / apprehensions (%)", df[discharges].sum() / df[app].sum() * 100],
], columns=["Metric", "Value"])

# Save cleaned data and tables.
df.to_csv(OUT / "UAC_cleaned_analysis.csv", index=False)
with pd.ExcelWriter(OUT / "UAC_analysis_tables.xlsx", engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
    audit.to_excel(writer, sheet_name="Audit", index=False)
    desc.to_excel(writer, sheet_name="Descriptive_Stats")
    annual.to_excel(writer, sheet_name="Annual_Summary")
    monthly.to_excel(writer, sheet_name="Monthly_Summary")
    aggregate_ratios.to_excel(writer, sheet_name="Descriptive_Ratios", index=False)

# Charts: actual calendar dates retained; gaps are not filled.
plt.rcParams["font.family"] = "DejaVu Sans"
def line_chart(filename, title, ylabel, series):
    fig, ax = plt.subplots(figsize=(11, 5))
    for values, label in series:
        ax.plot(df["Date"], values, label=label, linewidth=1.3)
    ax.set_title(title)
    ax.set_xlabel("Reporting date")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=180)
    plt.close(fig)

line_chart("HHS_care.png", "Children in HHS Care", "Children", [(df[hhs], "HHS care stock")])
rolling = df[hhs].rolling(7, min_periods=1).mean()
line_chart("HHS_care_7_observation_mean.png", "HHS Care and Seven-Observation Moving Average",
           "Children", [(df[hhs], "Observed HHS care"), (rolling, "7-observation mean")])
line_chart("Apprehensions_vs_Discharges.png", "Apprehensions and HHS Discharges",
           "Recorded events", [(df[app], "Apprehensions"), (df[discharges], "HHS discharges")])
line_chart("CBP_custody.png", "Children in CBP Custody", "Children", [(df[cbp], "CBP custody stock")])
line_chart("Transfers_vs_Discharges.png", "CBP Transfers and HHS Discharges",
           "Recorded events", [(df[transfers], "Transfers"), (df[discharges], "Discharges")])

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df[transfers], df[hhs], alpha=.4)
ax.set_title(f"Transfers and HHS Care (Pearson r={df[transfers].corr(df[hhs]):.3f})")
ax.set_xlabel("Transfers out of CBP custody")
ax.set_ylabel("Children in HHS care")
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(OUT / "Transfers_HHS_scatter.png", dpi=180)
plt.close(fig)

print("Analysis completed.")
print("Valid observations:", len(df))
print("Date range:", df.Date.min().date(), "to", df.Date.max().date())
print("Flow totals:", df[[app, transfers, discharges]].sum().to_dict())
print("Latest stocks:", {cbp: int(df[cbp].iloc[-1]), hhs: int(df[hhs].iloc[-1])})
print("Pearson correlation, transfers vs HHS care:", round(df[transfers].corr(df[hhs]), 4))
print("Reminder: descriptive ratios are not cohort conversion or success rates.")
