import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="UAC Care Transition Analytics", page_icon="📊", layout="wide")

st.title("Care Transition Efficiency & Placement Outcome Analytics")
st.subheader("UAC Pipeline Monitoring Dashboard")
st.caption("CBP custody → HHS care → HHS discharge / intended placement stage")

st.info(
    "Interpretation note: this dashboard summarizes aggregate observations. "
    "Apprehensions, transfers and discharges are flow measures; CBP custody and HHS care "
    "are point-in-time stock measures. Period-level ratios are not cohort conversion rates, "
    "waiting-time measures, or verified sponsor-placement success rates. The source data "
    "do not independently verify that every HHS discharge represents sponsor reunification."
)

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file is not None:
        frame = pd.read_csv(uploaded_file)
    else:
        candidates = [
            APP_DIR / "uac_dashboard.csv",
            APP_DIR / "Dataset" / "uac_dashboard.csv",
            APP_DIR.parent / "Dataset" / "uac_dashboard.csv",
            APP_DIR / "uac_data_cleaned.csv",
            APP_DIR.parent / "Dataset" / "uac_data_cleaned.csv",
        ]
        frame = None
        for candidate in candidates:
            if candidate.exists():
                frame = pd.read_csv(candidate)
                break
        if frame is None:
            return None

    frame.columns = frame.columns.str.strip()
    # Normalize the first field name if the original asterisk version is present.
    rename = {
        "Children apprehended and placed in CBP custody*":
        "Children apprehended and placed in CBP custody"
    }
    frame = frame.rename(columns=rename)

    required = [
        "Date",
        "Children apprehended and placed in CBP custody",
        "Children in CBP custody",
        "Children transferred out of CBP custody",
        "Children in HHS Care",
        "Children discharged from HHS Care",
    ]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        st.error("The CSV is missing required columns: " + ", ".join(missing))
        st.stop()

    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).copy()
    numeric = required[1:]
    for col in numeric:
        frame[col] = pd.to_numeric(
            frame[col].astype(str).str.replace(",", "", regex=False).str.strip(),
            errors="coerce"
        )
    frame = frame.dropna(subset=numeric)
    frame = frame.drop_duplicates().sort_values("Date").reset_index(drop=True)
    return frame

uploaded = st.sidebar.file_uploader("Upload dashboard CSV (optional)", type=["csv"])
df = load_data(uploaded)

if df is None:
    st.warning(
        "Place uac_dashboard.csv in the same folder as app.py, or upload it using the sidebar."
    )
    st.stop()

APP = "Children apprehended and placed in CBP custody"
CBP = "Children in CBP custody"
TRANSFER = "Children transferred out of CBP custody"
HHS = "Children in HHS Care"
DISCHARGE = "Children discharged from HHS Care"

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()
selected = st.sidebar.date_input(
    "Reporting date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(selected, tuple) and len(selected) == 2:
    start_date, end_date = selected
else:
    start_date, end_date = min_date, max_date

view = df[(df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)].copy()
if view.empty:
    st.warning("No observations fall within the selected date range.")
    st.stop()

view["Days since previous observation"] = view["Date"].diff().dt.days
view["Combined CBP + HHS stock"] = view[CBP] + view[HHS]
view["Combined stock change"] = view["Combined CBP + HHS stock"].diff()
view["HHS 7-observation mean"] = view[HHS].rolling(7, min_periods=1).mean()

observed_days = (view["Date"].max() - view["Date"].min()).days + 1
coverage_pct = len(view) / observed_days * 100 if observed_days else 100
aggregate_transfer_ratio = (
    view[TRANSFER].sum() / view[APP].sum() * 100 if view[APP].sum() else np.nan
)
aggregate_discharge_transfer_ratio = (
    view[DISCHARGE].sum() / view[TRANSFER].sum() * 100 if view[TRANSFER].sum() else np.nan
)
aggregate_discharge_app_ratio = (
    view[DISCHARGE].sum() / view[APP].sum() * 100 if view[APP].sum() else np.nan
)

st.caption(
    f"Selected period: {view.Date.min():%d %b %Y} to {view.Date.max():%d %b %Y} | "
    f"{len(view):,} observed records | {observed_days:,} calendar days | "
    f"{coverage_pct:.1f}% observed-date coverage"
)

# Executive overview
st.header("1. Executive overview")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Observed apprehensions", f"{view[APP].sum():,.0f}")
k2.metric("Observed CBP transfers", f"{view[TRANSFER].sum():,.0f}")
k3.metric("Observed HHS discharges", f"{view[DISCHARGE].sum():,.0f}")
k4.metric("Latest CBP custody", f"{view[CBP].iloc[-1]:,.0f}")
k5.metric("Latest HHS care", f"{view[HHS].iloc[-1]:,.0f}")

r1, r2, r3 = st.columns(3)
r1.metric("Transfers / apprehensions", f"{aggregate_transfer_ratio:.1f}%" if pd.notna(aggregate_transfer_ratio) else "N/A")
r2.metric("Discharges / transfers", f"{aggregate_discharge_transfer_ratio:.1f}%" if pd.notna(aggregate_discharge_transfer_ratio) else "N/A")
r3.metric("Discharges / apprehensions", f"{aggregate_discharge_app_ratio:.1f}%" if pd.notna(aggregate_discharge_app_ratio) else "N/A")
st.caption(
    "Ratios above are aggregate flow comparisons for the selected period. "
    "They may exceed 100% because flows can relate to different cohorts and time windows."
)

# Data coverage
st.header("2. Data coverage and quality")
gaps = df["Date"].sort_values().diff().dt.days.dropna()
gap_counts = gaps.value_counts().sort_index()
full_span = (df["Date"].max() - df["Date"].min()).days + 1
overall_missing_dates = full_span - len(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Valid observations", f"{len(df):,}")
c2.metric("Calendar dates without records", f"{overall_missing_dates:,}")
c3.metric("Largest gap (days)", f"{int(gaps.max())}")
c4.metric("Selected period coverage", f"{coverage_pct:.1f}%")
with st.expander("View reporting interval distribution"):
    st.dataframe(
        gap_counts.rename_axis("Days between records").reset_index(name="Intervals"),
        use_container_width=True
    )
    st.write("Reporting is irregular. Missing dates are not filled with zero.")
    weekday_counts = df["Date"].dt.day_name().value_counts().reindex(
        ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"],
        fill_value=0
    )
    st.dataframe(weekday_counts.rename("Observations").to_frame(), use_container_width=True)

# Pipeline stocks
st.header("3. Custody and care stocks")
a, b = st.columns(2)
with a:
    fig = px.line(view, x="Date", y=CBP, title="Children in CBP custody")
    st.plotly_chart(fig, use_container_width=True)
with b:
    fig = px.line(view, x="Date", y=HHS, title="Children in HHS care")
    st.plotly_chart(fig, use_container_width=True)
st.caption("These are point-in-time stock counts, not cumulative event totals.")

# Flows
st.header("4. Recorded pipeline flows")
a, b = st.columns(2)
with a:
    fig = px.line(view, x="Date", y=[APP, TRANSFER], title="Apprehensions and CBP transfers")
    st.plotly_chart(fig, use_container_width=True)
with b:
    fig = px.line(view, x="Date", y=[TRANSFER, DISCHARGE], title="CBP transfers and HHS discharges")
    st.plotly_chart(fig, use_container_width=True)
st.caption("Flow counts may represent different children and reporting windows; the dataset has no cohort linkage.")

# Descriptive ratios
st.header("5. Descriptive ratio analysis")
ratio_df = pd.DataFrame({
    "Ratio": ["Transfers / apprehensions", "Discharges / transfers", "Discharges / apprehensions"],
    "Value (%)": [aggregate_transfer_ratio, aggregate_discharge_transfer_ratio, aggregate_discharge_app_ratio]
})
st.dataframe(ratio_df, use_container_width=True, hide_index=True)
st.warning(
    "Do not interpret these ratios as same-child conversion rates, sponsor placement rates, "
    "or measured operational efficiency. Stock-to-flow ratios are also descriptive only and "
    "do not measure processing speed or waiting time."
)

# Monthly summary with observation coverage
st.header("6. Monthly observed values")
monthly = view.assign(Month=view["Date"].dt.to_period("M").astype(str)).groupby("Month").agg(
    Observations=("Date", "size"),
    Apprehensions=(APP, "sum"),
    Transfers=(TRANSFER, "sum"),
    Discharges=(DISCHARGE, "sum"),
    Mean_HHS_Stock=(HHS, "mean"),
).reset_index()
fig = px.bar(monthly, x="Month", y="Discharges", hover_data=["Observations"],
             title="Sum of HHS discharge values on observed dates")
st.plotly_chart(fig, use_container_width=True)
st.caption("Monthly sums depend on the number and timing of observed dates; they are not confirmed complete monthly totals.")
st.dataframe(monthly, use_container_width=True, hide_index=True)

# 2025 regime shift
st.header("7. Annual comparison and 2025 change")
annual = df.assign(Year=df["Date"].dt.year).groupby("Year").agg(
    Observations=("Date", "size"),
    Apprehensions=(APP, "sum"),
    Transfers=(TRANSFER, "sum"),
    Discharges=(DISCHARGE, "sum"),
    Mean_Apprehensions=(APP, "mean"),
    Mean_Transfers=(TRANSFER, "mean"),
    Mean_Discharges=(DISCHARGE, "mean"),
    Mean_CBP_Stock=(CBP, "mean"),
    Mean_HHS_Stock=(HHS, "mean"),
).reset_index()
st.dataframe(annual, use_container_width=True, hide_index=True)
if 2024 in annual["Year"].values and 2025 in annual["Year"].values:
    y24 = annual.loc[annual.Year == 2024].iloc[0]
    y25 = annual.loc[annual.Year == 2025].iloc[0]
    st.warning(
        f"2025 shows a substantial descriptive reduction versus 2024: mean apprehensions per "
        f"observation {y24.Mean_Apprehensions:.1f} → {y25.Mean_Apprehensions:.1f}; "
        f"mean transfers {y24.Mean_Transfers:.1f} → {y25.Mean_Transfers:.1f}; "
        f"mean discharges {y24.Mean_Discharges:.1f} → {y25.Mean_Discharges:.1f}. "
        "This is not proof of improved efficiency. Verify source definitions, reporting coverage, "
        "and operational context before attributing the change."
    )

# Correlation
st.header("8. Relationship between transfers and HHS care")
corr = view[TRANSFER].corr(view[HHS])
fig = px.scatter(view, x=TRANSFER, y=HHS,
                 title=f"Transfers vs HHS care (Pearson r = {corr:.3f})")
st.plotly_chart(fig, use_container_width=True)
st.caption("Contemporaneous association between a flow and a stock; not causal evidence or an efficiency measure.")

# Interpretation / limitations
st.header("9. Interpretation and limitations")
st.markdown("""
- The dataset is aggregate and contains no case identifiers or cohort linkage.
- The exact reporting-period convention for flow variables is not documented.
- The original asterisk footnote attached to the apprehension field was not supplied.
- HHS discharge is not independently verified as sponsor reunification.
- No individual waiting time, sponsor-placement success rate, or causal impact can be calculated.
- Stock-flow reconciliation requires the source's flow timing convention; the dashboard does not force the accounting equations to balance.
""")

# Download selected records
st.header("10. Download selected data")
csv_bytes = view.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download selected-period CSV",
    data=csv_bytes,
    file_name="uac_selected_period.csv",
    mime="text/csv"
)
