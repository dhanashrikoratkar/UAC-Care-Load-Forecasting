
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from forecasting_engine import generate_forecast, TARGETS

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="UAC Forecasting Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Predictive Forecasting of Care Load & Placement Demand")

st.caption(
    "Time-Series Forecasting | Predictive Analytics | Decision Support"
)

# Load project data
@st.cache_data
def load_data():

    df = pd.read_csv(
        BASE_DIR / "cleaned_hhs_data.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    comparison = pd.read_csv(
        BASE_DIR / "multi_step_model_comparison.csv"
    )

    best = pd.read_csv(
        BASE_DIR / "best_forecasting_models.csv"
    )

    one_step = pd.read_csv(
        BASE_DIR / "one_step_model_comparison.csv"
    )

    return df, comparison, best, one_step


df, comparison, best, one_step = load_data()

# Sidebar
st.sidebar.title("Forecast Controls")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Care Load Forecast",
        "Placement Demand Forecast",
        "Discharge Demand Forecast",
        "Model Comparison",
        "Data Quality"
    ]
)

horizon = st.sidebar.selectbox(
    "Forecast Horizon (Observations)",
    [1, 7, 14, 30],
    index=1
)

model_choice = st.sidebar.selectbox(
    "Forecasting Model",
    [
        "Automatic",
        "ARIMA (1,1,1)",
        "Moving Average",
        "Rolling Persistence"
    ]
)

st.sidebar.caption(
    "Forecast horizons represent recorded observations, "
    "not calendar days."
)

# Overview page
if page == "Overview":

    st.header("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Recorded Observations",
        len(df)
    )

    c2.metric(
        "Latest Care Load",
        f"{df[TARGETS['Care']].iloc[-1]:,.0f}"
    )

    c3.metric(
        "Latest Transfers",
        f"{df[TARGETS['Placement']].iloc[-1]:,.0f}"
    )

    c4.metric(
        "Latest Discharges",
        f"{df[TARGETS['Discharge']].iloc[-1]:,.0f}"
    )

    st.write(
        "Historical period:",
        df["Date"].min().date(),
        "to",
        df["Date"].max().date()
    )

    for target, column in TARGETS.items():

        fig = px.line(
            df,
            x="Date",
            y=column,
            title=column
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Recommended Forecasting Models")

    st.dataframe(
        best.round(2),
        width="stretch",
        hide_index=True
    )

# Forecasting pages
elif page in [
    "Care Load Forecast",
    "Placement Demand Forecast",
    "Discharge Demand Forecast"
]:

    page_targets = {
        "Care Load Forecast": "Care",
        "Placement Demand Forecast": "Placement",
        "Discharge Demand Forecast": "Discharge"
    }

    target = page_targets[page]

    st.header(page)

    if target == "Placement":
        st.caption(
            "CBP transfers are used as a proxy "
            "for placement demand."
        )

    with st.spinner("Generating forecast..."):

        forecast, selected_model = generate_forecast(
            target,
            horizon,
            model_choice
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Latest Recorded Value",
        f"{df[TARGETS[target]].iloc[-1]:,.0f}"
    )

    c2.metric(
        "Next Observation Forecast",
        f"{forecast['Predicted'].iloc[0]:,.2f}"
    )

    c3.metric(
        "Selected Model",
        selected_model
    )

    # Historical chart
    st.subheader("Historical Trend")

    fig = px.line(
        df,
        x="Date",
        y=TARGETS[target]
    )

    st.plotly_chart(fig, width="stretch")

    # Future forecast chart
    st.subheader("Future Forecast")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=forecast["Forecast Step"],
        y=forecast["Predicted"],
        mode="lines+markers",
        name="Forecast",
        line=dict(color="#2563EB", width=3)
    ))

    valid = forecast.dropna(
        subset=["Lower Bound", "Upper Bound"]
    )

    # Display only validated uncertainty bounds
    for i, (_, row) in enumerate(valid.iterrows()):

        fig.add_trace(go.Scatter(
            x=[row["Forecast Step"]] * 2,
            y=[
                row["Lower Bound"],
                row["Upper Bound"]
            ],
            mode="lines+markers",
            name="Estimated 95% Prediction Interval",
            showlegend=(i == 0),
            line=dict(color="#94A3B8", width=4)
        ))

    fig.update_layout(
        xaxis_title="Future Observation",
        yaxis_title="Predicted Count",
        hovermode="x unified"
    )

    st.plotly_chart(fig, width="stretch")

    st.caption(
        "Prediction intervals are based on historical "
        "forecast errors and are not independently calibrated. "
        "Bounds are available only at validated horizons."
    )

    st.subheader("Forecast Results")

    st.dataframe(
        forecast,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Forecast CSV",
        forecast.to_csv(index=False),
        file_name=f"{target}_forecast.csv",
        mime="text/csv"
    )

# Model comparison page
elif page == "Model Comparison":

    st.header("Model Performance & Evaluation")

    target = st.selectbox(
        "Select Forecasting Target",
        list(TARGETS.keys())
    )

    selected = comparison[
        (comparison["Target"] == target)
        & (comparison["Horizon"] == horizon)
    ].sort_values("MAE")

    st.metric(
        "Best Performing Model",
        selected.iloc[0]["Model"]
    )

    c1, c2 = st.columns(2)

    with c1:

        fig = px.bar(
            selected,
            x="Model",
            y="MAE",
            color="Model",
            title="MAE Comparison",
            text_auto=".2f"
        )

        st.plotly_chart(fig, width="stretch")

    with c2:

        fig = px.bar(
            selected,
            x="Model",
            y="RMSE",
            color="Model",
            title="RMSE Comparison",
            text_auto=".2f"
        )

        st.plotly_chart(fig, width="stretch")

    st.dataframe(
        selected.round(2),
        width="stretch",
        hide_index=True
    )

    trend = comparison[
        comparison["Target"] == target
    ].sort_values("Horizon")

    fig = px.line(
        trend,
        x="Horizon",
        y="MAE",
        color="Model",
        markers=True,
        title="Forecast Error Across Horizons"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("One-Step Model Comparison")

    st.dataframe(
        one_step[
            one_step["Target"] == target
        ].round(2),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Random Forest was evaluated for one-step forecasting. "
        "Model selection uses historical walk-forward validation, "
        "not an independent final test."
    )

# Data quality page
elif page == "Data Quality":

    st.header("Data Quality Assessment")

    all_dates = pd.date_range(
        df["Date"].min(),
        df["Date"].max(),
        freq="D"
    )

    missing_dates = all_dates.difference(df["Date"])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Expected Calendar Days", len(all_dates))
    c2.metric("Recorded Observations", len(df))
    c3.metric("Missing Dates", len(missing_dates))
    c4.metric("Duplicate Dates", df["Date"].duplicated().sum())

    quality = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        quality,
        width="stretch",
        hide_index=True
    )

    missing_weekdays = (
        missing_dates.day_name()
        .value_counts()
        .rename_axis("Weekday")
        .reset_index(name="Missing Dates")
    )

    fig = px.bar(
        missing_weekdays,
        x="Weekday",
        y="Missing Dates",
        color="Weekday",
        title="Missing Reporting Dates by Weekday"
    )

    st.plotly_chart(fig, width="stretch")

    st.info(
        "Missing calendar dates are not treated as zero counts. "
        "Forecasting is performed using recorded observations."
    )

st.sidebar.divider()

st.sidebar.caption(
    "UAC/HHS Predictive Analytics Project"
)
