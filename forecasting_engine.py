
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA

BASE_DIR = Path(__file__).resolve().parent

TARGETS = {
    "Care": "Children in HHS Care",
    "Placement": "Children transferred out of CBP custody",
    "Discharge": "Children discharged from HHS Care"
}

HORIZONS = [1, 7, 14, 30]


def generate_forecast(target, horizon, model="Automatic"):

    if target not in TARGETS:
        raise ValueError("Invalid forecasting target")

    if horizon not in HORIZONS:
        raise ValueError("Invalid forecast horizon")

    df = pd.read_csv(
        BASE_DIR / "cleaned_hhs_data.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    best_models = pd.read_csv(
        BASE_DIR / "best_forecasting_models.csv"
    )

    uncertainty = pd.read_csv(
        BASE_DIR / "forecast_uncertainty.csv"
    )

    values = df[TARGETS[target]].to_numpy(dtype=float)

    # Automatic model selection
    if model == "Automatic":

        selected = best_models[
            (best_models["Target"] == target)
            & (best_models["Horizon"] == horizon)
        ]

        model = selected.iloc[0]["Model"]

    # ARIMA forecasting
    if model == "ARIMA (1,1,1)":

        fitted = ARIMA(
            values,
            order=(1, 1, 1)
        ).fit()

        predictions = fitted.forecast(steps=horizon)

    # Recursive Moving Average
    elif model == "Moving Average":

        history = list(values)
        predictions = []

        for _ in range(horizon):

            prediction = np.mean(history[-7:])
            predictions.append(prediction)
            history.append(prediction)

    # Persistence forecasting
    elif model == "Rolling Persistence":

        predictions = np.repeat(values[-1], horizon)

    else:
        raise ValueError("Unsupported model")

    predictions = np.maximum(
        0, np.asarray(predictions)
    )

    forecast_df = pd.DataFrame({
        "Forecast Step": range(1, horizon + 1),
        "Predicted": predictions,
        "Lower Bound": np.nan,
        "Upper Bound": np.nan
    })

    # Historical error-based prediction intervals
    for i in range(horizon):

        step = i + 1

        errors = uncertainty[
            (uncertainty["Target"] == target)
            & (uncertainty["Model"] == model)
            & (uncertainty["Horizon"] == step)
        ]

        if not errors.empty:

            lower = errors.iloc[0]["Lower_Offset"]
            upper = errors.iloc[0]["Upper_Offset"]

            forecast_df.loc[i, "Lower Bound"] = max(
                0, predictions[i] + lower
            )

            forecast_df.loc[i, "Upper Bound"] = max(
                0, predictions[i] + upper
            )

    forecast_df["Model"] = model

    return forecast_df.round(2), model
