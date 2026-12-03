# Predictive Forecasting of Care Load & Placement Demand

## Live Dashboard

[Launch Interactive Streamlit Dashboard](https://uac-care-load-forecasting-gdbx7nwwo6grfcpe2tnmst.streamlit.app/)

## Project Overview

This project uses time-series forecasting, machine learning, and predictive analytics to analyze historical UAC/HHS data and forecast care load, placement demand, and discharge demand.

The project includes an interactive Streamlit dashboard that provides historical trends, automated model selection, multi-step forecasting, model performance comparisons, and data quality insights.

## Project Objectives

- Analyze historical care load and demand patterns.
- Identify trends in transfers and discharges.
- Develop and compare forecasting models.
- Evaluate models using walk-forward validation.
- Automatically select suitable forecasting models.
- Develop an interactive decision-support dashboard.
- Deploy the application on Streamlit Community Cloud.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Statsmodels
- Plotly
- Streamlit
- Google Colab
- GitHub

## Dataset Overview

| Attribute | Details |
|---|---|
| Original Records | 1,170 |
| Cleaned Records | 720 |
| Start Date | 12 January 2023 |
| End Date | 21 December 2025 |
| Missing Calendar Dates | 355 |
| Forecasting Targets | 3 |
| Forecast Horizons | 1, 7, 14, 30 observations |

### Forecasting Targets

- Children in HHS Care
- Children transferred out of CBP custody (placement demand proxy)
- Children discharged from HHS Care

## Project Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis
4. Data Quality Assessment
5. Feature Engineering
6. Forecasting Model Development
7. Walk-Forward Validation
8. Model Performance Evaluation
9. Automatic Model Selection
10. Prediction Interval Estimation
11. Dashboard Development
12. Cloud Deployment

## Feature Engineering

- Lag features
- Rolling averages
- Rolling standard deviations
- Month and year features
- Day-of-week features
- Reporting interval features

## Forecasting Models

- Linear Regression
- Rolling Persistence
- Moving Average
- Random Forest Regressor
- ARIMA (1,1,1)

## Model Evaluation

Models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Chronological train-validation split
- Multi-step walk-forward validation

### Best One-Step Validation Results

| Target | Best Model | MAE | RMSE |
|---|---|---:|---:|
| Care Load | ARIMA | 9.83 | 13.39 |
| Placement Demand | Moving Average | 3.41 | 4.63 |
| Discharge Demand | Moving Average | 4.26 | 5.69 |

## Key Findings

- ARIMA achieved the lowest care load MAE across all evaluated forecast horizons.
- Moving Average achieved the lowest placement demand MAE.
- Discharge demand model performance varied across forecast horizons.
- Random Forest did not outperform the strongest statistical forecasting models.
- Automatic model selection identifies the best model based on historical validation performance.

## Interactive Dashboard Features

- Executive overview with key metrics
- Historical trend visualization
- Care load forecasting
- Placement demand forecasting
- Discharge demand forecasting
- Automatic and manual model selection
- Multiple forecast horizons
- Historical error-based prediction intervals
- Model performance comparison
- Data quality analysis
- Downloadable forecast results

## Dashboard Screenshots

### 1. Executive Overview

![Executive Overview](screenshots/overview.png)

### 2. Care Load Forecast

![Care Load Forecast](screenshots/care_forecast.png)

### 3. Placement Demand Forecast

![Placement Demand Forecast](screenshots/placement_forecast.png)

### 4. Discharge Demand Forecast

![Discharge Demand Forecast](screenshots/discharge_forecast.png)

### 5. Model Comparison

![Model Comparison](screenshots/model_comparison.png)

### 6. Data Quality

![Data Quality](screenshots/data_quality.png)

## Project Structure

    UAC-Care-Load-Forecasting/
    ├── screenshots/
    ├── app.py
    ├── forecasting_engine.py
    ├── requirements.txt
    ├── cleaned_hhs_data.csv
    ├── best_forecasting_models.csv
    ├── best_model_uncertainty.csv
    ├── forecast_uncertainty.csv
    ├── multi_step_model_comparison.csv
    ├── one_step_model_comparison.csv
    ├── walk_forward_validation_results.csv
    ├── Project Notebook (.ipynb)
    └── README.md

## Installation and Execution

Install the required libraries:

    python -m pip install -r requirements.txt

Run the Streamlit application:

    python -m streamlit run app.py

## Business Applications

- Exploratory resource planning
- Care capacity assessment
- Staffing demand analysis
- Transfer and discharge monitoring
- Historical trend analysis
- Data-driven decision support

## Limitations

- Missing reporting dates create irregular observation intervals.
- Forecast horizons represent observations rather than calendar days.
- Transfer counts are used as a proxy for placement demand.
- Prediction intervals do not guarantee future coverage.
- Model selection and performance reporting use the same validation period.
- The application uses a static historical dataset.

## Future Scope

- Automated data updates
- Independent model validation
- Additional forecasting algorithms
- External factor integration
- Improved uncertainty estimation
- Automated model retraining

## Skills Demonstrated

- Data Cleaning and Preprocessing
- Exploratory Data Analysis
- Feature Engineering
- Machine Learning
- Time-Series Forecasting
- Statistical Analysis
- Model Evaluation
- Data Visualization
- Dashboard Development
- Cloud Deployment

## Conclusion

This project demonstrates an end-to-end predictive analytics workflow, from raw data preprocessing and forecasting model development to interactive dashboard deployment.

The application provides an accessible platform for exploring historical patterns, comparing forecasting models, and generating future estimates.

## Disclaimer

This project is developed for educational and portfolio purposes. Forecasts are estimates based on historical data and should not be used as the sole basis for decisions affecting children or care services.
