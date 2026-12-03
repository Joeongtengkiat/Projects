# SC3021 – Predicting Urban Heat Stress from Climate Data

**Problem statement:** How can we use climate data to predict heat stress?

Group project for SC3021 (FDAC Team 11): Kaewchaijaroenkit Chayapol, Lau Jun Lit Boris, Joe Ong Teng Kiat.

## Overview
An end-to-end pipeline that predicts daily heat stress for 10 major cities (Cape Town, Casablanca, Delhi, Johannesburg, Lagos, London, Mexico City, New York, Paris, Tokyo).

1. Three public datasets are cleaned and merged on city + date into one daily table: **40,180 rows**, 2014–2024.
2. A **LightGBM regressor** predicts the daily maximum **UTCI** (Universal Thermal Climate Index, °C).
3. The predicted UTCI is mapped to the standard Copernicus heat-stress scale: No stress, Moderate, Strong, Very strong, Extreme.

The intended stakeholders are governments and the UN, who can use city-level heat-stress forecasts to plan cooling, pollution control and early-warning measures.

## Data
| Dataset | Used for |
|---|---|
| [Global weather, 10 cities, 2014–2024 (Kaggle)](https://www.kaggle.com/datasets/dhrubangtalukdar/10-years-climate-data-for-100-cities-worldwide) | Temperature, humidity, rainfall, wind |
| [CAMS global reanalysis EAC4 (Copernicus)](https://ads.atmosphere.copernicus.eu/datasets/cams-global-reanalysis-eac4) | Daily PM2.5 |
| Copernicus Thermal Trace | Daily max / min UTCI: the target |

Mumbai and Nairobi were dropped because they had no (or incomplete) UTCI data.

## Feature engineering
- Per-city IQR outlier **flags** (outliers kept, not dropped, because extreme days are the signal)
- `log1p` transform for zero-inflated, right-skewed rainfall
- Date split into year, month and day of year
- Geography: latitude, longitude, elevation, continent, Köppen climate zone
- Physiological features: Heat Index (Rothfusz/Steadman) and Apparent Temperature (Steadman 1994)

## Model
- LightGBM regressor, 19 features, early stopping
- Time-aware split: train on 2014–2022, test on 2023 (UTCI data runs to the end of 2023)

## Results (test set, 3,650 city-days)
| Metric | Value |
|---|---|
| R² | **0.927** |
| MAE | 2.02 °C |
| RMSE | 2.90 °C |
| Heat-stress category accuracy | **85.0%** |

- Every misclassification lands in an **adjacent** category. The model never predicts "No stress" on a "Strong" or worse day.
- Most important features: day of year, wind speed, apparent temperature, PM2.5 and humidity. Air quality ranked in the top 5.

![Actual vs predicted UTCI](figures/actual_vs_predicted.png)
![Confusion matrix](figures/confusion_matrix.png)
![Feature importance](figures/feature_importance.png)

## Limitations and next steps
- Only 72 "Extreme" days in the data, so that class can't be predicted reliably. More extreme-event data or oversampling could help.
- Trained on 10 cities. Predictions for very different climates should be validated before use.
- Solar radiation, a direct UTCI input, isn't in the dataset yet.
- A live weather API would allow automatic daily forecasts.

## Running it
Open `heat_stress_prediction.ipynb` in Google Colab. The source datasets load from public Google Drive links. The notebook also saves intermediate CSVs to Google Drive, so mount your own Drive or change those paths.
