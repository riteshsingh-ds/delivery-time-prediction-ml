# Predicting Delivery Times with Feature Engineering

Workora Data Science Internship — **Task 3 of 7**  
Built with **Python, pandas, Matplotlib, and scikit-learn** by **Ritesh Kumar Singh** (B.Tech CSE - Data Science, Technocrats Institute of Technology, Bhopal).

## Overview
Predicts food delivery times (in minutes) across 2,000 orders using leak-free feature engineering (`hour`, `rush_hour`, `weekend`, `dist_x_traffic`), a `ColumnTransformer` preprocessing pipeline (median/constant imputation + one-hot encoding), and 5-fold cross-validation.

## Results (Mean Absolute Error in Minutes)
| Model | 5-Fold CV MAE | CV Spread (SD) | Test MAE |
| :--- | :---: | :---: | :---: |
| Baseline (training mean = 30.76 min) | — | — | **8.56 min** |
| **Linear Regression** | **4.73 min** | **0.10 min** | **4.80 min** |
| Random Forest (`n_estimators=200`) | 5.18 min | 0.18 min | 5.17 min |

## Why Linear Regression?
Linear Regression outperforms both the baseline (by **3.76 min**) and Random Forest (by **0.37 min**) on the held-out test set, while being faster, lighter, and easy to interpret.

## Files
- `Task_3_Delivery_Time_Prediction_Ritesh.ipynb` — Complete notebook with EDA plots, features, pipeline, model comparison, and check cell.
- `ds_delivery_times_v1.csv` — Dataset (2,000 orders).
