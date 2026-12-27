# Predicting Delivery Times with Feature Engineering

Workora Data Science Internship — **Task 3 of 7**\
Built with **Python, pandas, Matplotlib, and scikit-learn** by **Ritesh Kumar Singh** (B.Tech CSE - Data Science, Technocrats Institute of Technology, Bhopal).

---

## 📌 Overview

This project predicts **food delivery times (in minutes)** across 2,000 simulated orders. Instead of jumping straight into complex models, it follows a structured, honest machine learning workflow:

1. Explore the data to spot real patterns and missing values.
2. Engineer meaningful, **leak-free** features.
3. Build a simple baseline to set a minimum bar.
4. Compare **Linear Regression** and **Random Forest** inside a single `scikit-learn` pipeline using **5-fold cross-validation**.

---

## 🔍 Key Insights from EDA

* **Distance:** Delivery time increases steadily with distance (strong positive correlation of **0.708**), making it the primary driver.
* **Weather:** **Heavy rain** averages **36.56 minutes** (median 35.0)—about **7.1 minutes slower** than **Clear** weather (**29.45 minutes**).
* **Hour of Day:** Deliveries peak during the dinner rush at **19:00 (35.79 min average)** compared to the mid-afternoon low at **15:00 (27.89 min average)**.

---

## 🛠️ Feature Engineering (No Data Leakage)

Four new features were created strictly from information available **before** delivery starts (never touching `delivery_minutes`):

| Feature | What It Captures | Why It Helps |
| :--- | :--- | :--- |
| `hour` | Hour of day (8–23) extracted from `order_time` | Captures lunch and dinner demand spikes. |
| `rush_hour` | Binary flag for peak hours (12–13, 19–21) | Flags busy periods when kitchens and riders face queues. |
| `weekend` | Binary flag for Saturday & Sunday | Separates weekend leisure traffic from weekday patterns. |
| `dist_x_traffic` | `distance_km × traffic_level` | Shows that an extra km takes much longer in heavy traffic than on an open road. |

---

## ⚙️ Pipeline & Modeling

To prevent data leakage during preprocessing, all steps are wrapped inside a `scikit-learn` `ColumnTransformer` + `make_pipeline`:

* **Numerical features:** `SimpleImputer(strategy='median')`
* **Categorical features (`zone`, `weather`, `vehicle`):** `SimpleImputer(strategy='constant', fill_value='unknown')` → `OneHotEncoder(handle_unknown='ignore')`
* **Split:** 80% training (1,600 rows) / 20% test (400 rows), `random_state=42`.

---

## 📊 Results (Mean Absolute Error in Minutes)

| Model | 5-Fold CV MAE | CV Spread (SD) | Test MAE |
| :--- | :---: | :---: | :---: |
| Baseline (always predict train mean: 30.76 min) | — | — | **8.56 min** |
| **Linear Regression** | **4.73 min** | **0.10 min** | **4.80 min** |
| Random Forest (`n_estimators=200`) | 5.18 min | 0.18 min | 5.17 min |

---

## 🏆 Final Choice: Linear Regression

I chose **Linear Regression** because it:

* Beats the **baseline** by **3.76 minutes** on the test set.
* Outperforms **Random Forest** by **0.37 minutes** (lower CV and test error).
* Is faster to train, lighter to deploy, and fully **interpretable**—each coefficient clearly shows how many minutes distance, rain, or rush hour adds.

---

## 📁 Repository Files

* `Task_3_Delivery_Time_Prediction_Ritesh.ipynb` — Complete notebook with EDA plots, feature engineering, pipeline, model comparison, and verification checks.
* `ds_delivery_times_v1.csv` — Dataset containing 2,000 simulated delivery orders.

---

## 🚀 How to Run

1. Keep `Task_3_Delivery_Time_Prediction_Ritesh.ipynb` and `ds_delivery_times_v1.csv` in the same folder (or upload both to Google Colab).
2. Click **Runtime → Run all** (Colab) or **Kernel → Restart & Run All** (Jupyter).
3. Confirm the final **Check your work** cell prints `OK` for `Features`, `Leakage`, `Baseline`, and `Models`.