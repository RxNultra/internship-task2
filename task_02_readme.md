# Task 02: Data Cleaning & Feature Engineering

## Objective
Transform the raw Superstore sales dataset (`train.csv`, 9,800 records) into clean, structured, and analysis-ready datasets (`cleaned_orders.csv` and `preprocessed_features.csv`) using Python, Pandas, NumPy, and Scikit-learn.

---

## Project Files
- **`train.csv`** — Raw input dataset (9,800 rows, 18 columns).
- **`task2.py`** — Complete Python script covering data cleaning, feature engineering, descriptive statistics, encoding, scaling, and a Scikit-learn preprocessing pipeline.
- **`cleaned_orders.csv`** — Cleaned dataset with engineered features (9,799 rows, 25 columns).
- **`preprocessed_features.csv`** — Fully encoded and standardized feature dataset ready for modeling (9,799 rows, 38 columns).

---

## Preprocessing Steps & Rationale

1. **Duplicate Record Removal**
   - **Action:** Removed exact duplicate rows and duplicate `(Order ID, Product ID, Sales)` line items (1 duplicate removed, leaving 9,799 valid records).
   - **Why:** Duplicate line items inflate total sales and order counts, while deduplicating by `Order ID` alone would mistakenly delete valid multi-item orders.

2. **Data Type Conversion**
   - **Action:** Converted `Order Date` and `Ship Date` from `DD/MM/YYYY` strings to `datetime`, and ensured `Sales` and `Postal Code` are numeric.
   - **Why:** Proper `datetime` and numeric types are required for date arithmetic (delivery lead times), calendar extraction, and accurate statistical aggregations.

3. **Missing Value Handling**
   - **Action:** Imputed missing `Postal Code` values using the mode (most frequent postal code), stripped whitespace from categorical fields, and dropped rows with invalid dates or missing `Sales`.
   - **Why:** Using the mode preserves valid geographic records without distorting categorical distributions, while ensuring core date and revenue columns contain zero nulls.

4. **Outlier Detection & Handling**
   - **Action:** Capped extreme `Sales` values using the Interquartile Range (`IQR`) rule ($Q_1 - 1.5 \times \text{IQR}$ to $Q_3 + 1.5 \times \text{IQR}$).
   - **Why:** High-value outliers skew mean, standard deviation, and feature scaling; capping retains all 9,799 records while preventing extreme values from dominating downstream analysis.

5. **Feature Engineering (6 New Meaningful Features)**
   - **`shipping_days`:** Number of days between `Order Date` and `Ship Date` to measure fulfillment speed.
   - **`order_year`:** Extracted year from `Order Date` for yearly trend analysis.
   - **`order_month`:** Extracted month from `Order Date` to capture seasonality.
   - **`is_weekend_order`:** Binary indicator (`1` if Saturday/Sunday, else `0`) to analyze weekend purchasing behavior.
   - **`is_same_day_ship`:** Binary indicator (`1` if `shipping_days == 0`) to highlight express deliveries.
   - **`sales_vs_category_ratio`:** Ratio of an item's `Sales` relative to its `Category` average, normalizing order size across product categories.

6. **Categorical Encoding**
   - **Action:** Applied ordinal ranking to `Ship Mode` (`ship_mode_encoded`) and one-hot encoding (`pd.get_dummies`) to `Ship Mode`, `Segment`, `Region`, and `Category`.
   - **Why:** Machine learning models require numerical inputs; ordinal encoding captures shipping speed hierarchy while one-hot encoding avoids false ordering among nominal categories.

7. **Numerical Standardization**
   - **Action:** Standardized `Sales`, `shipping_days`, and `sales_vs_category_ratio` using `StandardScaler` ($\mu = 0, \sigma = 1$).
   - **Why:** Features measured on different scales can bias distance-based and gradient-based models; standardization puts them on a comparable scale.

8. **Before & After Descriptive Statistics**
   - **Action:** Computed count, missing count, mean, standard deviation, min, median (`50%`), and max before and after preprocessing.
   - **Why:** Verifies that missing values were eliminated, duplicates were removed, and extreme `Sales` outliers were controlled.

9. **Automated Preprocessing Pipeline (Bonus)**
   - **Action:** Built a reusable Scikit-learn `Pipeline` combining `FunctionTransformer` (feature engineering) and `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, and `OneHotEncoder`), producing a `(9799, 21)` transformed matrix.
   - **Why:** Encapsulates all transformations into a single reproducible workflow that prevents data leakage during model training and evaluation.

---

## How to Run
```bash
python task2.py
```