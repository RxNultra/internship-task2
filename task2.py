import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def generate_raw_orders(n_rows: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    categories = ["Electronics", "Groceries", "Apparel", "Home & Kitchen", "Beauty"]
    regions = ["North", "South", "East", "West"]
    payment_methods = ["Card", "Cash on Delivery", "Wallet", "Bank Transfer"]
    customer_tiers = ["Bronze", "Silver", "Gold", "Platinum"]

    order_dates = pd.date_range("2025-01-01", "2026-06-30", periods=n_rows)
    shuffled_dates = order_dates.to_numpy().copy()
    rng.shuffle(shuffled_dates)
    order_dates = pd.DatetimeIndex(shuffled_dates)

    ship_delays = rng.integers(0, 10, size=n_rows)
    ship_dates = order_dates + pd.to_timedelta(ship_delays, unit="D")

    base_prices = rng.lognormal(mean=3.5, sigma=0.8, size=n_rows).round(2)
    quantities = rng.integers(1, 8, size=n_rows)
    discounts = rng.choice(
        [0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
        size=n_rows,
        p=[0.35, 0.2, 0.2, 0.12, 0.08, 0.05],
    )
    shipping_cost = rng.choice(
        [0.0, 150.0, 250.0, 400.0],
        size=n_rows,
        p=[0.3, 0.35, 0.25, 0.1],
    )

    df = pd.DataFrame({
        "order_id": [f"ORD-{10000 + i}" for i in range(n_rows)],
        "customer_id": [f"CUST-{rng.integers(100, 600)}" for _ in range(n_rows)],
        "order_date": order_dates.strftime("%Y-%m-%d"),
        "ship_date": ship_dates.strftime("%Y/%m/%d"),
        "category": rng.choice(categories, size=n_rows),
        "region": rng.choice(regions, size=n_rows),
        "payment_method": rng.choice(payment_methods, size=n_rows),
        "customer_tier": rng.choice(customer_tiers, size=n_rows),
        "unit_price": [f"${p:.2f}" if i % 7 == 0 else str(p) for i, p in enumerate(base_prices)],
        "quantity": quantities.astype(str),
        "discount_rate": discounts,
        "shipping_cost": shipping_cost,
    })

    for col, rate in [
        ("category", 0.03),
        ("payment_method", 0.025),
        ("discount_rate", 0.04),
        ("shipping_cost", 0.02),
    ]:
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan

    outlier_idx = rng.choice(n_rows, size=25, replace=False)
    df.loc[outlier_idx[:12], "unit_price"] = [f"{rng.uniform(2500, 9000):.2f}" for _ in range(12)]
    df.loc[outlier_idx[12:20], "quantity"] = rng.integers(80, 200, size=8).astype(str)
    df.loc[outlier_idx[20:], "shipping_cost"] = rng.uniform(5000, 15000, size=5)

    dup_rows = df.sample(n=60, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    return df


raw_df = generate_raw_orders(n_rows=2500)
print(f"Initial raw shape: {raw_df.shape}")

preview_numeric = raw_df.copy()
preview_numeric["unit_price_num"] = pd.to_numeric(
    preview_numeric["unit_price"].astype(str).str.replace(r"[$,]", "", regex=True),
    errors="coerce",
)
preview_numeric["quantity_num"] = pd.to_numeric(preview_numeric["quantity"], errors="coerce")

before_cols = ["unit_price_num", "quantity_num", "discount_rate", "shipping_cost"]
before_stats = preview_numeric[before_cols].describe().T
before_stats["missing_count"] = preview_numeric[before_cols].isna().sum()
print("\n--- DESCRIPTIVE STATS (BEFORE PREPROCESSING) ---")
print(before_stats[["count", "missing_count", "mean", "std", "min", "50%", "max"]])
print(f"Duplicate rows before cleaning: {raw_df.duplicated().sum()}")

df_clean = raw_df.copy()
df_clean = df_clean.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)

df_clean["order_date"] = pd.to_datetime(df_clean["order_date"], errors="coerce")
df_clean["ship_date"] = pd.to_datetime(df_clean["ship_date"], errors="coerce")
df_clean["unit_price"] = pd.to_numeric(
    df_clean["unit_price"].astype(str).str.replace(r"[$,]", "", regex=True),
    errors="coerce",
)
df_clean["quantity"] = pd.to_numeric(df_clean["quantity"], errors="coerce")

for col in ["unit_price", "quantity", "discount_rate", "shipping_cost"]:
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

for col in ["category", "region", "payment_method", "customer_tier"]:
    df_clean[col] = df_clean[col].fillna(df_clean[col].mode(dropna=True)[0])

df_clean = df_clean.dropna(subset=["order_date", "ship_date"]).reset_index(drop=True)


def cap_outliers_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = max(0.0, q1 - factor * iqr)
    upper = q3 + factor * iqr
    return series.clip(lower=lower, upper=upper)


for col in ["unit_price", "quantity", "discount_rate", "shipping_cost"]:
    df_clean[col] = cap_outliers_iqr(df_clean[col])

df_clean["gross_amount"] = (df_clean["unit_price"] * df_clean["quantity"]).round(2)
df_clean["net_order_total"] = (
    df_clean["gross_amount"] * (1.0 - df_clean["discount_rate"]) + df_clean["shipping_cost"]
).round(2)
df_clean["fulfillment_days"] = (df_clean["ship_date"] - df_clean["order_date"]).dt.days.clip(lower=0)
df_clean["order_month"] = df_clean["order_date"].dt.month
df_clean["is_weekend_order"] = df_clean["order_date"].dt.dayofweek.isin([5, 6]).astype(int)
df_clean["shipping_to_total_ratio"] = np.where(
    df_clean["net_order_total"] > 0,
    (df_clean["shipping_cost"] / df_clean["net_order_total"]).round(4),
    0.0,
)

tier_map = {"Bronze": 1, "Silver": 2, "Gold": 3, "Platinum": 4}
df_clean["customer_tier_encoded"] = df_clean["customer_tier"].map(tier_map)

df_encoded = pd.get_dummies(
    df_clean,
    columns=["category", "region", "payment_method"],
    drop_first=False,
    dtype=int,
)

scale_cols = [
    "unit_price",
    "quantity",
    "shipping_cost",
    "gross_amount",
    "net_order_total",
    "fulfillment_days",
    "shipping_to_total_ratio",
]

df_scaled = df_encoded.copy()
scaler = StandardScaler()
df_scaled[[f"{c}_scaled" for c in scale_cols]] = scaler.fit_transform(df_encoded[scale_cols])

after_cols = [
    "unit_price",
    "quantity",
    "discount_rate",
    "shipping_cost",
    "net_order_total",
    "fulfillment_days",
]
after_stats = df_clean[after_cols].describe().T
after_stats["missing_count"] = df_clean[after_cols].isna().sum()
print("\n--- DESCRIPTIVE STATS (AFTER PREPROCESSING) ---")
print(after_stats[["count", "missing_count", "mean", "std", "min", "50%", "max"]])
print(f"\nFinal cleaned shape: {df_clean.shape} | Final encoded+scaled shape: {df_scaled.shape}")


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    order_dt = pd.to_datetime(out["order_date"], errors="coerce")
    ship_dt = pd.to_datetime(out["ship_date"], errors="coerce")
    price = pd.to_numeric(
        out["unit_price"].astype(str).str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    qty = pd.to_numeric(out["quantity"], errors="coerce")
    disc = pd.to_numeric(out["discount_rate"], errors="coerce").fillna(0.0)
    ship_cost = pd.to_numeric(out["shipping_cost"], errors="coerce").fillna(0.0)

    gross = price * qty
    net_total = gross * (1.0 - disc) + ship_cost

    out["gross_amount"] = gross
    out["net_order_total"] = net_total
    out["fulfillment_days"] = (ship_dt - order_dt).dt.days.clip(lower=0)
    out["order_month"] = order_dt.dt.month
    out["is_weekend_order"] = order_dt.dt.dayofweek.isin([5, 6]).astype(int)
    out["shipping_ratio"] = np.where(net_total > 0, ship_cost / net_total, 0.0)
    return out


num_features = [
    "discount_rate",
    "shipping_cost",
    "gross_amount",
    "net_order_total",
    "fulfillment_days",
    "order_month",
    "is_weekend_order",
    "shipping_ratio",
]
cat_features = ["category", "region", "payment_method", "customer_tier"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_features,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_features,
        ),
    ]
)

full_pipeline = Pipeline([
    ("feature_engineering", FunctionTransformer(add_engineered_features, validate=False)),
    ("preprocess", preprocessor),
])

X_processed = full_pipeline.fit_transform(raw_df.drop_duplicates(subset=["order_id"]))
print(f"\nBonus Scikit-learn pipeline output shape: {X_processed.shape}")

# Dono CSV files bilkul aakhir mein save hongi jab sab kuch ban chuka hoga
df_clean.to_csv("cleaned_orders.csv", index=False)
df_scaled.to_csv("preprocessed_features.csv", index=False)

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def cap_outliers_iqr(series: pd.Series, factor: float = 1.5) -> pd.Series:
    """Cap extreme high/low values using the Interquartile Range (IQR) rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = max(0.0, q1 - factor * iqr)
    upper = q3 + factor * iqr
    return series.clip(lower=lower, upper=upper)



raw_df = pd.read_csv("train.csv")
print(f"Initial raw shape: {raw_df.shape}")


preview_df = raw_df.copy()
preview_df["order_dt"] = pd.to_datetime(preview_df["Order Date"], format="%d/%m/%Y", errors="coerce")
preview_df["ship_dt"] = pd.to_datetime(preview_df["Ship Date"], format="%d/%m/%Y", errors="coerce")
preview_df["shipping_days_raw"] = (preview_df["ship_dt"] - preview_df["order_dt"]).dt.days

before_cols = ["Sales", "Postal Code", "shipping_days_raw"]
before_stats = preview_df[before_cols].describe().T
before_stats["missing_count"] = preview_df[before_cols].isna().sum()
print("\n--- DESCRIPTIVE STATS (BEFORE PREPROCESSING) ---")
print(before_stats[["count", "missing_count", "mean", "std", "min", "50%", "max"]])
print(f"Exact duplicate rows before cleaning: {raw_df.duplicated().sum()}")
print(
    "Duplicate (Order ID, Product ID, Sales) rows before cleaning: "
    f"{raw_df.duplicated(subset=['Order ID', 'Product ID', 'Sales']).sum()}"
)

# 2. DATA CLEANING

df_clean = raw_df.copy()
df_clean = df_clean.drop_duplicates().drop_duplicates(
    subset=["Order ID", "Product ID", "Sales"], keep="first"
).reset_index(drop=True)

df_clean["Order Date"] = pd.to_datetime(df_clean["Order Date"], format="%d/%m/%Y", errors="coerce")
df_clean["Ship Date"] = pd.to_datetime(df_clean["Ship Date"], format="%d/%m/%Y", errors="coerce")
df_clean["Sales"] = pd.to_numeric(df_clean["Sales"], errors="coerce")
df_clean["Postal Code"] = pd.to_numeric(df_clean["Postal Code"], errors="coerce")

df_clean = df_clean.dropna(subset=["Order Date", "Ship Date", "Sales"]).reset_index(drop=True)

postal_mode = df_clean["Postal Code"].mode(dropna=True)[0]
df_clean["Postal Code"] = df_clean["Postal Code"].fillna(postal_mode).astype(int)

for col in ["Ship Mode", "Segment", "Country", "City", "State", "Region", "Category", "Sub-Category"]:
    df_clean[col] = df_clean[col].astype(str).str.strip()
    if df_clean[col].isna().any():
        df_clean[col] = df_clean[col].fillna(df_clean[col].mode(dropna=True)[0])

df_clean["Sales"] = cap_outliers_iqr(df_clean["Sales"]).round(2)

# 3. CREATE AT LEAST 5 NEW MEANINGFUL FEATURES
df_clean["shipping_days"] = (df_clean["Ship Date"] - df_clean["Order Date"]).dt.days.clip(lower=0)
df_clean["order_year"] = df_clean["Order Date"].dt.year
df_clean["order_month"] = df_clean["Order Date"].dt.month
df_clean["is_weekend_order"] = df_clean["Order Date"].dt.day_of_week.isin([5, 6]).astype(int)
df_clean["is_same_day_ship"] = (df_clean["shipping_days"] == 0).astype(int)

cat_avg_sales = df_clean.groupby("Category")["Sales"].transform("mean")
df_clean["sales_vs_category_ratio"] = np.where(
    cat_avg_sales > 0, (df_clean["Sales"] / cat_avg_sales).round(4), 0.0
)

# 4. ENCODING & SCALING
ship_mode_rank = {
    "Standard Class": 1,
    "Second Class": 2,
    "First Class": 3,
    "Same Day": 4,
}
df_clean["ship_mode_encoded"] = df_clean["Ship Mode"].map(ship_mode_rank).fillna(0).astype(int)

df_encoded = pd.get_dummies(
    df_clean,
    columns=["Ship Mode", "Segment", "Region", "Category"],
    drop_first=False,
    dtype=int,
)

scale_cols = [
    "Sales",
    "shipping_days",
    "sales_vs_category_ratio",
]
df_scaled = df_encoded.copy()
scaler = StandardScaler()
df_scaled[[f"{c}_scaled" for c in scale_cols]] = scaler.fit_transform(df_encoded[scale_cols])

# 5. DESCRIPTIVE STATS AFTER PREPROCESSING
after_cols = ["Sales", "Postal Code", "shipping_days", "sales_vs_category_ratio"]
after_stats = df_clean[after_cols].describe().T
after_stats["missing_count"] = df_clean[after_cols].isna().sum()
print("\n--- DESCRIPTIVE STATS (AFTER PREPROCESSING) ---")
print(after_stats[["count", "missing_count", "mean", "std", "min", "50%", "max"]])
print(f"\nFinal cleaned shape: {df_clean.shape} | Final encoded+scaled shape: {df_scaled.shape}")


# 6. BONUS: AUTOMATED SCIKIT-LEARN PIPELINE
def add_superstore_features(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy()
    order_dt = pd.to_datetime(out["Order Date"], format="%d/%m/%Y", errors="coerce")
    ship_dt = pd.to_datetime(out["Ship Date"], format="%d/%m/%Y", errors="coerce")
    sales_num = pd.to_numeric(out["Sales"], errors="coerce")

    ship_days = (ship_dt - order_dt).dt.days.clip(lower=0)
    cat_mean = sales_num.groupby(out["Category"]).transform("mean")

    out["shipping_days"] = ship_days
    out["order_year"] = order_dt.dt.year
    out["order_month"] = order_dt.dt.month
    out["is_weekend_order"] = order_dt.dt.day_of_week.isin([5, 6]).astype(int)
    out["is_same_day_ship"] = (ship_days == 0).astype(int)
    out["sales_vs_category_ratio"] = np.where(cat_mean > 0, sales_num / cat_mean, 0.0)
    return out


num_features = [
    "Sales",
    "shipping_days",
    "order_year",
    "order_month",
    "is_weekend_order",
    "is_same_day_ship",
    "sales_vs_category_ratio",
]
cat_features = ["Ship Mode", "Segment", "Region", "Category"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_features,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_features,
        ),
    ]
)

full_pipeline = Pipeline([
    ("feature_engineering", FunctionTransformer(add_superstore_features, validate=False)),
    ("preprocess", preprocessor),
])

pipeline_input = raw_df.drop_duplicates().drop_duplicates(
    subset=["Order ID", "Product ID", "Sales"], keep="first"
)
X_processed = full_pipeline.fit_transform(pipeline_input)
print(f"\nBonus Scikit-learn pipeline output shape: {X_processed.shape}")

# 7. SAVE DELIVERABLES
df_clean.to_csv("cleaned_orders.csv", index=False)
df_scaled.to_csv("preprocessed_features.csv", index=False)