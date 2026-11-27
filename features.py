"""
features.py
Builds the customer-level feature table (customer_features.csv).

Leakage-safe design:
  - Features come ONLY from fulfilled orders on/before CUTOFF (observation window).
  - Target (clv_12m) is profit in the 12 months AFTER CUTOFF (prediction window).
"""
import numpy as np
import pandas as pd

# ---------------- CONFIG ----------------
ORDERS_CSV = "ecommerce_sales_customer_analytics_150k.csv"   # order-level
CUSTOMERS_CSV = "customer_master.csv"   # customer-level, has CAC
OUTPUT_CSV = "customer_features.csv"
CUTOFF = pd.Timestamp("2024-06-30")
HORIZON_MONTHS = 12
VALID_STATUSES = {"completed", "returned"}
# ----------------------------------------

orders = pd.read_csv(ORDERS_CSV)
customers = pd.read_csv(CUSTOMERS_CSV)

orders["order_date"] = pd.to_datetime(orders["order_date"])
print("Order date range:", orders["order_date"].min().date(), "->", orders["order_date"].max().date())
print("order_status counts:", orders["order_status"].value_counts(dropna=False).to_dict())

# Keep only fulfilled orders (drop Cancelled and Pending orders)
status_norm = orders["order_status"].astype(str).str.strip().str.lower()
orders = orders[status_norm.isin(VALID_STATUSES)].copy()
orders["is_returned"] = (
    orders["return_status"].fillna("").astype(str).str.strip().str.lower().eq("returned").astype(float)
)

HORIZON_END = CUTOFF + pd.DateOffset(months=HORIZON_MONTHS)
if orders["order_date"].max() < HORIZON_END:
    print(f"WARNING: data ends before {HORIZON_END.date()}; the target window is incomplete. "
          f"Move CUTOFF earlier.")

obs = orders[orders["order_date"] <= CUTOFF]
future = orders[(orders["order_date"] > CUTOFF) & (orders["order_date"] <= HORIZON_END)]

# ---------------- Customer-level features (observation window) ----------------
g = obs.groupby("customer_id")

feat = pd.DataFrame({
    "total_orders": g["order_id"].nunique(),
    "total_profit": g["profit"].sum(),
    "total_spent": g["net_sales"].sum(),
    "first_order": g["order_date"].min(),
    "last_order": g["order_date"].max(),
})

# 1. Average order value
feat["avg_order_value"] = feat["total_spent"] / feat["total_orders"]

# 2. RFM & tenure features
feat["recency_days"] = (CUTOFF - feat["last_order"]).dt.days
feat["tenure_days"] = (CUTOFF - feat["first_order"]).dt.days

# 3. Purchase frequency = total orders / tenure (months), floored at 1 month
tenure_months = np.maximum(feat["tenure_days"] / 30.44, 1.0)
feat["purchase_frequency"] = feat["total_orders"] / tenure_months

# 4. Extra behavioral features
feat["avg_profit_per_order"] = feat["total_profit"] / feat["total_orders"]
feat["avg_discount_amt"] = g["discount_amount"].mean()
feat["avg_delivery_days"] = g["delivery_days"].mean()
feat["avg_rating"] = g["customer_rating"].mean()
feat["return_rate"] = g["is_returned"].mean()
feat["loyalty_points_earned"] = g["loyalty_points_earned"].sum()
feat["n_channels"] = g["sales_channel"].nunique()

feat = feat.drop(columns=["first_order", "last_order"]).reset_index()

# Acquisition attributes = channels of the customer's FIRST order
first = (obs.sort_values("order_date")
            .groupby("customer_id")[["marketing_channel", "sales_channel"]]
            .first()
            .reset_index())
feat = feat.merge(first, on="customer_id", how="left")

# Static customer info (includes CAC)
cust_cols = ["customer_id", "customer_age", "gender", "customer_segment",
             "region", "customer_acquisition_cost"]
feat = feat.merge(customers[cust_cols].drop_duplicates("customer_id"),
                  on="customer_id", how="left")

# ---------------- Target: profit in the next 12 months ----------------
target = future.groupby("customer_id")["profit"].sum().rename("clv_12m")
feat = feat.merge(target, on="customer_id", how="left")
feat["clv_12m"] = feat["clv_12m"].fillna(0.0)   # didn't buy again = 0

feat.to_csv(OUTPUT_CSV, index=False)
print(f"Saved {OUTPUT_CSV}: {feat.shape[0]} customers, {feat.shape[1]} columns")
print(f"Mean return_rate: {feat['return_rate'].mean():.2%}")
print(f"Customers with zero future profit: {(feat['clv_12m'] == 0).mean():.1%}")
