"""
train.py
Trains CAC and CLV models, compares algorithms, saves the best of each to models.joblib.
Run after features.py.
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

df = pd.read_csv("customer_features.csv").dropna(subset=["customer_acquisition_cost"])

CAT = ["gender", "customer_segment", "region", "marketing_channel", "sales_channel"]

# CAC uses only pre-acquisition / acquisition-time features (no post-acquisition leakage)
CAC_FEATURES = ["customer_age", "gender", "region", "marketing_channel"]

# CLV uses demographics, acquisition channel, and observation-window behavioral features
CLV_FEATURES = [
    "customer_age", "gender", "customer_segment", "region",
    "marketing_channel", "sales_channel",
    "total_orders", "total_spent", "total_profit",
    "avg_order_value", "avg_profit_per_order", "purchase_frequency",
    "recency_days", "tenure_days", "avg_discount_amt",
    "avg_delivery_days", "avg_rating", "return_rate",
    "loyalty_points_earned", "n_channels",
]

# Fill missing categoricals so encoding never fails
for c in CAT:
    df[c] = df[c].fillna("Unknown").astype(str)


def build_and_pick(features, target):
    """Train candidate regressors, evaluate on a held-out split, and refit the winner."""
    X, y = df[features], df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    cat = [c for c in features if c in CAT]
    num = [c for c in features if c not in CAT]

    def make_pre():
        return ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ])

    candidates = {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    if HAS_XGB:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42, n_jobs=-1
        )

    best_name, best_mae = None, float("inf")
    metrics = []
    print(f"\n=== Target: {target} ===")
    print(f"{'Model':18s} {'MAE':>10s} {'RMSE':>10s} {'R2':>8s}")
    for name, reg in candidates.items():
        pipe = Pipeline([("pre", make_pre()), ("model", reg)]).fit(X_tr, y_tr)
        p = pipe.predict(X_te)
        mae = float(mean_absolute_error(y_te, p))
        rmse = float(mean_squared_error(y_te, p) ** 0.5)
        r2 = float(r2_score(y_te, p))
        metrics.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        print(f"{name:18s} {mae:10.2f} {rmse:10.2f} {r2:8.3f}")
        if mae < best_mae:
            best_name, best_mae = name, mae
    print("Selected:", best_name)

    # Refit the winner on all data for deployment
    final = Pipeline([("pre", make_pre()), ("model", candidates[best_name])]).fit(X, y)
    return final, best_name, metrics


cac_model, cac_name, cac_metrics = build_and_pick(CAC_FEATURES, "customer_acquisition_cost")
clv_model, clv_name, clv_metrics = build_and_pick(CLV_FEATURES, "clv_12m")

num_cols = sorted(set(CAC_FEATURES + CLV_FEATURES) - set(CAT))

bundle = {
    "cac_model": cac_model,
    "clv_model": clv_model,
    "cac_name": cac_name,
    "clv_name": clv_name,
    "cac_features": CAC_FEATURES,
    "clv_features": CLV_FEATURES,
    "cac_metrics": cac_metrics,
    "clv_metrics": clv_metrics,
    "options": {c: sorted(df[c].unique().tolist()) for c in CAT},
    "defaults": df[num_cols].median().to_dict(),
    "summary": {
        "n_customers": int(len(df)),
        "mean_cac": float(df["customer_acquisition_cost"].mean()),
        "median_cac": float(df["customer_acquisition_cost"].median()),
        "mean_clv_12m": float(df["clv_12m"].mean()),
        "median_clv_12m": float(df["clv_12m"].median()),
        "zero_clv_pct": float((df["clv_12m"] == 0).mean()),
    },
}
joblib.dump(bundle, "models.joblib")
print("\nSaved models.joblib")
