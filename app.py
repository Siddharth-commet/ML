"""
app.py
Streamlit dashboard for Customer Acquisition Cost (CAC) and 12-Month CLV predictions.
Run with: streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="E-Commerce CAC & CLV Predictor",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_bundle():
    return joblib.load("models.joblib")


@st.cache_data
def load_features():
    return pd.read_csv("customer_features.csv")


bundle = load_bundle()
df = load_features()

st.title("📊 E-Commerce CAC & 12-Month CLV Predictor")
st.caption(
    f"Models trained on {bundle['summary']['n_customers']:,} customers | "
    f"CAC Model: **{bundle['cac_name']}** | CLV Model: **{bundle['clv_name']}**"
)

# Top-level KPI row
summary = bundle["summary"]
overall_ltv_cac = summary["mean_clv_12m"] / max(summary["mean_cac"], 1e-6)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Customers Modeled", f"{summary['n_customers']:,}")
k2.metric("Avg CAC", f"${summary['mean_cac']:,.2f}")
k3.metric("Avg 12m CLV", f"${summary['mean_clv_12m']:,.2f}")
k4.metric("Avg LTV : CAC", f"{overall_ltv_cac:.1f}x")
k5.metric("Zero Future Profit", f"{summary['zero_clv_pct']:.1%}")

tab_predict, tab_lookup, tab_models = st.tabs(
    ["🔮 Predict CAC & CLV", "🔍 Customer Lookup & Batch", "📈 Model Performance"]
)

with tab_predict:
    st.subheader("Predict Customer Acquisition Cost & 12-Month CLV")
    options = bundle["options"]
    defaults = bundle["defaults"]

    with st.form("predict_form"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("**Acquisition & Demographics**")
            age = st.number_input("Customer Age", min_value=18, max_value=100, value=int(round(defaults["customer_age"])))
            gender = st.selectbox("Gender", options["gender"])
            region = st.selectbox("Region", options["region"])
            marketing_channel = st.selectbox("Marketing Channel", options["marketing_channel"])
            sales_channel = st.selectbox("First Sales Channel", options["sales_channel"])
            customer_segment = st.selectbox("Customer Segment", options["customer_segment"])

        with col_b:
            st.markdown("**Order & Spend History (Observation Window)**")
            total_orders = st.number_input("Total Orders", min_value=1, max_value=200, value=int(round(defaults["total_orders"])))
            total_spent = st.number_input("Total Net Spent ($)", min_value=0.0, value=float(round(defaults["total_spent"], 2)), step=50.0)
            total_profit = st.number_input("Total Historical Profit ($)", value=float(round(defaults["total_profit"], 2)), step=50.0)
            recency_days = st.number_input("Recency (days since last order)", min_value=0, max_value=2000, value=int(round(defaults["recency_days"])))
            tenure_days = st.number_input("Tenure (days since first order)", min_value=0, max_value=2500, value=int(round(defaults["tenure_days"])))

        with col_c:
            st.markdown("**Behavioral & Service Metrics**")
            avg_discount_amt = st.number_input("Avg Discount ($)", min_value=0.0, value=float(round(defaults["avg_discount_amt"], 2)), step=10.0)
            avg_delivery_days = st.number_input("Avg Delivery Days", min_value=0.0, max_value=60.0, value=float(round(defaults["avg_delivery_days"], 1)), step=0.5)
            avg_rating = st.slider("Avg Customer Rating", min_value=1.0, max_value=5.0, value=float(round(defaults["avg_rating"], 2)), step=0.1)
            return_rate = st.slider("Return Rate", min_value=0.0, max_value=1.0, value=float(round(defaults["return_rate"], 2)), step=0.01)
            loyalty_points_earned = st.number_input("Loyalty Points Earned", min_value=0.0, value=float(round(defaults["loyalty_points_earned"], 0)), step=10.0)
            n_channels = st.number_input("Distinct Channels Used", min_value=1, max_value=10, value=int(round(defaults["n_channels"])))

        submitted = st.form_submit_button("Run Prediction", type="primary")

    if submitted:
        avg_order_value = total_spent / total_orders
        avg_profit_per_order = total_profit / total_orders
        tenure_months = max(tenure_days / 30.44, 1.0)
        purchase_frequency = total_orders / tenure_months

        row = pd.DataFrame([{
            "customer_age": age,
            "gender": gender,
            "customer_segment": customer_segment,
            "region": region,
            "marketing_channel": marketing_channel,
            "sales_channel": sales_channel,
            "total_orders": total_orders,
            "total_spent": total_spent,
            "total_profit": total_profit,
            "avg_order_value": avg_order_value,
            "avg_profit_per_order": avg_profit_per_order,
            "purchase_frequency": purchase_frequency,
            "recency_days": recency_days,
            "tenure_days": tenure_days,
            "avg_discount_amt": avg_discount_amt,
            "avg_delivery_days": avg_delivery_days,
            "avg_rating": avg_rating,
            "return_rate": return_rate,
            "loyalty_points_earned": loyalty_points_earned,
            "n_channels": n_channels,
        }])

        pred_cac = float(bundle["cac_model"].predict(row[bundle["cac_features"]])[0])
        pred_clv = float(bundle["clv_model"].predict(row[bundle["clv_features"]])[0])
        net_val = pred_clv - pred_cac
        ratio = pred_clv / max(pred_cac, 1e-6)

        st.divider()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted CAC", f"${pred_cac:,.2f}")
        r2.metric("Predicted 12m CLV", f"${pred_clv:,.2f}")
        r3.metric("Net 12m Value (CLV - CAC)", f"${net_val:,.2f}")
        r4.metric("Predicted LTV : CAC", f"{ratio:.2f}x")

        if ratio >= 3.0:
            st.success(f"Healthy unit economics ({ratio:.2f}x LTV:CAC). Strong candidate for retention/upsell.")
        elif ratio >= 1.0:
            st.info(f"Moderate unit economics ({ratio:.2f}x LTV:CAC). Profitable over 12 months, watch acquisition spend.")
        else:
            st.warning(f"Low / negative 12-month ROI ({ratio:.2f}x LTV:CAC). Expected 12m profit does not recover CAC.")

with tab_lookup:
    st.subheader("Inspect Existing Customer")
    cust_ids = df["customer_id"].head(500).tolist()
    selected_id = st.selectbox("Select Customer ID (first 500)", cust_ids)
    cust_row = df[df["customer_id"] == selected_id].iloc[[0]].copy()

    for c in bundle["options"]:
        cust_row[c] = cust_row[c].fillna("Unknown").astype(str)

    p_cac = float(bundle["cac_model"].predict(cust_row[bundle["cac_features"]])[0])
    p_clv = float(bundle["clv_model"].predict(cust_row[bundle["clv_features"]])[0])
    a_cac = float(cust_row["customer_acquisition_cost"].iloc[0])
    a_clv = float(cust_row["clv_12m"].iloc[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Actual CAC", f"${a_cac:,.2f}")
    c2.metric("Predicted CAC", f"${p_cac:,.2f}", delta=f"${p_cac - a_cac:,.2f}")
    c3.metric("Actual 12m CLV", f"${a_clv:,.2f}")
    c4.metric("Predicted 12m CLV", f"${p_clv:,.2f}", delta=f"${p_clv - a_clv:,.2f}")

    with st.expander("View Customer Feature Row"):
        st.dataframe(cust_row, width="stretch")

    st.divider()
    st.subheader("Batch Scoring (CSV Upload)")
    uploaded = st.file_uploader("Upload a customer CSV with feature columns", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        for c in bundle["options"]:
            if c in batch_df.columns:
                batch_df[c] = batch_df[c].fillna("Unknown").astype(str)
        missing_cac = [f for f in bundle["cac_features"] if f not in batch_df.columns]
        missing_clv = [f for f in bundle["clv_features"] if f not in batch_df.columns]
        if missing_cac or missing_clv:
            st.error(f"Missing required columns. CAC missing: {missing_cac} | CLV missing: {missing_clv}")
        else:
            scored = batch_df.copy()
            scored["pred_cac"] = np.round(bundle["cac_model"].predict(scored[bundle["cac_features"]]), 2)
            scored["pred_clv_12m"] = np.round(bundle["clv_model"].predict(scored[bundle["clv_features"]]), 2)
            scored["pred_ltv_cac_ratio"] = np.round(scored["pred_clv_12m"] / np.maximum(scored["pred_cac"], 1e-6), 2)
            st.dataframe(scored.head(50), width="stretch")
            st.download_button(
                "Download Scored CSV",
                scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_customers.csv",
                mime="text/csv",
            )

with tab_models:
    st.subheader("Held-Out Test Set Comparison")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"**CAC Model Comparison** (Winner: `{bundle['cac_name']}`)")
        st.dataframe(pd.DataFrame(bundle["cac_metrics"]).style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}"}), width="stretch")
    with m2:
        st.markdown(f"**12m CLV Model Comparison** (Winner: `{bundle['clv_name']}`)")
        st.dataframe(pd.DataFrame(bundle["clv_metrics"]).style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2": "{:.3f}"}), width="stretch")

    st.divider()
    st.subheader("Segment & Channel Breakdown")
    ch1, ch2 = st.columns(2)
    with ch1:
        seg_df = df.groupby("customer_segment")[["clv_12m", "customer_acquisition_cost"]].mean()
        st.markdown("**Mean 12m CLV & CAC by Segment**")
        st.bar_chart(seg_df)
    with ch2:
        mkt_df = df.groupby("marketing_channel")[["clv_12m", "customer_acquisition_cost"]].mean()
        st.markdown("**Mean 12m CLV & CAC by Marketing Channel**")
        st.bar_chart(mkt_df)
