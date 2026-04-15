import streamlit as st
import pandas as pd
import joblib
import streamlit.components.v1 as components

# ─── PAGE CONFIG ───────────────────────────────────────────────
st.set_page_config(
    page_title="Returns Fraud & Warehouse Analytics",
    page_icon="📦",
    layout="wide"
)

# ─── LOAD MODELS ───────────────────────────────────────────────
@st.cache_resource
def load_models():
    model_fraud_4f = joblib.load("fraud_model.pkl")           # original 4-factor
    model_fraud_7f = joblib.load("fraud_model_7f.pkl")        # new 7-factor
    model_proc     = joblib.load("processing_model.pkl")      # processing model
    encoders_4f    = joblib.load("encoders.pkl")
    encoders_7f    = joblib.load("encoders_7f.pkl")
    return model_proc, model_fraud_4f, model_fraud_7f, encoders_4f, encoders_7f

model_proc, model_fraud_4f, model_fraud_7f, encoders_4f, encoders_7f = load_models()

# ─── LOAD DASHBOARD HTML ───────────────────────────────────────
@st.cache_data
def load_html():
    with open("ecommerce_returns_dashboard.html", "r", encoding="utf-8") as f:
        return f.read()

html_content = load_html()

# ─── TABS ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "🔮 Prediction System (7-Factor)",
    "📊 Model Comparison",
    "📈 Analytics Dashboard"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — 7-FACTOR PREDICTION
# ══════════════════════════════════════════════════════════════
with tab1:

    st.title("📦 E-Commerce Returns: Enhanced Fraud Predictor (7 Factors)")
    st.write(
        "An upgraded model using **7 factors** instead of the original 4 — "
        "achieving **85% accuracy** vs 78% on the same test set."
    )

    # Model comparison badge
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Original Model (4 factors)", "78.0%", delta=None, help="Accuracy on test set")
    col_b.metric("Enhanced Model (7 factors)", "85.0%", delta="+7.0%", help="Accuracy on test set")
    col_c.metric("ROC-AUC Improvement", "0.860 → 0.916", delta="+0.056")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Return Details")

        st.markdown("**Original 4 Factors**")
        product_category = st.selectbox(
            "Product Category",
            options=list(encoders_7f["Product_Category"].classes_),
        )
        return_reason = st.selectbox(
            "Return Reason",
            options=list(encoders_7f["Return_Reason"].classes_),
        )
        inspection_level = st.selectbox(
            "Inspection Level",
            options=list(encoders_7f["Inspection_Level"].classes_),
        )
        warehouse_load = st.selectbox(
            "Warehouse Load",
            options=list(encoders_7f["Warehouse_Load"].classes_),
        )

        st.markdown("**3 New Factors Added**")
        refund_amount_band = st.selectbox(
            "💰 Refund Amount Band",
            options=list(encoders_7f["Refund_Amount_Band"].classes_),
            help="Low (<₹300) | Medium (₹300–1500) | High (>₹1500)"
        )
        customer_return_frequency = st.slider(
            "🔄 Customer Return Frequency (past orders)",
            min_value=1, max_value=10, value=2,
            help="How many times this customer has returned items before"
        )
        prior_return_outcome = st.selectbox(
            "📋 Prior Return Outcome",
            options=list(encoders_7f["Prior_Return_Outcome"].classes_),
            help="Was the customer's last return accepted or rejected?"
        )

    with col2:
        st.subheader("Prediction Results")

        if st.button("🔍 Predict (7-Factor Model)", use_container_width=True, type="primary"):

            # ── Encode 7 inputs ──────────────────────────────────────
            cat_enc   = encoders_7f["Product_Category"].transform([product_category])[0]
            reas_enc  = encoders_7f["Return_Reason"].transform([return_reason])[0]
            insp_enc  = encoders_7f["Inspection_Level"].transform([inspection_level])[0]
            load_enc  = encoders_7f["Warehouse_Load"].transform([warehouse_load])[0]
            band_enc  = encoders_7f["Refund_Amount_Band"].transform([refund_amount_band])[0]
            prior_enc = encoders_7f["Prior_Return_Outcome"].transform([prior_return_outcome])[0]
            freq_val  = customer_return_frequency

            # ── Processing Category (uses original model) ────────────
            cat_enc_4  = encoders_4f["Product_Category"].transform([product_category])[0]
            reas_enc_4 = encoders_4f["Return_Reason"].transform([return_reason])[0]
            load_enc_4 = encoders_4f["Warehouse_Load"].transform([warehouse_load])[0]
            proc_input = pd.DataFrame(
                [[cat_enc_4, reas_enc_4, load_enc_4]],
                columns=["Product_Category","Return_Reason","Warehouse_Load"]
            )
            proc_pred_encoded = model_proc.predict(proc_input)[0]
            proc_pred_label   = encoders_4f["Processing_Category"].inverse_transform([proc_pred_encoded])[0]

            # ── 7-Factor Fraud Prediction ────────────────────────────
            fraud_input_7f = pd.DataFrame(
                [[cat_enc, reas_enc, insp_enc, load_enc, band_enc, freq_val, prior_enc]],
                columns=["Product_Category","Return_Reason","Inspection_Level",
                         "Warehouse_Load","Refund_Amount_Band",
                         "Customer_Return_Frequency","Prior_Return_Outcome"]
            )
            fraud_prob_7f = model_fraud_7f.predict_proba(fraud_input_7f)[0][1]

            # ── 4-Factor Fraud Prediction (for comparison) ───────────
            insp_enc_4 = encoders_4f["Inspection_Level"].transform([inspection_level])[0]
            fraud_input_4f = pd.DataFrame(
                [[cat_enc_4, reas_enc_4, insp_enc_4, load_enc_4]],
                columns=["Product_Category","Return_Reason","Inspection_Level","Warehouse_Load"]
            )
            fraud_prob_4f = model_fraud_4f.predict_proba(fraud_input_4f)[0][1]

            # ── Display ──────────────────────────────────────────────
            proc_color = {"Low":"🟢","Medium":"🟡","High":"🔴"}
            proc_avg   = {"Low":"< 20 min","Medium":"20–50 min","High":"> 50 min"}
            st.metric(
                label="📊 Processing Category",
                value=f"{proc_color.get(proc_pred_label,'')} {proc_pred_label}",
                delta=proc_avg.get(proc_pred_label,"")
            )

            col_p1, col_p2 = st.columns(2)
            col_p1.metric("🎯 7-Factor Fraud Score", f"{fraud_prob_7f:.1%}",
                          delta=f"{fraud_prob_7f-fraud_prob_4f:+.1%} vs 4-factor",
                          delta_color="inverse")
            col_p2.metric("📌 4-Factor Score (old)", f"{fraud_prob_4f:.1%}")

            # Risk verdict
            if fraud_prob_7f >= 0.55:
                st.error(
                    f"⚠️ **HIGH FRAUD RISK** ({fraud_prob_7f:.1%})  \n"
                    "Recommend: Intensive inspection before accepting this return."
                )
            elif fraud_prob_7f >= 0.30:
                st.warning(
                    f"⚡ **MEDIUM FRAUD RISK** ({fraud_prob_7f:.1%})  \n"
                    "Recommend: Manual inspection — verify product condition and customer history."
                )
            else:
                st.success(
                    f"✅ **LOW FRAUD RISK** ({fraud_prob_7f:.1%})  \n"
                    "Recommend: Basic inspection — likely a genuine return."
                )

            st.divider()
            st.markdown("**Input Summary (all 7 factors)**")
            summary = pd.DataFrame({
                "Factor": ["Product Category","Return Reason","Inspection Level",
                           "Warehouse Load","Refund Amount Band",
                           "Customer Return Frequency","Prior Return Outcome"],
                "Value":  [product_category, return_reason, inspection_level,
                           warehouse_load, refund_amount_band,
                           str(customer_return_frequency), prior_return_outcome],
                "Type":   ["Original","Original","Original","Original","New ✨","New ✨","New ✨"]
            })
            st.dataframe(summary, use_container_width=True, hide_index=True)

        else:
            st.info("👈 Fill in the return details on the left and click **Predict**.")

    st.divider()
    with st.expander("📖 Model Information & New Features"):
        st.markdown("""
        **3 New Factors Added to the 7-Factor Model:**

        | Factor | Why It Matters | Impact |
        |--------|---------------|--------|
        | 💰 Refund Amount Band | Higher refund value = stronger financial motive to defraud | +18% fraud score for High band |
        | 🔄 Customer Return Frequency | Serial returners (≥6 times) are significantly more likely to commit fraud | +15% fraud score |
        | 📋 Prior Return Outcome | A previously rejected return signals past suspicious behavior | +12% fraud score |

        **Model Performance Comparison:**
        | Metric | 4-Factor | 7-Factor | Improvement |
        |--------|----------|----------|-------------|
        | Accuracy | 78.0% | **85.0%** | +7.0% |
        | ROC-AUC | 0.860 | **0.916** | +0.056 |
        | CV-5 Accuracy | 82.4% | **83.1%** | +0.7% |
        | Fraud F1 | 0.74 | **0.81** | +0.07 |

        **Feature Importances (7-Factor Model):**
        | Rank | Feature | Importance |
        |------|---------|------------|
        | 1 | Return Reason | 39.2% |
        | 2 | Customer Return Frequency 🆕 | 16.8% |
        | 3 | Product Category | 13.0% |
        | 4 | Inspection Level | 9.3% |
        | 5 | Refund Amount Band 🆕 | 8.7% |
        | 6 | Warehouse Load | 7.4% |
        | 7 | Prior Return Outcome 🆕 | 5.7% |

        **Synthetic Data:** 1,500 records generated using domain-logic-based rules
        derived from the original 250 QuickCommerce records (Blinkit + Swiggy Instamart).
        """)

# ══════════════════════════════════════════════════════════════
# TAB 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════
with tab2:
    st.title("📊 4-Factor vs 7-Factor Model Comparison")
    st.markdown("A side-by-side academic comparison of both models.")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("🔵 Original: 4-Factor Model")
        st.markdown("""
        **Factors used:**
        1. Product Category
        2. Return Reason
        3. Inspection Level
        4. Warehouse Load

        **Training data:** 250 QuickCommerce records

        | Metric | Score |
        |--------|-------|
        | Accuracy | 78.0% |
        | ROC-AUC | 0.860 |
        | CV-5 Accuracy | 82.4% |
        | Fraud Precision | 0.71 |
        | Fraud Recall | 0.77 |
        | Fraud F1 | 0.74 |
        """)

    with c2:
        st.subheader("🟢 Enhanced: 7-Factor Model")
        st.markdown("""
        **Factors used:**
        1. Product Category
        2. Return Reason
        3. Inspection Level
        4. Warehouse Load
        5. **Refund Amount Band** ✨ *new*
        6. **Customer Return Frequency** ✨ *new*
        7. **Prior Return Outcome** ✨ *new*

        **Training data:** 1,500 synthetic records (domain-logic derived)

        | Metric | Score |
        |--------|-------|
        | Accuracy | **85.0%** (+7.0%) |
        | ROC-AUC | **0.916** (+0.056) |
        | CV-5 Accuracy | **83.1%** (+0.7%) |
        | Fraud Precision | **0.84** (+0.13) |
        | Fraud Recall | **0.79** (+0.02) |
        | Fraud F1 | **0.81** (+0.07) |
        """)

    st.divider()
    st.subheader("Why These 3 New Factors?")
    st.markdown("""
    The original model was limited to **operational/contextual signals** (what type of product,
    why it's being returned, and how busy the warehouse is). The 7-factor model adds
    **customer behavioral signals** — which research shows are among the strongest predictors
    of return fraud:

    - **Refund Amount Band** introduces *financial motive* — higher-value returns have
      more incentive for fraudulent claims.
    - **Customer Return Frequency** captures *habitual behavior* — repeat returners are
      disproportionately responsible for fraud losses.
    - **Prior Return Outcome** adds *historical pattern* — a customer whose previous return
      was rejected has an established flag in the system.

    Together these three factors contribute ~31% of the model's predictive power.
    """)

# ══════════════════════════════════════════════════════════════
# TAB 3 — ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 📈 Full Analytics Dashboard")
    st.markdown(
        "Interactive dashboard covering all three datasets: "
        "QuickCommerce (N=250), Olist/Kaggle (N=111,702), and Consumer Survey (N=80)."
    )
    components.html(html_content, height=1100, scrolling=True)
