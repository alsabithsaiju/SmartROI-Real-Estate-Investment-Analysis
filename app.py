# Member 4 - web app (Streamlit) and integration
# run with: streamlit run app.py
import os

import joblib
import pandas as pd
import streamlit as st

from member1_data import DATA_PATH, member1_prepare_dataset                    # Member 1
from member2_model import MODEL_PATH, member2_train_model         # Member 2
from member3_roi import (QUALITY_LABELS, FEATURE_LABELS, RENOVATION_FIELDS,             # Member 3
                         NUMERIC_PROPERTY_FIELDS, typical_value, member3_calculate_smartroi)


CURRENCY = "$"  # dataset prices are in dollars

def fmt(v):
    return f"{CURRENCY}{v:,.0f}"


GREEN, RED, BLUE, ORANGE = "#2a9d8f", "#e63946", "#5aa9e6", "#f4a261"

CSS = """<style>
.hero{background:linear-gradient(90deg,#1d3557,#2a9d8f);padding:22px 28px;border-radius:14px;margin-bottom:18px;text-align:center}
.hero h1{margin:0;padding:0;font-size:2.1rem;color:#fff}
.hero p{margin:4px 0 0;color:#fff;opacity:.9}
.sec{border-left:6px solid var(--c);padding:6px 12px;margin:22px 0 10px;font-size:1.2rem;font-weight:700;
     background:rgba(128,128,128,.08);border-radius:6px}
.card{background:rgba(128,128,128,.10);border-left:6px solid var(--c);border-radius:10px;
      padding:12px 16px;margin-bottom:10px}
.card .lbl{font-size:.85rem;opacity:.75}
.card .val{font-size:1.5rem;font-weight:700;color:var(--c)}
.card .sub{font-size:.8rem;opacity:.7}
div.stButton>button{background:linear-gradient(90deg,#e76f51,#f4a261);color:#fff;border:none;
      font-weight:700;padding:.6rem 1.6rem;border-radius:10px}
</style>"""


def html(text):
    # $ would turn into math in markdown, so use the entity
    st.markdown(text.replace("$", "&#36;"), unsafe_allow_html=True)


def section(title, color):
    html(f'<div class="sec" style="--c:{color}">{title}</div>')


def card(label, value, color, sub=""):
    html(f'<div class="card" style="--c:{color}"><div class="lbl">{label}</div>'
         f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def signed(v):
    return f"+{fmt(v)}" if v >= 0 else f"-{fmt(-v)}"


@st.cache_data(show_spinner="Preparing dataset...")
def load_data():
    # build the csv with member 1 code if it is missing
    if not os.path.exists(DATA_PATH):
        member1_prepare_dataset()
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    # train with member 2 code if the model file is missing
    if not os.path.exists(MODEL_PATH):
        member2_train_model(load_data())
    return joblib.load(MODEL_PATH)


def render_results(r):
    # results and recommendation
    before, after = r["original_prediction"], r["renovated_prediction"]
    profit, roi = r["estimated_profit"], r["roi"]
    pcol = GREEN if profit >= 0 else RED

    st.divider()
    section("3. Prediction results", BLUE)
    a, b, c = st.columns(3)
    with a:
        card("Before renovation", fmt(before), BLUE)
    with b:
        card("After renovation", fmt(after), GREEN, f"{signed(after - before)} from renovation")
    with c:
        card("Total investment", fmt(r["total_investment"]), ORANGE)
    d, e, f = st.columns(3)
    with d:
        card("Purchase price", fmt(r["purchase_price"]), BLUE)
    with e:
        card("Estimated profit", signed(profit), pcol)
    with f:
        card("Estimated ROI", f"{roi:.2f}%", pcol)

    section("4. Investment recommendation", pcol)
    if roi > 0:
        st.success(f"✅ {r['recommendation']}")
    elif roi < 0:
        st.error(f"❌ {r['recommendation']}")
    else:
        st.warning(f"⚠️ {r['recommendation']}")

    st.write("**Renovation changes**")
    if r["changes"]:
        st.dataframe(pd.DataFrame(r["changes"]), hide_index=True)
    else:
        st.info("No renovation features changed.")

    st.bar_chart(pd.DataFrame(
        {"Amount": [r["purchase_price"], r["renovation_cost"], after]},
        index=["Purchase price", "Renovation budget", "Value after renovation"]), color=GREEN)

    st.caption("Estimates are based on historical Ames Housing data "
               "and are not guaranteed market values.")


def new_house_mode(df, model):
    X = df.drop(columns=["SalePrice"])

    section("1. Describe the property", GREEN)
    prop = {}
    cols = st.columns(3)
    hoods = sorted(X["Neighborhood"].dropna().astype(str).unique().tolist())
    prop["Neighborhood"] = cols[0].selectbox(
        "Neighborhood", hoods, index=hoods.index("CollgCr") if "CollgCr" in hoods else 0)
    for i, (col, (default, low, high)) in enumerate(NUMERIC_PROPERTY_FIELDS.items(), start=1):
        label = FEATURE_LABELS[col].split(" — ")[0]
        if col == "OverallQual":
            prop[col] = cols[i % 3].slider(label, low, high, default)
        else:
            prop[col] = cols[i % 3].number_input(
                label, min_value=low, max_value=high, value=default, step=1)
    purchase_price = st.number_input("Purchase price ($)", min_value=0.0, value=180000.0, step=5000.0)

    section("2. Renovation plan", ORANGE)
    st.caption("Choose the existing condition and the planned condition.")
    h1, h2, h3 = st.columns(3)
    h1.markdown("**Feature**"); h2.markdown("**Now**"); h3.markdown("**After renovation**")

    now, after = {}, {}
    for col, label in RENOVATION_FIELDS.items():
        values = sorted(X[col].dropna().astype(str).unique().tolist())
        default = str(typical_value(X, col))
        if default not in values:
            default = values[0]
        show = lambda v: QUALITY_LABELS.get(v, v)
        c1, c2, c3 = st.columns(3)
        c1.write(label)
        now[col] = c2.selectbox(f"{label} now", values, index=values.index(default),
                                format_func=show, key=f"now_{col}", label_visibility="collapsed")
        after[col] = c3.selectbox(f"{label} after", values, index=values.index(now[col]),
                                  format_func=show, key=f"after_{col}_{now[col]}",
                                  label_visibility="collapsed")

    budget = st.number_input("Renovation budget ($)", value=15000.0, step=1000.0)

    if st.button("Calculate SmartROI", type="primary"):
        r = member3_calculate_smartroi(model, X, prop, now, after, purchase_price, budget)   # member 3
        if "error" in r:
            st.error(r["error"])
            st.stop()
        render_results(r)


def main():
    st.set_page_config(page_title="SmartROI", page_icon="🏠", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    html('<div class="hero"><h1>🏠 SmartROI</h1>'
         '<p>A Data Mining-Based Real Estate Investment Decision System</p></div>')

    df = load_data()                      # member 1
    model = load_model()                  # member 2

    new_house_mode(df, model)


if __name__ == "__main__":
    main()
