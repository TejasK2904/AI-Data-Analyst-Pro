import re
import pandas as pd
import streamlit as st
import ollama
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ================= CONFIG =================
st.set_page_config(page_title="AI Data Analyst Pro", layout="wide")
st.title("📊 AI Data Analyst Pro")

# ================= SESSION =================
if "stop" not in st.session_state:
    st.session_state.stop = False

# ================= BUTTONS =================
col1, col2 = st.columns(2)

with col1:
    if st.button("⛔ Stop"):
        st.session_state.stop = True
        st.warning("Stopped")

with col2:
    if st.button("🔄 Reset"):
        st.session_state.stop = False
        st.rerun()

# ================= HELPERS =================
def load_file(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)

def ask_ai(prompt):
    if st.session_state.stop:
        return "Stopped"
    res = ollama.chat(
        model="phi3",
        messages=[{"role": "user", "content": prompt}]
    )
    return res["message"]["content"]

# ================= SMART ANALYSIS =================
def smart_analysis(question, df):
    q = question.lower()

    num_cols = df.select_dtypes(include="number").columns
    cat_cols = df.select_dtypes(include="object").columns

    if len(num_cols) == 0:
        return None

    col = None
    for c in num_cols:
        if c.lower() in q or q in c.lower():
            col = c
            break
    if col is None:
        col = num_cols[0]

    if "top" in q and "row" in q:
        return df.head(5)

    if "last" in q and "row" in q:
        return df.tail(5)

    if any(word in q for word in ["bottom", "low", "lowest", "least"]):
        return df.sort_values(by=col, ascending=True).head(5)

    if any(word in q for word in ["top", "highest", "best"]):
        return df.sort_values(by=col, ascending=False).head(5)

    if "which" in q and "highest" in q and len(cat_cols) > 0:
        return df.groupby(cat_cols[0])[col].mean().idxmax()

    if "which" in q and ("lowest" in q or "least" in q) and len(cat_cols) > 0:
        return df.groupby(cat_cols[0])[col].mean().idxmin()

    if "mean" in q or "average" in q:
        if len(cat_cols) > 0:
            return df.groupby(cat_cols[0])[col].mean()
        return df[col].mean()

    if "sum" in q or "total" in q:
        return df[col].sum()

    if "count" in q:
        return df[col].count()

    if "max" in q:
        return df[col].max()

    if "min" in q:
        return df[col].min()

    if "describe" in q:
        return df.describe()

    return None

# ================= VISUAL =================
def render_visual(result):
    if isinstance(result, pd.DataFrame):
        st.dataframe(result)
        num = result.select_dtypes(include="number").columns
        if len(num) > 0:
            fig, ax = plt.subplots(figsize=(6, 3))
            result[num[0]].head(10).plot(kind="bar", ax=ax)
            st.pyplot(fig)

    elif isinstance(result, pd.Series):
        st.dataframe(result.to_frame())
        fig, ax = plt.subplots(figsize=(6, 3))
        result.head(10).plot(kind="bar", ax=ax)
        st.pyplot(fig)

    else:
        st.write(result)

# ================= MAIN =================
file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

if file:
    df = load_file(file)
    df.columns = df.columns.str.strip()

    # ================= ORIGINAL DATA PREVIEW =================
    st.subheader("📄 Data Preview")
    st.dataframe(df.head(10))
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

    # ================= SIDEBAR FILTER =================
    st.sidebar.header("🔍 Filters")

    filtered_df = df.copy()

    num_cols = df.select_dtypes(include="number").columns
    cat_cols = df.select_dtypes(include="object").columns

    # ONLY NUMERIC FILTER
    if len(num_cols) > 0:
        num_filter = st.sidebar.selectbox("Numeric Column", ["None"] + list(num_cols))
        if num_filter != "None":
            min_val = float(df[num_filter].min())
            max_val = float(df[num_filter].max())
            rng = st.sidebar.slider("Range", min_val, max_val, (min_val, max_val))
            filtered_df = filtered_df[
                (filtered_df[num_filter] >= rng[0]) &
                (filtered_df[num_filter] <= rng[1])
            ]

    # ================= FILTERED DATA PREVIEW =================
    st.subheader("📄 Filtered Data Preview")
    st.dataframe(filtered_df.head(10))
    st.write(f"Filtered Rows: {filtered_df.shape[0]} | Filtered Columns: {filtered_df.shape[1]}")

    # ================= KPI =================
    st.subheader("📌 Key Metrics")

    if len(num_cols) > 0:
        col = num_cols[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Rows", len(filtered_df))
        k2.metric("Mean", round(filtered_df[col].mean(), 2))
        k3.metric("Max", filtered_df[col].max())
        k4.metric("Min", filtered_df[col].min())

    # ================= DASHBOARD =================
    st.subheader("📊 Dashboard")

    chart_type = st.selectbox(
        "Select Chart Type",
        ["None", "Histogram", "Bar Chart", "Pie Chart", "Box Plot", "Line Chart", "Scatter Plot"]
    )

    if chart_type == "None":
        st.info("Please select a chart type")

    elif chart_type == "Histogram" and len(num_cols) > 0:
        col = st.selectbox("Numeric Column", ["None"] + list(num_cols))
        if col != "None":
            fig, ax = plt.subplots()
            filtered_df[col].plot(kind="hist", ax=ax)
            st.pyplot(fig)

    elif chart_type == "Bar Chart" and len(cat_cols) > 0:
        col = st.selectbox("Category Column", ["None"] + list(cat_cols))
        if col != "None":
            fig, ax = plt.subplots()
            filtered_df[col].value_counts().head(10).plot(kind="bar", ax=ax)
            st.pyplot(fig)
        else:
            st.info("Select a category column")

    elif chart_type == "Pie Chart" and len(cat_cols) > 0:
        col = st.selectbox("Category Column", ["None"] + list(cat_cols))
        if col != "None":
            fig, ax = plt.subplots()
            filtered_df[col].value_counts().head(5).plot(kind="pie", autopct="%1.1f%%", ax=ax)
            ax.set_ylabel("")
            st.pyplot(fig)
        else:
            st.info("Select a category column")

    elif chart_type == "Box Plot" and len(num_cols) > 0:
        col = st.selectbox("Numeric Column", ["None"] + list(num_cols))
        if col != "None":
            fig, ax = plt.subplots()
            filtered_df[col].plot(kind="box", ax=ax)
            st.pyplot(fig)

    elif chart_type == "Line Chart" and len(num_cols) > 0:
        col = st.selectbox("Numeric Column", ["None"] + list(num_cols))
        if col != "None":
            fig, ax = plt.subplots()
            filtered_df[col].plot(kind="line", ax=ax)
            st.pyplot(fig)

    elif chart_type == "Scatter Plot" and len(num_cols) > 1:
        x = st.selectbox("X Axis", ["None"] + list(num_cols))
        y = st.selectbox("Y Axis", ["None"] + list(num_cols), index=1)

        if x != "None" and y != "None":
            fig, ax = plt.subplots()
            ax.scatter(filtered_df[x], filtered_df[y])
            st.pyplot(fig)

    # ================= AUTO INSIGHT =================
    st.subheader("🧠 Auto Insights")

    if len(num_cols) > 0:
        col = num_cols[0]
        st.write(f"Average: {round(filtered_df[col].mean(), 2)}")
        st.write(f"Max: {filtered_df[col].max()}")
        st.write(f"Min: {filtered_df[col].min()}")

    if len(cat_cols) > 0 and len(filtered_df) > 0:
        st.write(f"Top category: {filtered_df[cat_cols[0]].value_counts().idxmax()}")

    # ================= INTERACTIVE HEATMAP =================
    st.subheader("📊 Interactive Correlation Heatmap")

    if len(num_cols) > 1:
        selected_cols = st.multiselect(
            "Select columns for heatmap",
            num_cols,
            default=list(num_cols[:5])
        )

        if len(selected_cols) > 1:
            corr = filtered_df[selected_cols].corr()

            fig = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                aspect="auto"
            )

            fig.update_layout(height=500)

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Select at least 2 columns")

    # ================= CHAT =================
    st.subheader("💬 Ask AI")

    question = st.chat_input("Ask anything...")

    if question:
        st.session_state.stop = False

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            result = smart_analysis(question, filtered_df)

            if result is not None:
                render_visual(result)
            else:
                st.warning("⚠️ Using AI (slower)")
                st.write(ask_ai(question))

else:
    st.info("Upload file to start")