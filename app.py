import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import re

st.set_page_config(page_title="Student Spending Insights", layout="wide")
st.title("🎓 Student Spending Insights — AI-Powered Dashboard")

uploaded_file = st.file_uploader("📂 Upload your Student Spending CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    st.warning("⚠️ Please upload your dataset to continue.")
    st.stop()

def extract_number(value):
    if pd.isna(value):
        return np.nan
    value = str(value).lower().replace(",", "").replace("rs", "").replace("₹", "")
    match = re.search(r"(\d+(\.\d+)?)", value)
    if match:
        num = float(match.group(1))
        if "k" in value:
            num *= 1000
        return num
    return np.nan

potential_spend_cols = [c for c in df.columns if any(
    kw in c.lower() for kw in ["spend", "amount", "save", "allowance"]
)]

df_numeric = df.copy()
for col in potential_spend_cols:
    df_numeric[col] = df[col].apply(extract_number)
    df_numeric[col] = df_numeric[col].apply(lambda x: np.nan if x and x > 100000 else x)

for col in df.columns:
    if "gender" in col.lower():
        df_numeric["Gender"] = df[col].str.strip().str.title()
    if "living" in col.lower():
        df_numeric["Living Situation"] = df[col].str.strip().str.title()

numeric_cols = [col for col in df_numeric.columns if df_numeric[col].dtype in [int, float, np.float64, np.int64]]

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview", "👫 Demographics", "📈 Visuals", "📉 Correlations", "🤖 AI Insights", "📂 Data"
])

with tab1:
    st.subheader("💡 Key Insights")
    col1, col2, col3 = st.columns(3)
    avg_allowance = df_numeric[[c for c in numeric_cols if "allowance" in c.lower()]].mean().mean()
    avg_spending = df_numeric[[c for c in numeric_cols if "spend" in c.lower()]].mean().mean()
    avg_saving = df_numeric[[c for c in numeric_cols if "save" in c.lower()]].mean().mean()
    col1.metric("📥 Avg Monthly Allowance", f"₹{avg_allowance:,.2f}" if pd.notna(avg_allowance) else "N/A")
    col2.metric("💸 Avg Monthly Spending", f"₹{avg_spending:,.2f}" if pd.notna(avg_spending) else "N/A")
    col3.metric("💰 Avg Monthly Savings", f"₹{avg_saving:,.2f}" if pd.notna(avg_saving) else "N/A")
    st.markdown("---")
    if avg_allowance and avg_spending:
        spend_ratio = (avg_spending / avg_allowance) * 100 if avg_allowance else 0
        save_ratio = (avg_saving / avg_allowance) * 100 if avg_allowance else 0
        st.write(
            f"💬 **Insight:** Students spend about **{spend_ratio:.1f}%** of their allowance "
            f"and save around **{save_ratio:.1f}%** on average."
        )

with tab2:
    st.subheader("👫 Spending by Gender & Living Situation")
    spend_cols = [c for c in numeric_cols if "spend" in c.lower()]
    if "Gender" in df_numeric.columns and spend_cols:
        avg_gender = df_numeric.groupby("Gender")[spend_cols].mean().mean(axis=1).reset_index(name="Average Spending")
        fig_gender = px.bar(avg_gender, x="Gender", y="Average Spending", color="Gender",
                            title="Average Spending by Gender", text_auto=True)
        st.plotly_chart(fig_gender, use_container_width=True)
    if "Living Situation" in df_numeric.columns and spend_cols:
        avg_living = df_numeric.groupby("Living Situation")[spend_cols].mean().mean(axis=1).reset_index(name="Average Spending")
        fig_living = px.bar(avg_living, x="Living Situation", y="Average Spending", color="Living Situation",
                            title="Average Spending by Living Situation", text_auto=True)
        st.plotly_chart(fig_living, use_container_width=True)

with tab3:
    st.subheader("📊 Visual Analytics")
    if spend_cols:
        spend_means = df_numeric[spend_cols].mean().sort_values(ascending=False)
        fig_spend = px.bar(x=spend_means.index, y=spend_means.values, color=spend_means.values,
                           title="Average Monthly Spending Breakdown", labels={"x": "Category", "y": "Average Amount (₹)"})
        st.plotly_chart(fig_spend, use_container_width=True)
        fig_box = px.box(df_numeric, y=spend_cols[0], points="all",
                         title=f"Distribution of {spend_cols[0]} Responses")
        st.plotly_chart(fig_box, use_container_width=True)
    if avg_allowance and avg_spending and avg_saving:
        df_ratio = pd.DataFrame({
            "Category": ["Allowance", "Spending", "Savings"],
            "Amount": [avg_allowance, avg_spending, avg_saving]
        })
        fig_pie = px.pie(df_ratio, values="Amount", names="Category", hole=0.4,
                         title="Overall Financial Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)

with tab4:
    st.subheader("📉 Correlation Insights")
    df_corr = df_numeric[potential_spend_cols].corr()
    if not df_corr.empty:
        fig_corr = px.imshow(df_corr, text_auto=True, aspect="auto", color_continuous_scale="Viridis",
                             title="Correlation Matrix of Financial Variables")
        st.plotly_chart(fig_corr, use_container_width=True)

with tab5:
    st.subheader("🤖 AI-Generated Insights")
    insights = []
    if avg_allowance and avg_spending:
        if avg_spending > avg_allowance:
            insights.append("Students appear to be overspending beyond their allowance limits.")
        elif avg_spending > 0.8 * avg_allowance:
            insights.append("Most students spend a large share of their allowance, indicating limited savings behavior.")
        else:
            insights.append("Students maintain a healthy balance between spending and saving.")
    if avg_saving and avg_spending:
        ratio = avg_saving / avg_spending
        if ratio > 1:
            insights.append("Students tend to save more than they spend, reflecting strong financial discipline.")
        elif ratio > 0.5:
            insights.append("Students save around half their spending, showing moderate budgeting habits.")
        else:
            insights.append("Students struggle to save, spending most of their available money each month.")
    if "Gender" in df_numeric.columns and spend_cols:
        gender_spend = df_numeric.groupby("Gender")[spend_cols].mean().mean(axis=1)
        if gender_spend.max() > gender_spend.min():
            top_gender = gender_spend.idxmax()
            diff = gender_spend.max() - gender_spend.min()
            insights.append(f"{top_gender} students spend on average ₹{diff:.0f} more per month than others.")
    if "Living Situation" in df_numeric.columns and spend_cols:
        living_spend = df_numeric.groupby("Living Situation")[spend_cols].mean().mean(axis=1)
        top_living = living_spend.idxmax()
        diff = living_spend.max() - living_spend.min()
        insights.append(f"Students living in **{top_living}** environments spend about ₹{diff:.0f} more monthly.")
    if df_numeric[potential_spend_cols].corr().shape[0] >= 2:
        df_corr = df_numeric[potential_spend_cols].corr()
        top_corr = df_corr.unstack().sort_values(ascending=False)
        top_corr = top_corr[top_corr < 0.999].head(1)
        if not top_corr.empty:
            col1, col2 = top_corr.index[0]
            val = top_corr.values[0]
            insights.append(f"There is a strong positive relationship ({val:.2f}) between **{col1}** and **{col2}**, suggesting higher allowance leads to higher spending.")
    if insights:
        for i, insight in enumerate(insights, 1):
            st.markdown(f"**{i}.** {insight}")
    else:
        st.info("No AI insights could be generated — please ensure numeric columns exist.")

with tab6:
    st.subheader("📂 Cleaned Dataset Preview")
    st.dataframe(df_numeric, use_container_width=True, height=400)
    csv = df_numeric.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Cleaned Dataset", csv, "cleaned_student_spending.csv", "text/csv")

st.markdown(
    """
    <style>
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: transparent;
        color: #AAAAAA;
        text-align: center;
        font-size: 16px;
        padding: 8px 0;
    }
    </style>
    <div class='footer'>
        Built with ❤️ by <b>Rishabh Jain</b> — AI-Powered Streamlit Edition
    </div>
    """,
    unsafe_allow_html=True
)