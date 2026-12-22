import pathlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import sys
import custom_transformer

@st.cache_resource
def load_bundle():
    sys.modules["__main__"].Topskills = custom_transformer.Topskills
    bundle_path = pathlib.Path(__file__).parent / "job_market_matcher_v1.joblib"
    return joblib.load(bundle_path)

st.set_page_config(
    page_title="Data Role & Salary Matcher",
    page_icon="📊",
    layout="wide",
)

LOW_SAMPLE_THRESHOLD = 30


# 1. Load model bundle once and cache it across user sessions
@st.cache_resource
def load_bundle():
    bundle_path = pathlib.Path(__file__).parent / "job_market_matcher_v1.joblib"
    return joblib.load(bundle_path)


bundle = load_bundle()
role_pipeline = bundle["role_pipeline"]
salary_models = bundle["salary_models"]
fallback_tables = bundle["fallback_tables"]
region_map = bundle["region_map"]
pooled_countries = bundle["pooled_countries"]
ui_skills = bundle["ui_skills"]


def fmt_salary(x):
    """Format a salary compactly (e.g. 149321 -> $149k) so it fits narrow columns."""
    return f"${x / 1000:,.0f}k"


# Helper function to look up empirical fallback range + sample size
def get_empirical_fallback(country, role, is_senior):
    # Level 1: Exact Country + Role + Seniority
    df1 = fallback_tables["country_role_seniority"]
    m1 = df1[
        (df1["job_country"] == country)
        & (df1["role_family"] == role)
        & (df1["is_senior"] == is_senior)
    ]
    if not m1.empty:
        row = m1.iloc[0]
        return (
            row["p25"],
            row["p50"],
            row["p75"],
            int(row["n"]),
            f"{country} ({'Senior' if is_senior else 'Standard'} {role})",
        )

    # Level 2: Country + Role (all levels combined)
    df2 = fallback_tables["country_role"]
    m2 = df2[(df2["job_country"] == country) & (df2["role_family"] == role)]
    if not m2.empty:
        row = m2.iloc[0]
        return row["p25"], row["p50"], row["p75"], int(row["n"]), f"{country} ({role}, all levels)"

    # Level 3: Broad Region + Role
    region = region_map.get(country, "Other / Global")
    df3 = fallback_tables["region_role"]
    m3 = df3[(df3["region"] == region) & (df3["role_family"] == role)]
    if not m3.empty:
        row = m3.iloc[0]
        return row["p25"], row["p50"], row["p75"], int(row["n"]), f"{region} region ({role})"

    # Level 4: Global + Role
    df4 = fallback_tables["global_role"]
    m4 = df4[df4["role_family"] == role]
    if not m4.empty:
        row = m4.iloc[0]
        return row["p25"], row["p50"], row["p75"], int(row["n"]), f"Global benchmark ({role})"

    return None


# --- UI HEADER ---
st.title("📊 Data Role & Salary Market Matcher")
st.markdown(
    "Select your technical skills, target market, and seniority level to see **which data job postings "
    "most closely resemble your profile** and typical advertised annual compensation ranges."
)

st.info(
    "**Methodology & Transparency Note:** Predictions are trained on **2023 global job postings** "
    "(`lukebarousse/data_jobs`). Because employers often ask for overlapping tools (like SQL and Python) across "
    "different titles, this tool shows your **Top 3 closest role matches** (78.9% top-3 validation accuracy) and "
    "**25th–75th percentile salary bands** rather than single-point guarantees."
)

# --- SIDEBAR INPUTS ---
st.sidebar.header("1. Your Profile & Preferences")

country_options = sorted(list(set(pooled_countries + list(region_map.keys())))) + ["Other / Country Not Listed"]
default_idx = country_options.index("United States") if "United States" in country_options else 0
selected_country = st.sidebar.selectbox("Target Country / Market", country_options, index=default_idx)

seniority_label = st.sidebar.radio(
    "Experience Level",
    options=["Junior / Mid-Level", "Senior"],
    index=0,
)
is_senior = 1 if seniority_label == "Senior" else 0

is_remote_toggle = st.sidebar.checkbox("Remote / Work from Home role", value=False)
is_remote = 1 if is_remote_toggle else 0

st.sidebar.header("2. Select Your Core Skills")
selected_skills = st.sidebar.multiselect(
    "Choose all skills you use (from top 40 market skills):",
    options=ui_skills,
    default=[s for s in ["sql", "python", "excel"] if s in ui_skills],
)

# --- MAIN PREDICTION AREA ---
if not selected_skills:
    st.warning("👈 Select at least one skill in the left sidebar to generate role matches and salary benchmarks.")
    st.stop()

# 1. Role Match Prediction (Top 3)
role_input = pd.DataFrame({"skills_list": [selected_skills]})
proba = role_pipeline.predict_proba(role_input)[0]
classes = role_pipeline.classes_

top3_indices = np.argsort(proba)[::-1][:3]
top_role = classes[top3_indices[0]]

col1, col2 = st.columns([1.15, 1])

with col1:
    st.subheader("🎯 Top 3 Closest Role Matches")
    st.caption(
        "Relative alignment scores across 7 core data role families (balanced across frequent and niche titles)."
    )

    for rank, idx in enumerate(top3_indices, start=1):
        role_name = classes[idx]
        score = float(proba[idx])
        st.markdown(f"**#{rank} — {role_name}** (`{score:.0%}` relative match score)")
        st.progress(min(max(score, 0.0), 1.0))

    # Explain why the top-3 scores don't add up to 100%
    remainder = max(0.0, 1 - float(proba[top3_indices].sum()))
    st.caption(f"The remaining {remainder:.0%} is spread across the other {len(classes) - 3} role families.")

    with st.expander("Why are multiple roles shown?"):
        st.write(
            "Core tools like **SQL, Python, Excel, and Tableau** appear across Data Analyst, Business Analyst, "
            "and Data Scientist ads. Evaluating top-3 alignment captures adjacent career paths that single-label "
            "classifiers miss."
        )

# 2. Salary Estimation
with col2:
    st.subheader("💰 Estimated Annual Salary Band (USD)")

    # Allow user to benchmark salary for any of their top 3 matched roles
    salary_role = st.selectbox(
        "Benchmark salary for role:",
        options=[classes[i] for i in top3_indices],
        index=0,
    )

    has_enough_country_data = selected_country in pooled_countries
    fallback_result = get_empirical_fallback(selected_country, salary_role, is_senior)

    if has_enough_country_data:
        country_for_model = selected_country
        sal_input = pd.DataFrame(
            {
                "role_family": [salary_role],
                "country_grouped": [country_for_model],
                "is_senior": [is_senior],
                "is_remote": [is_remote],
                "skills_list": [selected_skills],
            }
        )

        p25 = float(salary_models["p25"].predict(sal_input)[0])
        p50 = float(salary_models["p50"].predict(sal_input)[0])
        p75 = float(salary_models["p75"].predict(sal_input)[0])

        # Ensure monotonic ordering (p25 <= p50 <= p75)
        low_est, mid_est, high_est = sorted([p25, p50, p75])

        m1, m2, m3 = st.columns(3)
        m1.metric("Low (25th)", fmt_salary(low_est))
        m2.metric("Median", fmt_salary(mid_est))
        m3.metric("High (75th)", fmt_salary(high_est))

        if fallback_result:
            _, _, _, sample_n, basis_label = fallback_result

            if sample_n < LOW_SAMPLE_THRESHOLD:
                st.warning(
                    f"Only {sample_n} postings match this exact profile, so treat this band as rough."
                )

            st.caption(
                f"Model estimate for **{selected_country}** ({seniority_label}, "
                f"{'Remote' if is_remote else 'On-site/Hybrid'}). "
                f"Raw comparison group: **{basis_label}**, `n = {sample_n:,}` postings. "
                "Salaries are advertised USD figures."
            )
    else:
        st.warning(
            f"**Insufficient local salary data for {selected_country}:** Fewer than {LOW_SAMPLE_THRESHOLD} postings "
            "in this dataset reported annual USD salaries for this market, so the ML regressor will not "
            "extrapolate local pay."
        )
        if fallback_result:
            fb_p25, fb_p50, fb_p75, fb_n, fb_label = fallback_result
            st.markdown(f"**Showing broader market benchmark ({fb_label}, `n = {fb_n:,}` postings):**")

            if fb_n < LOW_SAMPLE_THRESHOLD:
                st.warning(f"Only {fb_n} postings in this benchmark, so treat it as rough.")

            m1, m2, m3 = st.columns(3)
            m1.metric("Low (25th)", fmt_salary(fb_p25))
            m2.metric("Median", fmt_salary(fb_p50))
            m3.metric("High (75th)", fmt_salary(fb_p75))

st.divider()
st.caption(
    "Built with Python, scikit-learn (Quantile Gradient Boosting & Balanced Logistic Regression), and Streamlit • "
    "Data source: 2023 Data Jobs Dataset (deduplicated, extreme 1%/99% outliers clipped)."
)
