import pathlib
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure the current folder is on sys.path so custom_transformer can always be imported
APP_DIR = pathlib.Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import custom_transformer # noqa: E402

# Ensure joblib can always resolve Topskills whether pickled under __main__ or custom_transformer
sys.modules["__main__"].Topskills = custom_transformer.Topskills

st.set_page_config(
    page_title="Data Role & Salary Matcher",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource
def load_bundle():
    # Re-register right before unpickling so Streamlit reruns/wake-ups never lose the reference
    sys.modules["__main__"].Topskills = custom_transformer.Topskills
    bundle_path = APP_DIR / "job_market_matcher_v1.joblib"
    return joblib.load(bundle_path)


bundle = load_bundle()
role_pipeline = bundle["role_pipeline"]
salary_models = bundle["salary_models"]
fallback_tables = bundle["fallback_tables"]

# Extract valid options from the bundle with safe defaults
available_skills = list(
    bundle.get("top_skills")
    or bundle.get("skills_list")
    or getattr(role_pipeline.named_steps.get("skills"), "top_skills_", [])
    or [
        "sql", "python", "excel", "tableau", "power bi", "r", "sas",
        "aws", "azure", "spark", "snowflake", "pandas", "tensorflow",
        "pytorch", "scikit-learn", "hadoop", "java", "c++", "docker",
        "kubernetes", "git", "airflow", "bigquery", "redshift", "databricks",
        "looker", "qlik", "numpy", "matplotlib", "seaborn", "nosql",
        "mongodb", "postgresql", "mysql", "oracle", "go", "scala",
        "linux", "bash", "gcp",
    ]
)

countries_from_table = []
if isinstance(fallback_tables, dict):
    for key in ("country_role_seniority", "country_role", "country"):
        tbl = fallback_tables.get(key)
        if isinstance(tbl, pd.DataFrame) and "job_country" in tbl.columns:
            countries_from_table.extend(tbl["job_country"].dropna().unique().tolist())

available_countries = sorted(
    set(
        bundle.get("countries")
        or countries_from_table
        or ["United States", "United Kingdom", "Canada", "Germany", "India", "Nigeria", "Australia"]
    )
)

# ---------------------------------------------------------------------------
# Sidebar Inputs
# ---------------------------------------------------------------------------
st.sidebar.header("1. Your Profile & Preferences")

default_country_idx = (
    available_countries.index("United States")
    if "United States" in available_countries
    else 0
)
selected_country = st.sidebar.selectbox(
    "Target Country / Market",
    options=available_countries,
    index=default_country_idx,
)

seniority_choice = st.sidebar.radio(
    "Experience Level",
    options=["Junior / Mid-Level", "Senior"],
    index=0,
)
is_senior = seniority_choice == "Senior"

is_remote = st.sidebar.checkbox("Remote / Work from Home role", value=True)

st.sidebar.header("2. Select Your Core Skills")
default_skills = [s for s in ["sql", "python", "pandas"] if s in available_skills]
selected_skills = st.sidebar.multiselect(
    "Choose all skills you use (from top market skills):",
    options=sorted(set(available_skills)),
    default=default_skills,
)

# ---------------------------------------------------------------------------
# Header & Methodology Note
# ---------------------------------------------------------------------------
st.title("🎯 Data Role & Salary Matcher")
st.write(
    "Select your technical skills, target market, and seniority level to see "
    "**which data job postings most closely resemble your profile** and "
    "typical advertised annual compensation ranges."
)

st.info(
    "**Methodology & Transparency Note:** Predictions are trained on **2023 global job postings** "
    "(`lukebarousse/data_jobs`). Because employers often ask for overlapping tools (like SQL and Python) "
    "across different titles, this tool shows your **Top 3 closest role matches** "
    "(78.9% top-3 validation accuracy) and **25th–75th percentile salary bands** rather than single-point guarantees."
)

if not selected_skills:
    st.warning("Select at least one skill in the sidebar to generate role matches and salary estimates.")
    st.stop()

# ---------------------------------------------------------------------------
# Role Classification (Top 3 Matches)
# ---------------------------------------------------------------------------
skills_input = [selected_skills]
try:
    probs = role_pipeline.predict_proba(skills_input)[0]
except Exception:
    # Fallback if the pipeline expects a DataFrame column
    input_df = pd.DataFrame({"job_skills": [selected_skills]})
    probs = role_pipeline.predict_proba(input_df)[0]

classes = np.array(role_pipeline.classes_)
top_indices = np.argsort(probs)[::-1][:3]
top_roles = [(classes[i], float(probs[i])) for i in top_indices]

# ---------------------------------------------------------------------------
# Helper: Hierarchical Salary Lookup
# ---------------------------------------------------------------------------
def estimate_salary(role_name: str, country: str, senior_flag: bool, remote_flag: bool):
    low_est = mid_est = high_est = None
    sample_desc = "Global benchmark"

    # Attempt model prediction if salary_models is a dict of quantile regressors
    if isinstance(salary_models, dict) and {"p25", "p50", "p75"}.issubset(salary_models.keys()):
        try:
            row = pd.DataFrame(
                [
                    {
                        "job_country": country,
                        "job_title_short": role_name,
                        "is_senior": int(senior_flag),
                        "job_work_from_home": int(remote_flag),
                    }
                ]
            )
            low_est = float(salary_models["p25"].predict(row)[0])
            mid_est = float(salary_models["p50"].predict(row)[0])
            high_est = float(salary_models["p75"].predict(row)[0])
            sample_desc = f"{country} ({'Senior' if senior_flag else 'Junior/Mid'}, {'Remote' if remote_flag else 'On-site'})"
        except Exception:
            pass

    # Hierarchical fallback tables if model prediction wasn't applicable
    if mid_est is None and isinstance(fallback_tables, dict):
        senior_val = "Senior" if senior_flag else "Junior/Mid"
        for tbl_key, cols in [
            ("country_role_seniority", {"job_country": country, "job_title_short": role_name, "seniority": senior_val}),
            ("country_role", {"job_country": country, "job_title_short": role_name}),
            ("global_role_seniority", {"job_title_short": role_name, "seniority": senior_val}),
            ("global_role", {"job_title_short": role_name}),
        ]:
            tbl = fallback_tables.get(tbl_key)
            if isinstance(tbl, pd.DataFrame) and not tbl.empty:
                mask = pd.Series(True, index=tbl.index)
                for col, val in cols.items():
                    if col in tbl.columns:
                        mask &= tbl[col].astype(str) == str(val)
                match = tbl[mask]
                if not match.empty:
                    r = match.iloc[0]
                    low_est = float(r.get("p25", r.get("q25", r.get("low", 0))))
                    mid_est = float(r.get("p50", r.get("median", r.get("mid", 0))))
                    high_est = float(r.get("p75", r.get("q75", r.get("high", 0))))
                    n_obs = int(r["count"]) if "count" in r else None
                    count_txt = f" (n = {n_obs} postings)" if n_obs is not None else ""
                    sample_desc = f"{tbl_key.replace('_', ' ').title()}{count_txt}"
                    break

    return low_est, mid_est, high_est, sample_desc


# ---------------------------------------------------------------------------
# Main Results Layout (slightly wider right column so metrics never clip)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1, 1.15], gap="large")

with left_col:
    st.subheader("🎯 Top 3 Closest Role Matches")
    st.caption("Relative alignment scores across 7 core data role families.")

    for rank, (role_name, score) in enumerate(top_roles, start=1):
        pct = int(round(score * 100))
        st.markdown(f"**#{rank} — {role_name}** ({pct}% relative match score)")
        st.progress(min(max(score, 0.0), 1.0))

    with st.expander("Why are multiple roles shown?"):
        st.write(
            "Core tools like SQL, Python, and Excel overlap heavily across Data Analysts, "
            "Data Scientists, and Data Engineers. Showing the top 3 matches gives a more "
            "realistic view of adjacent roles you can target."
        )

with right_col:
    st.subheader("💰 Estimated Annual Salary Band (USD)")
    benchmark_options = [r for r, _ in top_roles]
    selected_role_for_salary = st.selectbox(
        "Benchmark salary for role:",
        options=benchmark_options,
        index=0,
    )

    low_est, mid_est, high_est, sample_desc = estimate_salary(
        selected_role_for_salary, selected_country, is_senior, is_remote
    )

    if mid_est is not None and mid_est > 0:
        m1, m2, m3 = st.columns(3)
        m1.metric("25th Pct", f"${low_est:,.0f}")
        m2.metric("Median", f"${mid_est:,.0f}")
        m3.metric("75th Pct", f"${high_est:,.0f}")
        st.caption(f"Reference sample: {sample_desc}")
    else:
        st.info("No salary benchmark available for this exact combination yet.")
