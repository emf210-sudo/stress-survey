"""Rutgers Student Stress Study - IE 320 group project web app.

Tab 1: 10-question survey -> saved to the dataset -> instant classification.
Tab 2: live statistical analysis of all responses collected so far.
"""
import datetime as dt
import os

import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

import analysis as an

st.set_page_config(page_title="Rutgers Student Stress Study", page_icon="📊", layout="wide")

LOCAL_CSV = "responses.csv"  # used automatically if Google Sheets isn't configured
SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


# ==========================================================================
# Storage: Google Sheets (deployed) with local CSV fallback (testing)
# ==========================================================================
def sheets_configured() -> bool:
    try:
        return "gcp_service_account" in st.secrets and "sheet_url" in st.secrets
    except Exception:
        return False


@st.cache_resource
def get_worksheet():
    import gspread
    from google.oauth2.service_account import Credentials

    creds = Credentials.from_service_account_info(
        dict(st.secrets["gcp_service_account"]), scopes=SCOPES
    )
    ws = gspread.authorize(creds).open_by_url(st.secrets["sheet_url"]).sheet1
    if not ws.row_values(1):
        ws.insert_row(an.HEADERS, 1)
    return ws


def save_response(row: dict) -> None:
    values = [row[h] for h in an.HEADERS]
    if sheets_configured():
        get_worksheet().append_row(values, value_input_option="USER_ENTERED")
    else:
        pd.DataFrame([values], columns=an.HEADERS).to_csv(
            LOCAL_CSV, mode="a", header=not os.path.exists(LOCAL_CSV), index=False
        )


@st.cache_data(ttl=20)
def load_data() -> pd.DataFrame:
    if sheets_configured():
        df = pd.DataFrame(get_worksheet().get_all_records())
    elif os.path.exists(LOCAL_CSV):
        df = pd.read_csv(LOCAL_CSV)
    else:
        return pd.DataFrame(columns=an.HEADERS)
    if df.empty:
        return pd.DataFrame(columns=an.HEADERS)
    for c in an.NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=an.NUMERIC_COLS + ["school"]).reset_index(drop=True)


# ==========================================================================
# Tab 1: Survey
# ==========================================================================
def survey_tab():
    st.header("Student Stress Survey")
    st.write(
        "This short survey is part of a Rutgers IE 320 (Engineering Statistics) class project "
        "on student stress. It takes about 2 minutes. Responses are **anonymous** and "
        "**voluntary**; no names or contact information are collected."
    )

    if "result" in st.session_state:
        r = st.session_state["result"]
        st.subheader("Your result")
        if r["classification"] == "Under Stress":
            st.error(f"### Classification: Under Stress  \nStress score: **{r['score']} / 100**")
            st.caption(
                "If stress is weighing on you, Rutgers Counseling, ADAP & Psychiatric Services "
                "(CAPS) offers support to students."
            )
        else:
            st.success(f"### Classification: Stress-Free  \nStress score: **{r['score']} / 100**")
        st.caption(
            f"Classification rule: stress score of {an.CUTOFF:.0f} or higher = Under Stress. "
            "This is a class-project screening tool, not a medical or psychological diagnosis."
        )
        st.info("Thank you! Your response has been recorded.")
        if st.button("Submit another response"):
            del st.session_state["result"]
            st.rerun()
        return

    likert = [1, 2, 3, 4, 5]
    with st.form("survey_form"):
        school = st.selectbox(
            "1. Which Rutgers school are you primarily enrolled in?",
            an.SCHOOLS, index=None, placeholder="Select your school",
        )
        sleep = st.number_input("2. On average, how many hours do you sleep per night?",
                                0.0, 24.0, 7.0, 0.5)
        study = st.number_input("3. How many hours per week do you spend studying or on "
                                "coursework outside of class?", 0.0, 100.0, 15.0, 1.0)
        work = st.number_input("4. How many hours per week do you work at a paid job?",
                               0.0, 80.0, 0.0, 1.0)
        exercise = st.number_input("5. How many hours per week do you exercise or do "
                                   "physical activity?", 0.0, 40.0, 3.0, 0.5)

        st.markdown("**For questions 6, 7, 9 and 10: 1 = Not at all, 5 = Extremely**")
        overwhelmed = st.radio("6. In the past month, how often have you felt overwhelmed by "
                               "your responsibilities?", likert, index=None, horizontal=True)
        anxious = st.radio("7. In the past month, how often have you felt anxious or on edge?",
                           likert, index=None, horizontal=True)
        overall = st.radio("8. Overall, how stressed have you felt in the past month? "
                           "(1 = not at all stressed, 10 = extremely stressed)",
                           list(range(1, 11)), index=None, horizontal=True)
        financial = st.radio("9. How much do financial concerns (tuition, rent, expenses) "
                             "worry you?", likert, index=None, horizontal=True)
        personal = st.radio("10. How much pressure do you feel from relationships or personal "
                            "responsibilities (family, friends, commuting, caregiving)?",
                            likert, index=None, horizontal=True)
        submitted = st.form_submit_button("Submit")

    if submitted:
        if None in (school, overwhelmed, anxious, overall, financial, personal):
            st.warning("Please answer every question before submitting.")
            return
        score = an.compute_score(overwhelmed, anxious, overall)
        label = an.classify(score)
        row = {
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "school": school, "sleep_hours": sleep, "study_hours": study,
            "work_hours": work, "exercise_hours": exercise,
            "overwhelmed": overwhelmed, "anxious": anxious, "overall_stress": overall,
            "financial_worry": financial, "personal_pressure": personal,
            "stress_score": score, "classification": label,
        }
        try:
            save_response(row)
        except Exception as e:  # keep the student's result visible even if saving fails
            st.error(f"Could not save your response: {e}")
            return
        load_data.clear()
        st.session_state["result"] = {"score": score, "classification": label}
        st.rerun()


# ==========================================================================
# Tab 2: Analysis
# ==========================================================================
def fmt_p(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def verdict(p: float) -> str:
    return ("**statistically significant**" if p < an.ALPHA
            else "**not statistically significant**") + f" at α = {an.ALPHA}"


def analysis_tab():
    st.header("Results & Statistical Analysis")
    df = load_data()
    if len(df) < 5:
        st.info("Not enough responses yet. Results appear here once at least 5 surveys "
                "have been submitted.")
        return

    # ---- data collection progress ------------------------------------------------
    counts = df["school"].value_counts().reindex(an.SCHOOLS, fill_value=0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total responses", len(df), help="Target: at least 150 for the Exam II option")
    c2.metric("Schools represented", int((counts > 0).sum()))
    c3.metric("Mean stress score", f"{df['stress_score'].mean():.1f}")
    c4.metric("% Under Stress", f"{100 * (df['classification'] == 'Under Stress').mean():.0f}%")
    with st.expander("Data collection progress (target: 30+ per school)"):
        for school, n in counts.items():
            st.progress(min(n / 30, 1.0), text=f"{school}: {n} responses")

    # ---- RQ1 -----------------------------------------------------------------------
    st.subheader("1. Overall stress level")
    m, lo, hi = an.mean_ci(df["stress_score"])
    st.write(
        f"Point estimate of mean stress score (0-100): **{m:.2f}**, with a "
        f"**95% confidence interval of ({lo:.2f}, {hi:.2f})** (t-interval, n = {len(df)})."
    )
    fig = px.histogram(df, x="stress_score", nbins=20, title="Distribution of stress scores",
                       labels={"stress_score": "Stress score (0-100)"})
    fig.add_vline(x=an.CUTOFF, line_dash="dash", annotation_text="Under Stress cutoff")
    st.plotly_chart(fig, use_container_width=True)

    # ---- RQ2 / RQ5 -------------------------------------------------------------------
    st.subheader("2. Do stress levels differ by school?")
    st.dataframe(an.school_summary(df), use_container_width=True, hide_index=True)
    st.plotly_chart(
        px.box(df, x="school", y="stress_score", points="all", color="school",
               title="Stress score by school", labels={"stress_score": "Stress score", "school": ""})
        .update_layout(showlegend=False),
        use_container_width=True,
    )
    res = an.anova_block(df)
    if res is None:
        st.info("At least two schools with 2+ responses are needed for the ANOVA.")
    else:
        st.markdown("**One-way ANOVA**  \n"
                    "H₀: mean stress is equal across all schools; H₁: at least one school's mean differs.")
        st.write(
            f"F({res['df_between']}, {res['df_within']}) = **{res['F']:.3f}**, "
            f"p = **{fmt_p(res['p'])}**, η² = {res['eta_sq']:.3f}. "
            f"The difference between schools is {verdict(res['p'])}."
        )
        a1, a2, a3 = st.columns(3)
        a1.metric("Levene's test p (equal variances)", fmt_p(res["levene_p"]))
        a2.metric("Shapiro-Wilk p (residual normality)",
                  "n/a" if pd.isna(res["shapiro_p"]) else fmt_p(res["shapiro_p"]))
        a3.metric("Kruskal-Wallis p (non-parametric check)", fmt_p(res["kruskal_p"]))
        st.caption("If Levene's or Shapiro-Wilk p-values are below 0.05, an ANOVA assumption may "
                   "be violated; the Kruskal-Wallis test is the robust alternative.")
        if res["p"] < an.ALPHA:
            st.markdown("**Tukey HSD post-hoc comparisons** (which schools differ?)")
            st.dataframe(an.tukey_table(df), use_container_width=True, hide_index=True)

    # ---- RQ3 -------------------------------------------------------------------------
    st.subheader("3. Which factors contribute most to stress?")
    model, _ = an.raw_regression(df)
    if model is None:
        st.info("More responses are needed to fit the regression model.")
    else:
        st.markdown("**Multiple linear regression:** stress score on sleep, study, work, exercise, "
                    "financial worry, and personal pressure.")
        r1, r2, r3 = st.columns(3)
        r1.metric("R²", f"{model.rsquared:.3f}")
        r2.metric("Adjusted R²", f"{model.rsquared_adj:.3f}")
        r3.metric("Overall F-test p-value", fmt_p(model.f_pvalue))
        st.dataframe(an.regression_table(model), use_container_width=True)
        betas = an.std_betas(df).sort_values(key=abs)
        if not betas.empty:
            bfig = px.bar(betas, orientation="h", labels={"value": "Standardized coefficient", "index": ""},
                          title="Relative strength of each factor (standardized coefficients)")
            bfig.update_layout(showlegend=False)
            st.plotly_chart(bfig, use_container_width=True)
            top = betas.abs().idxmax()
            st.write(f"Strongest predictor in the sample: **{top}** "
                     f"(standardized coefficient {betas[top]:+.2f}).")

    # ---- RQ4 -------------------------------------------------------------------------
    st.subheader("4. Do the factors differ by school?")
    heat = an.betas_by_school(df)
    if heat.empty:
        st.info("Each school needs at least 15 responses for a school-level regression.")
    else:
        hfig = px.imshow(heat, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                         aspect="auto", title="Standardized coefficients within each school")
        st.plotly_chart(hfig, use_container_width=True)
    it = an.interaction_test(df)
    if it is not None:
        st.write(
            f"**Interaction F-test** (do factor effects differ by school?): "
            f"F({it['df_num']}, {it['df_den']}) = {it['F']:.3f}, p = {fmt_p(it['p'])}. "
            f"Differences in factor effects between schools are {verdict(it['p'])}."
        )

    # ---- Explore ---------------------------------------------------------------------
    st.subheader("Explore a factor")
    factor = st.selectbox("Factor", list(an.FACTORS), format_func=lambda k: an.FACTORS[k])
    try:
        sfig = px.scatter(df, x=factor, y="stress_score", color="school", trendline="ols",
                          labels={factor: an.FACTORS[factor], "stress_score": "Stress score"})
    except Exception:
        sfig = px.scatter(df, x=factor, y="stress_score", color="school")
    st.plotly_chart(sfig, use_container_width=True)
    r, p = stats.pearsonr(df[factor], df["stress_score"])
    st.write(f"Pearson correlation with stress score: r = **{r:+.3f}**, p = {fmt_p(p)}.")

    st.download_button("Download dataset (CSV)", df.to_csv(index=False).encode(),
                       "stress_survey_data.csv", "text/csv")


# ==========================================================================
tab1, tab2 = st.tabs(["📝 Take the Survey", "📊 Results & Analysis"])
with tab1:
    survey_tab()
with tab2:
    analysis_tab()
if not sheets_configured():
    st.sidebar.warning("Testing mode: saving to a local CSV. Configure Google Sheets before "
                       "deploying (see README).")
