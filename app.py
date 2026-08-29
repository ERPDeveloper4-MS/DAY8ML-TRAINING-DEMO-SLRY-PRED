"""
app.py
------
STEP 10 (application code) and STEP 12 (final prediction system) of the
Data Science Salary Prediction assignment.

A single-file Streamlit web app that loads the pickled model produced by
train_model.py and turns it into an interactive salary predictor.

HOW TO RUN
    1.  python train_model.py      <- only needed once, writes models/*.pkl
    2.  streamlit run app.py       <- opens http://localhost:8501 in a browser

WHAT IT DOES
    * sidebar form  -> collects the 8 raw inputs the model was trained on
    * Tab 1         -> the prediction itself + real salaries of similar people
    * Tab 2         -> the model scores, straight out of models/model_meta.pkl
    * Tab 3         -> a small explorer over the dataset

IMPORTANT
    No feature engineering is written in this file. It imports the very same
    features.engineer_features() that train_model.py used, so the row the user
    types in is built exactly like the training rows (no train/serve skew).
"""

import os

import joblib
import pandas as pd
import streamlit as st

import features as F

# --------------------------------------------------------------------------
# Streamlit changed how you ask a widget to fill its container.
#   old (<= 1.4x) : use_container_width=True
#   new (>= 1.49) : width="stretch"      - the old name warns on every call
# Passing the wrong one either raises TypeError or floods the log with
# deprecation notices, so the correct keyword is worked out once, here, and
# splatted into every call as **STRETCH.
# --------------------------------------------------------------------------
try:
    _SL_VER = tuple(int(p) for p in st.__version__.split(".")[:2])
except Exception:                       # unparseable version string
    _SL_VER = (0, 0)

STRETCH = {"width": "stretch"} if _SL_VER >= (1, 49) else {"use_container_width": True}

# --------------------------------------------------------------------------
# File locations (flat project - everything sits next to this file)
# --------------------------------------------------------------------------
MODEL_PATH = os.path.join("models", "salary_model.pkl")
META_PATH = os.path.join("models", "model_meta.pkl")
DATA_PATH = "ds_salaries.csv"


IMAGE_DIR = "images"

st.set_page_config(
    page_title="Data Science Salary Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================================
# LOOK AND FEEL
# ==========================================================================
# The light and dark palettes themselves live in .streamlit/config.toml, which
# is the supported way to theme a Streamlit app - every widget picks them up.
# The CSS below only adds the few things config.toml cannot express: card
# framing for the metrics, tighter heading rhythm, and a styled tab bar.
#
# Every colour here is written as a Streamlit theme variable (var(--...)), NOT
# as a fixed hex value, so the same CSS is correct in both themes.
CUSTOM_CSS = """
<style>
  /* ---- headings ------------------------------------------------------ */
  h1 { font-weight: 700 !important; letter-spacing: -.02em; }
  h2, h3 { font-weight: 600 !important; letter-spacing: -.01em; }

  /* ---- metric cards -------------------------------------------------- */
  div[data-testid="stMetric"] {
      background: var(--secondary-background-color);
      border: 1px solid var(--border-color, rgba(128,128,128,.25));
      border-radius: .5rem;
      padding: .85rem 1rem;
  }
  div[data-testid="stMetric"] label p {
      font-size: .74rem !important;
      text-transform: uppercase;
      letter-spacing: .07em;
      opacity: .72;
  }
  div[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }

  /* ---- the headline prediction, made unmistakable -------------------- */
  .hero div[data-testid="stMetric"] {
      border-color: var(--primary-color);
      border-width: 2px;
  }
  .hero div[data-testid="stMetricValue"] { color: var(--primary-color); }

  /* ---- tab bar ------------------------------------------------------- */
  button[data-baseweb="tab"] { font-weight: 600; }

  /* ---- insight block under each EDA chart ---------------------------- */
  .insight {
      border-left: 3px solid var(--primary-color);
      background: var(--secondary-background-color);
      padding: .8rem 1.1rem;
      border-radius: 0 .4rem .4rem 0;
      margin-bottom: 1.6rem;
      font-size: .93rem;
      line-height: 1.55;
  }
  .insight b {
      display: block;
      font-size: .7rem;
      text-transform: uppercase;
      letter-spacing: .1em;
      color: var(--primary-color);
      margin-bottom: .3rem;
  }

  /* charts are saved with a transparent background, so give them air */
  div[data-testid="stImage"] img { border-radius: .4rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================================================
# LOADERS  (cached so the pickle is read once, not on every rerun)
# ==========================================================================
@st.cache_resource
def load_model():
    """The fitted sklearn TransformedTargetRegressor pipeline."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    """Dropdown options + every metric train_model.py recorded."""
    return joblib.load(META_PATH)


@st.cache_data
def load_data():
    """The raw Kaggle dataset, exactly as it sits on disk (3,755 rows)."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_model_frame():
    """The rows the model actually learned from (2,584).

    This repeats STEP 4 of train_model.py *exactly*: drop the two leaky
    columns, then drop the byte-identical duplicate rows. Every comparison in
    the app must be made against this frame - comparing a prediction against
    the raw file would count the same record several times over.
    """
    return (load_data()
            .drop(columns=F.LEAKY_COLUMNS)
            .drop_duplicates()
            .reset_index(drop=True))


def files_are_missing():
    """Return the list of required files that are not on disk yet."""
    return [p for p in (MODEL_PATH, META_PATH, DATA_PATH) if not os.path.exists(p)]


# ==========================================================================
# GUARD - never show the user a raw traceback
# ==========================================================================
missing = files_are_missing()
if missing:
    st.title("💰 Data Science Salary Predictor")
    st.error(
        "The app cannot start because these files are missing:\n\n"
        + "\n".join("- `{}`".format(p) for p in missing)
        + "\n\nRun the training script first, from this folder:\n\n"
        "```\npython train_model.py\n```\n\n"
        "That script writes `models/salary_model.pkl` and "
        "`models/model_meta.pkl`. Then reload this page."
    )
    st.stop()

try:
    model = load_model()
    meta = load_meta()
    data = load_data()                # raw file  -> Tab 3 "The raw dataset"
    data_model = load_model_frame()   # 2,584 rows -> every statistic & chart
except Exception as exc:                      # corrupt / half-written pickle
    st.title("💰 Data Science Salary Predictor")
    st.error(
        "The saved model could not be loaded ({}: {}).\n\n"
        "Re-create it by running:\n\n```\npython train_model.py\n```".format(
            type(exc).__name__, exc)
    )
    st.stop()

# The honest error bar used all over Tab 1: the mean absolute error the
# winning model scored on the untouched 20 % test set.
TEST_MAE = float(meta["test_metrics"]["MAE"])


# ==========================================================================
# SMALL HELPERS
# ==========================================================================
def money(value):
    """123456.7  ->  '$123,457'"""
    return "${:,.0f}".format(value)


def full_width_image(path):
    """st.image sized to the column, on old and new Streamlit alike.

    Streamlit renamed this argument: it was `use_column_width` up to ~1.40 and
    is `use_container_width` after that. Passing the wrong one raises TypeError,
    so try the modern name first and fall back. Without this the app crashes on
    Streamlit 1.32 with:
        TypeError: ImageMixin.image() got an unexpected keyword argument
                   'use_container_width'
    """
    try:
        st.image(path, **STRETCH)
    except TypeError:
        # Streamlit 1.3x: neither width="stretch" nor use_container_width
        # exists on st.image - the argument was called use_column_width.
        st.image(path, use_column_width=True)


def find_similar_rows(df, job_title, experience_level, min_rows=5):
    """Real people in the dataset who resemble the user's input.

    Tries the strictest filter first and loosens it only if too few rows come
    back, so the comparison table is never built from one or two records.
    Returns (DataFrame, description of the filter that was actually used).
    """
    candidates = [
        (df[(df["job_title"] == job_title)
            & (df["experience_level"] == experience_level)],
         "same job title **and** same experience level"),
        (df[df["job_title"] == job_title],
         "same job title (any experience level)"),
        (df[df["experience_level"] == experience_level],
         "same experience level (any job title)"),
    ]
    for subset, label in candidates:          # first filter that is big enough
        if len(subset) >= min_rows:
            return subset, label
    for subset, label in candidates:          # otherwise the first non-empty one
        if len(subset) > 0:
            return subset, label
    return df.iloc[0:0], "no matching rows"   # nothing matched at all


# ==========================================================================
# SIDEBAR = THE INPUT FORM
# st.form means the app only reruns when "Predict Salary" is clicked.
# Every option list comes from model_meta.pkl - nothing is hardcoded here.
# ==========================================================================
st.sidebar.title("Job details")
st.sidebar.caption("Fill this in, then press **Predict Salary**.")


def current_theme():
    """'light' or 'dark' - whichever the viewer is actually seeing."""
    try:
        return st.context.theme.type or "light"
    except Exception:            # older Streamlit, or no browser context yet
        return "light"

with st.sidebar.form("salary_form"):

    work_year = st.selectbox(
        "Work year",
        options=meta["work_years"],
        index=len(meta["work_years"]) - 1,            # default = newest year
    )

    experience_level = st.selectbox(
        "Experience level",
        options=meta["experience_levels"],
        index=meta["experience_levels"].index("SE"),
        format_func=lambda code: F.EXPERIENCE_LABELS[code],
    )

    employment_type = st.selectbox(
        "Employment type",
        options=meta["employment_types"],
        index=meta["employment_types"].index("FT"),
        format_func=lambda code: F.EMPLOYMENT_LABELS[code],
    )

    job_title = st.selectbox(
        "Job title",
        options=meta["job_titles"],                   # 93 titles, commonest first
        index=0,
    )

    employee_residence = st.selectbox(
        "Employee residence (country code)",
        options=meta["employee_residences"],
        index=0,
    )

    company_location = st.selectbox(
        "Company location (country code)",
        options=meta["company_locations"],
        index=0,
    )

    remote_ratio = st.radio(
        "Remote work",
        options=meta["remote_ratios"],
        index=meta["remote_ratios"].index(100),
        format_func=lambda r: F.REMOTE_LABELS[r],
    )

    company_size = st.selectbox(
        "Company size",
        options=meta["company_sizes"],
        index=meta["company_sizes"].index("M"),
        format_func=lambda code: F.COMPANY_SIZE_LABELS[code],
    )

    submitted = st.form_submit_button("Predict Salary", type="primary",
                                      **STRETCH)

# --------------------------------------------------------------------------
# Appearance - light / dark
# --------------------------------------------------------------------------
# Both palettes are defined in .streamlit/config.toml. Streamlit itself owns the
# switch (it has to - the theme is applied in the browser before this script
# runs), so the honest thing to do is point at the real control and confirm
# which theme is currently active rather than fake a toggle that cannot work.
st.sidebar.divider()
_theme = current_theme()
st.sidebar.caption(
    "**Appearance** — currently **{}**.\n\n"
    "Switch it from the **☰ menu** (top right) → **Settings** → **Theme**. "
    "Both light and dark are custom-designed in `.streamlit/config.toml`.".format(
        "Dark 🌙" if _theme == "dark" else "Light ☀️")
)


# ==========================================================================
# RUN THE MODEL ON SUBMIT
# The result is parked in st.session_state so it survives the reruns that
# other widgets (for example the Data Explorer tab) can trigger.
# ==========================================================================
if submitted:
    # 1. one RAW row - exactly the column names and dtypes used in training
    input_row = pd.DataFrame([{
        "work_year": int(work_year),
        "experience_level": str(experience_level),
        "employment_type": str(employment_type),
        "job_title": str(job_title),
        "employee_residence": str(employee_residence),
        "remote_ratio": int(remote_ratio),
        "company_location": str(company_location),
        "company_size": str(company_size),
    }])

    # 2. the SAME feature engineering the training script used
    features_row = F.engineer_features(input_row)

    # 3. predict - the pipeline un-logs the target for us, so this is plain USD
    prediction = float(model.predict(features_row)[0])

    st.session_state["prediction"] = prediction
    st.session_state["input_row"] = input_row
    st.session_state["features_row"] = features_row


# ==========================================================================
# MAIN AREA
# ==========================================================================
st.title("💰 Data Science Salary Predictor")
st.caption(
    "Predicts the annual gross salary in USD of a data role, learned from "
    "{:,} de-duplicated records (2020-2023). Best model: {}.".format(
        meta["n_rows_used"], meta["best_model_name"])
)

(tab_predict, tab_eda, tab_performance, tab_data,
 tab_script) = st.tabs(
    ["Prediction", "EDA & Insights", "Model Performance", "Data Explorer",
     "Presentation Script"]
)


# --------------------------------------------------------------------------
# TAB 1 - PREDICTION
# --------------------------------------------------------------------------
with tab_predict:

    if "prediction" not in st.session_state:
        st.info(
            "Fill in the job details in the sidebar on the left, then press "
            "**Predict Salary**. The estimate will appear right here."
        )
        st.markdown(
            "The model was trained on the public *Data Science Salaries 2023* "
            "dataset and predicts `salary_in_usd` - the annual gross salary "
            "converted to US dollars."
        )
    else:
        prediction = st.session_state["prediction"]
        input_row = st.session_state["input_row"]
        row = input_row.iloc[0]

        # The band is the prediction +/- one MAE, but its lower end is floored
        # at half the prediction: for a low-paid profile the average error
        # (about $37k) is bigger than the salary itself, and a band that
        # starts at $0 would say nothing at all.
        band_clipped = (prediction - TEST_MAE) < (prediction * 0.5)
        low = max(prediction * 0.5, prediction - TEST_MAE)
        high = prediction + TEST_MAE

        st.subheader("Predicted annual salary")
        st.markdown('<div class="hero">', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted salary (per year)", money(prediction))
        c2.metric("Roughly per month", money(prediction / 12))
        c3.metric("Typical range", "{} - {}".format(money(low), money(high)))
        st.markdown('</div>', unsafe_allow_html=True)

        st.caption(
            "**What that range means:** it is the prediction plus/minus one "
            "*mean absolute error* ({} on the held-out test set). It is a "
            "plain average-error band, **not** a 95 % statistical confidence "
            "interval - the model is typically off by about this much, but an "
            "individual salary can fall well outside it.".format(money(TEST_MAE))
        )

        if band_clipped:
            st.warning(
                "Heads up: for this profile the model's average error ({}) is "
                "**larger than the prediction itself** ({}), so the bottom of "
                "the band was floored at half the prediction instead of at "
                "$0. Treat this estimate as \"low, and very uncertain\" - the "
                "dataset holds few records this far down the pay "
                "scale.".format(money(TEST_MAE), money(prediction))
            )

        st.divider()

        # ------------------------------------------------------------------
        # Reality check against the actual dataset
        # ------------------------------------------------------------------
        st.subheader("Actual salaries of similar people in the dataset")
        similar, filter_label = find_similar_rows(
            data_model, row["job_title"], row["experience_level"])

        if len(similar) == 0:
            st.warning(
                "No records in the dataset match this job title or this "
                "experience level, so there is nothing to compare against."
            )
        else:
            st.caption(
                "Matched on: {} - {} record(s) found in the {:,} "
                "de-duplicated rows the model was trained on.".format(
                    filter_label, len(similar), meta["n_rows_used"]))

            s = similar["salary_in_usd"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("People matched", "{:,}".format(len(s)))
            m2.metric("Median actual", money(s.median()))
            m3.metric("Lowest actual", money(s.min()))
            m4.metric("Highest actual", money(s.max()))

            gap = prediction - float(s.median())
            st.caption("The prediction sits {} {} the median of this group.".format(
                money(abs(gap)), "above" if gap >= 0 else "below"))

            show_cols = ["work_year", "job_title", "experience_level",
                         "employment_type", "employee_residence",
                         "company_location", "company_size", "remote_ratio",
                         "salary_in_usd"]
            st.dataframe(
                similar[show_cols]
                .sort_values("salary_in_usd", ascending=False)
                .head(15)
                .reset_index(drop=True),
                **STRETCH,
            )
            st.caption(
                "The 15 highest paid matches. Notice how wide the spread is "
                "inside a single job title - that spread is exactly why no "
                "model can be very precise on this dataset."
            )

        # ------------------------------------------------------------------
        # Echo the exact input back (handy when demoing to the tutor)
        # ------------------------------------------------------------------
        with st.expander("Show exactly what was fed to the model"):
            st.markdown("**1. Raw input row** - what the form collected")
            st.dataframe(input_row, **STRETCH)

            st.markdown(
                "**2. After `features.engineer_features()`** - note the four "
                "engineered columns `job_category`, `remote_type`, "
                "`is_cross_border` and `years_since_2020`, and that "
                "`work_year` itself is dropped (it would be collinear with "
                "`years_since_2020`)."
            )
            st.dataframe(st.session_state["features_row"], **STRETCH)

            st.markdown("**3. Prediction**")
            st.write("`model.predict(...)[0]` = {} USD".format(
                round(prediction, 2)))


# --------------------------------------------------------------------------
# TAB 2 - EDA & INSIGHTS  (STEP 3, surfaced in the app)
# The charts are the PNGs written by `python eda.py`, and the wording under each
# one is features.EDA_INSIGHTS - the same text eda.py prints and burns into the
# image, so the app and the file can never disagree.
# --------------------------------------------------------------------------
with tab_eda:

    st.subheader("Step 3 — Exploratory Data Analysis")
    st.markdown(
        "Eight charts, each with the conclusion drawn from it directly "
        "underneath. All are computed on the **{:,} de-duplicated rows** the "
        "model was trained on, and every group statistic is a **median** — a "
        "handful of $450,000 salaries drags a mean upward and would "
        "misrepresent a typical salary.".format(meta["n_rows_used"])
    )

    missing_charts = [f for f in F.EDA_CHART_ORDER
                      if not os.path.exists(os.path.join(IMAGE_DIR, f))]
    if missing_charts:
        st.warning(
            "{} chart(s) are not on disk yet. Generate them with:\n\n"
            "```\npython eda.py\n```".format(len(missing_charts))
        )

    st.divider()

    for n, fname in enumerate(F.EDA_CHART_ORDER, start=1):
        path = os.path.join(IMAGE_DIR, fname)
        if not os.path.exists(path):
            continue
        st.markdown("#### {}. {}".format(n, F.EDA_TITLES[fname]))
        full_width_image(path)
        st.markdown(
            '<div class="insight"><b>Insight</b>{}</div>'.format(
                F.EDA_INSIGHTS[fname]),
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### What the EDA decided")
    st.markdown(
        "- **Log-transform the target.** The salary distribution is skewed, so "
        "the model is fitted on `log1p(salary)` and converted back with `expm1`.\n"
        "- **Treat `experience_level` as ordered**, because the median rises "
        "monotonically EN → MI → SE → EX.\n"
        "- **Group the 93 job titles** into 8 families, because 62 of them "
        "appear fewer than ten times.\n"
        "- **Engineer `years_since_2020`**, because salaries trend upward.\n"
        "- **Expect a modest R²**, because no numeric column correlates "
        "strongly with pay on its own — the signal is all categorical."
    )
    st.caption(
        "Regenerate every chart with `python eda.py`. The PNGs are saved with a "
        "transparent background, so they read correctly in both light and dark."
    )


# --------------------------------------------------------------------------
# TAB 3 - MODEL PERFORMANCE  (everything read out of model_meta.pkl)
# --------------------------------------------------------------------------
with tab_performance:

    st.subheader("Winning model")
    st.markdown(
        "**{}** - it scored the highest R2 on the untouched 20 % test set. "
        "Best hyper-parameters found by `GridSearchCV`: `{}`. It was then "
        "refitted on all {:,} rows before being pickled.".format(
            meta["best_model_name"],
            meta["best_params"] if meta["best_params"] else "none to tune",
            meta["n_rows_used"])
    )

    st.subheader("STEP 8 - scores on the held-out test set")
    tm = meta["test_metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("R2 (test)", "{:.4f}".format(tm["R2"]))
    k2.metric("MAE (test)", money(tm["MAE"]))
    k3.metric("RMSE (test)", money(tm["RMSE"]))
    k4.metric("MAPE (test)", "{:.1f} %".format(tm["MAPE_%"]))

    st.markdown("#### How good is R2 = {:.2f}, honestly?".format(tm["R2"]))
    st.markdown(
        "An R2 of **{:.2f}** means the model explains roughly **{:.0f} % of "
        "the variation** in salary, and a MAE of **{}** means a typical "
        "prediction is off by about that much. That is a *modest* score, and "
        "it is the truthful result for this dataset rather than a failure to "
        "hide.\n\n"
        "The reason is what the dataset does **not** contain: no company name, "
        "no skills or tech stack, no actual number of years of experience, no "
        "seniority band inside a title. Two people can both be a "
        "`SE / Data Scientist / US / Large company` and legitimately earn "
        "$120k and $250k. The model can only ever predict the *middle* of that "
        "spread, so a large error is unavoidable.\n\n"
        "Read this app as a **salary range guide**, not as an exact offer "
        "calculator.".format(tm["R2"], tm["R2"] * 100, money(tm["MAE"]))
    )

    st.divider()

    st.subheader("STEP 6 - model comparison (5-fold CV on the training set)")
    leaderboard = pd.DataFrame(meta["leaderboard"])
    lb_display = pd.DataFrame({
        "Model": leaderboard["Model"],
        "CV R2": leaderboard["CV R2"].map("{:.4f}".format),
        "CV R2 std": leaderboard["CV R2 std"].map("+/- {:.4f}".format),
        "CV MAE": leaderboard["CV MAE ($)"].map(money),
        "Fit time": leaderboard["Fit time (s)"].map("{:.2f} s".format),
    })
    st.dataframe(lb_display, **STRETCH)

    st.warning(
        "**Why is Lasso negative?** A negative R2 means the model did worse "
        "than always predicting the average. Lasso ran at its DEFAULT "
        "`alpha=1.0`, but the target is fitted in log space where the values "
        "sit around 11.8 - a penalty of 1.0 is so strong that it shrinks "
        "essentially every coefficient to zero. Lasso is not a bad algorithm "
        "here; this is a textbook demonstration of why STEP 7 "
        "(hyper-parameter tuning) exists at all."
    )

    st.subheader("STEP 7 and 8 - tuned finalists on the test set")
    tuned = pd.DataFrame(meta["tuned_results"])
    tuned_display = pd.DataFrame({
        "Model": tuned["Model"],
        "Tuned CV R2": tuned["Tuned CV R2"].map(
            lambda v: "-" if pd.isna(v) else "{:.4f}".format(v)),
        "Test R2": tuned["R2"].map("{:.4f}".format),
        "Test MAE": tuned["MAE"].map(money),
        "Test RMSE": tuned["RMSE"].map(money),
        "Test MAPE": tuned["MAPE_%"].map("{:.1f} %".format),
    })
    st.dataframe(tuned_display, **STRETCH)
    st.caption(
        "Linear Regression shows '-' for tuned CV R2 because it has no "
        "hyper-parameters to tune."
    )

    with st.expander("The {} columns handed to the model".format(
            len(meta["feature_columns"]))):
        st.write(meta["feature_columns"])
        st.caption(
            "`salary` and `salary_currency` were deliberately dropped: together "
            "they rebuild `salary_in_usd` with a single exchange rate, which "
            "would leak the answer and fake a near-perfect score."
        )


# --------------------------------------------------------------------------
# TAB 3 - DATA EXPLORER
# --------------------------------------------------------------------------
with tab_data:

    st.subheader("The raw dataset")
    d1, d2, d3 = st.columns(3)
    d1.metric("Rows (raw file)", "{:,}".format(len(data)))
    d2.metric("Columns", "{}".format(data.shape[1]))
    d3.metric("Rows used for modelling", "{:,}".format(meta["n_rows_used"]))
    st.caption(
        "The gap is the {:,} exact duplicate rows removed in STEP 4. The file "
        "has no employee id, so identical rows would otherwise land in both "
        "the train and the test split and inflate the score.".format(
            len(data) - meta["n_rows_used"])
    )

    st.dataframe(data.head(25), **STRETCH)

    st.divider()
    st.caption(
        "The three charts below are built on the {:,} de-duplicated rows the "
        "model was trained on, not on the raw file above.".format(
            meta["n_rows_used"])
    )

    st.subheader("Average salary by experience level")
    by_exp = (data_model.groupby("experience_level")["salary_in_usd"].mean()
                        .reindex(F.EXPERIENCE_ORDER))
    # st.bar_chart draws the x axis as an ORDINAL scale, and Vega-Lite sorts an
    # ordinal axis alphabetically by default - so plain labels would come out
    # EN, EX, MI, SE. Numbering them makes alphabetical order == seniority
    # order, and the bars ramp up 1 -> 4 as the caption claims.
    by_exp.index = ["{}. {}".format(i + 1, F.EXPERIENCE_LABELS[c])
                    for i, c in enumerate(F.EXPERIENCE_ORDER)]
    st.bar_chart(by_exp.to_frame("Mean salary (USD)"))
    st.caption("Seniority is the single strongest signal in the dataset.")

    st.subheader("Average salary - the 10 most common job titles")
    top10 = data_model["job_title"].value_counts().head(10).index
    by_title = (data_model[data_model["job_title"].isin(top10)]
                .groupby("job_title")["salary_in_usd"].mean()
                .sort_values(ascending=False))
    # Same trick as above - the rank is zero padded so "10." still sorts after
    # "09." and the chart really is highest paid first.
    by_title.index = ["{:02d}. {}".format(i + 1, t)
                      for i, t in enumerate(by_title.index)]
    st.bar_chart(by_title.to_frame("Mean salary (USD)"))
    st.caption(
        "Restricted to the 10 titles with the most records, so no average is "
        "built on two or three people."
    )

    st.subheader("Average salary by work year")
    by_year = data_model.groupby("work_year")["salary_in_usd"].mean()
    by_year.index = by_year.index.astype(str)
    st.bar_chart(by_year.to_frame("Mean salary (USD)"))
    st.caption(
        "Salaries trend upward, which is why `years_since_2020` was engineered "
        "as a feature."
    )


# --------------------------------------------------------------------------
# TAB 5 - PRESENTATION SCRIPT
# The speaking notes, read straight out of PRESENTATION.md so the file and the
# app can never say different things. Open this tab on a second screen while
# demonstrating the other four.
# --------------------------------------------------------------------------
SCRIPT_PATH = "PRESENTATION.md"


@st.cache_data
def load_script():
    with open(SCRIPT_PATH, encoding="utf-8") as fh:
        return fh.read()


with tab_script:

    st.subheader("Presentation script")
    st.caption(
        "Read this out loud, top to bottom — about 5 minutes. The *Show:* lines "
        "tell you which tab or file to switch to. Source: `PRESENTATION.md`."
    )

    if not os.path.exists(SCRIPT_PATH):
        st.warning("`PRESENTATION.md` is not in this folder, so there is "
                   "nothing to display.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Steps to cover", "12")
        c2.metric("Rough length", "~5 min")
        c3.metric("Live demos", "2")

        st.divider()
        st.markdown(load_script())

        st.divider()
        st.download_button(
            "Download the script as Markdown",
            data=load_script(),
            file_name="PRESENTATION.md",
            mime="text/markdown",
            **STRETCH,
        )


# --------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------
st.divider()
st.caption(
    "Data: *Data Science Salaries 2023* (`ds_salaries.csv`) from Kaggle, "
    "originally collected by ai-jobs.net. Educational college project - the "
    "numbers are estimates from a model with test R2 = {:.2f}, not financial "
    "advice.".format(meta["test_metrics"]["R2"])
)
