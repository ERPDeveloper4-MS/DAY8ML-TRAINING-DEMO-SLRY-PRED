"""
features.py
-----------
Shared FEATURE ENGINEERING logic for the Data Science Salary Prediction project.

Why a separate file?
    The exact same transformations must be applied in three places:
        1. eda.py          -> while exploring the data (step 3)
        2. train_model.py  -> when the final model is fitted and pickled
        3. app.py          -> on the single row the user types into Streamlit
    Keeping it in one module guarantees the training data and the live
    prediction data are built in exactly the same way (no train/serve skew).
"""

import pandas as pd

# --------------------------------------------------------------------------
# Columns used by the model (raw inputs the user must supply)
# --------------------------------------------------------------------------
RAW_INPUT_COLUMNS = [
    "work_year",
    "experience_level",
    "employment_type",
    "job_title",
    "employee_residence",
    "remote_ratio",
    "company_location",
    "company_size",
]

TARGET = "salary_in_usd"

# Columns that MUST be dropped -> they leak the target.
# `salary` is the same pay in local currency and `salary_currency` is its unit,
# so together they reconstruct `salary_in_usd` almost exactly.
LEAKY_COLUMNS = ["salary", "salary_currency"]

# --------------------------------------------------------------------------
# Human readable labels (used by the Streamlit UI)
# --------------------------------------------------------------------------
EXPERIENCE_LABELS = {
    "EN": "EN - Entry level / Junior",
    "MI": "MI - Mid level / Intermediate",
    "SE": "SE - Senior level / Expert",
    "EX": "EX - Executive level / Director",
}

EMPLOYMENT_LABELS = {
    "FT": "FT - Full time",
    "PT": "PT - Part time",
    "CT": "CT - Contract",
    "FL": "FL - Freelance",
}

COMPANY_SIZE_LABELS = {
    "S": "S - Small (< 50 employees)",
    "M": "M - Medium (50 - 250 employees)",
    "L": "L - Large (> 250 employees)",
}

REMOTE_LABELS = {
    0: "0 % - Fully on-site",
    50: "50 % - Hybrid",
    100: "100 % - Fully remote",
}

# --------------------------------------------------------------------------
# Ordinal orderings (low -> high). Used by OrdinalEncoder in the pipeline.
# --------------------------------------------------------------------------
EXPERIENCE_ORDER = ["EN", "MI", "SE", "EX"]
COMPANY_SIZE_ORDER = ["S", "M", "L"]


# --------------------------------------------------------------------------
# Engineered feature 1 : job_category
# --------------------------------------------------------------------------
# The raw `job_title` column has 93 distinct values and a very long tail
# (62 of them appear fewer than 10 times). Collapsing them into a handful of
# job families gives the model a stable, high-signal feature.
def _job_category(title: str) -> str:
    t = str(title).lower()

    # 1. Leadership first - a "Data Science Manager" is paid like a manager,
    #    not like a data scientist, so this rule must win over the others.
    if any(k in t for k in ["manager", "director", "head of", "lead", "principal"]):
        return "Management / Lead"
    # 2. Research roles
    if "research" in t:
        return "Research"
    # 3. ML / AI specialists
    if any(k in t for k in ["machine learning", "ml ", "mlops", "deep learning",
                            "computer vision", "nlp", "ai ", "autonomous"]):
        return "ML / AI Engineering"
    # 4. Remaining "scientist" titles are classic data science
    if "scientist" in t:
        return "Data Science"
    # 5. Analytics / BI
    if any(k in t for k in ["analyst", "analytics", "bi "]):
        return "Analytics / BI"
    # 6. Architecture
    if "architect" in t:
        return "Data Architecture"
    # 7. Anything else that builds pipelines
    if any(k in t for k in ["engineer", "developer", "etl"]):
        return "Data Engineering"
    return "Other"


# --------------------------------------------------------------------------
# Engineered feature 2 : remote_type  (readable bucket of remote_ratio)
# --------------------------------------------------------------------------
def _remote_type(ratio) -> str:
    r = int(ratio)
    if r == 0:
        return "On-site"
    if r == 100:
        return "Fully remote"
    return "Hybrid"


# --------------------------------------------------------------------------
# The one public function
# --------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Take the raw columns and return the model-ready feature frame.

    Works on the whole training set *and* on a single-row DataFrame coming
    from the Streamlit form, which is exactly why it lives in its own module.
    """
    out = df.copy()

    # --- engineered ---------------------------------------------------
    # 1. job family (93 titles -> 8 groups)
    out["job_category"] = out["job_title"].apply(_job_category)

    # 2. readable remote bucket
    out["remote_type"] = out["remote_ratio"].apply(_remote_type)

    # 3. cross-border flag: does the employee live in a different country
    #    than the company is registered in? Those contracts pay differently.
    out["is_cross_border"] = (
        out["employee_residence"].astype(str) != out["company_location"].astype(str)
    ).astype(int)

    # 4. years since the dataset starts - lets a linear model pick up the
    #    year-on-year salary trend as a single slope instead of 4 dummies.
    out["years_since_2020"] = out["work_year"].astype(int) - 2020

    return out[FEATURE_COLUMNS]


# --------------------------------------------------------------------------
# Final feature list handed to the sklearn pipeline
# --------------------------------------------------------------------------
ORDINAL_FEATURES = ["experience_level", "company_size"]
NOMINAL_FEATURES = [
    "employment_type",
    "job_title",
    "job_category",
    "employee_residence",
    "company_location",
    "remote_type",
]
# NOTE: `work_year` itself is deliberately NOT used - `years_since_2020` is
# just work_year - 2020, so keeping both would be perfectly collinear.
NUMERIC_FEATURES = ["years_since_2020", "remote_ratio", "is_cross_border"]

FEATURE_COLUMNS = ORDINAL_FEATURES + NOMINAL_FEATURES + NUMERIC_FEATURES


# --------------------------------------------------------------------------
# STEP 3 - the conclusion drawn from each EDA chart
# --------------------------------------------------------------------------
# Kept here, next to the other shared constants, because TWO files need them:
#   eda.py -> prints each one and draws it under the PNG it just saved
#   app.py -> shows each one under the same PNG in the "EDA & Insights" tab
# One copy means the chart and the app can never disagree about what a chart
# is supposed to show.
EDA_CHART_ORDER = [
    "01_target_distribution.png",
    "02_experience_level.png",
    "03_country.png",
    "04_work_year.png",
    "05_remote_ratio.png",
    "06_company_size.png",
    "07_job_category.png",
    "08_correlation.png",
]

EDA_TITLES = {
    "01_target_distribution.png": "Distribution of the target",
    "02_experience_level.png": "Salary by experience level",
    "03_country.png": "Salary by country",
    "04_work_year.png": "Salary by work year",
    "05_remote_ratio.png": "Salary by remote ratio",
    "06_company_size.png": "Salary by company size",
    "07_job_category.png": "Salary by engineered job category",
    "08_correlation.png": "Numeric feature correlations",
}

EDA_INSIGHTS = {
    "01_target_distribution.png":
        "Salary is right-skewed (skew +0.62): most people earn 60k-200k but a "
        "thin tail reaches 450k. log1p pulls that tail in, which is why the "
        "model is fitted on log(salary) and its predictions are converted back "
        "with expm1. Note the log version overshoots to -1.47 skew because of a "
        "few very low salaries, so the transform helps but is not a perfect fix.",

    "02_experience_level.png":
        "Seniority is the strongest single driver in the dataset. The median "
        "rises at every step, EN 61,900 -> MI 95,000 -> SE 148,800 -> EX "
        "189,618, so a senior earns about 2.4x an entry level. This ordering is "
        "real, which is why experience_level is encoded as an ORDERED number "
        "(0-3) rather than as unordered dummy columns.",

    "03_country.png":
        "Location matters as much as the job itself. The US median is 147,000 "
        "against 20,827 in India - a 7x gap for the same job titles. The US "
        "also supplies 73% of all rows, so the model is strongly US-centric and "
        "its estimates for other countries rest on far less evidence.",

    "04_work_year.png":
        "Salaries climbed steadily: 74,130 in 2020 to 140,000 in 2023, an 89% "
        "rise over four years. The jump between 2021 and 2022 is the largest. "
        "This trend is why years_since_2020 was engineered as a feature. "
        "Caution: 2020 and 2021 contribute only 303 of 2,584 rows, so the early "
        "part of the line is thin.",

    "05_remote_ratio.png":
        "The expected 'remote pays more' story does NOT appear. The correlation "
        "with salary is almost zero and the relationship is not even monotonic "
        "- the hybrid 50% bucket has the LOWEST median (63,312) while on-site "
        "(137,500) and fully remote (130,000) are close. Hybrid roles are "
        "concentrated in lower-paying countries, so this is a confound, not a "
        "real remote effect. Permutation importance later confirmed "
        "remote_ratio contributes 0.0% to the prediction.",

    "06_company_size.png":
        "This breaks the 'bigger company pays more' assumption: medium "
        "companies have the HIGHEST median (137,068), above large (100,000) and "
        "small (62,726). The relationship is not monotonic, so treating "
        "company_size as an ordered S<M<L variable is an assumption the data "
        "does not support. It also holds 2,028 of 2,584 rows, leaving the S and "
        "L medians unstable.",

    "07_job_category.png":
        "Collapsing 93 job titles into 8 families keeps the pay ordering intact "
        "and gives every group enough rows to learn from: Data Architecture "
        "160,000 and Management/Lead 153,084 at the top, Analytics/BI 105,500 "
        "at the bottom - a 52% spread. This engineered column turned out to be "
        "the single most important feature in the final model.",

    "08_correlation.png":
        "No numeric feature is close to collinear with another, so nothing has "
        "to be dropped for redundancy. All three correlations with salary are "
        "weak on their own, which is the honest reason this problem tops out "
        "near R2 = 0.40: the signal lives in the CATEGORICAL columns (job "
        "title, seniority, country), not in the numeric ones.",
}
