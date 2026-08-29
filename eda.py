"""
eda.py
------
STEP 3 - EXPLORATORY DATA ANALYSIS.

    python eda.py

Prints every number quoted in the "3. EDA" section of README.md and saves the
matching charts as PNG files into images/ (matplotlib + seaborn).

This is a separate script on purpose: train_model.py runs steps 2 and 4-9 and
must stay chart-free, while EDA is a look-only step that changes no data and
writes no pickle. Nothing else in the project imports this file, so neither
app.py nor train_model.py ever pulls matplotlib in.

All figures below are on the DE-DUPLICATED data (2,584 rows), because the 1,171
duplicate rows would otherwise weight some records several times over. Group
statistics are MEDIANS, not means: a handful of $450,000 salaries drags every
mean upwards and would misrepresent a typical salary.
"""

import os

import matplotlib
matplotlib.use("Agg")          # write PNG files, never open a GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import features as F

DATA_PATH = "ds_salaries.csv"
IMAGE_DIR = "images"

sns.set_theme(style="whitegrid")
PALETTE = "crest"

# Mid-grey ink and faint grid lines. Combined with transparent=True in save(),
# one PNG then reads correctly on both the light and the dark Streamlit theme.
INK = "#7A8783"
plt.rcParams.update({
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#9AA5A2", "grid.color": "#9AA5A2", "grid.alpha": 0.28,
    "axes.facecolor": "none", "figure.facecolor": "none",
    "savefig.facecolor": "none", "axes.titlesize": 12,
})


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def wrap(text, width=104):
    """Break a long insight into lines that fit under the chart."""
    words, lines, line = text.split(), [], ""
    for w in words:
        if len(line) + len(w) + 1 > width:
            lines.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    lines.append(line)
    return "\n".join(lines)


def save(fig, filename):
    """Save one figure into images/, printing and drawing its INSIGHT below it.

    The insight text lives in features.EDA_INSIGHTS so this script and the
    Streamlit app can never describe the same chart differently.

    The PNG is written with a TRANSPARENT background and mid-grey ink, so one
    file stays readable on the app's light theme AND its dark theme.
    """
    insight = F.EDA_INSIGHTS[filename]
    path = os.path.join(IMAGE_DIR, filename)
    body = wrap(insight)
    n_lines = body.count(chr(10)) + 1

    fig.tight_layout()
    # Reserve vertical room under the axes, then write the caption into it.
    fig.subplots_adjust(bottom=0.16 + 0.045 * n_lines)
    fig.text(0.5, 0.012, "INSIGHT:  " + body, ha="center", va="bottom",
             fontsize=9, color=INK, wrap=False)

    fig.savefig(path, dpi=120, transparent=True)
    plt.close(fig)
    print("  saved", path)
    print("  INSIGHT: " + insight)


def load():
    """Raw file, then the same leakage + duplicate removal train_model.py does."""
    raw = pd.read_csv(DATA_PATH)
    df = (raw.drop(columns=F.LEAKY_COLUMNS)
             .drop_duplicates()
             .reset_index(drop=True))
    return raw, df


# ==========================================================================
# 3.1  Shape, missing values, duplicates
# ==========================================================================
def overview(raw, df):
    banner("3.1  |  SHAPE, MISSING VALUES, DUPLICATES")
    print("Raw shape             : {} rows x {} columns".format(*raw.shape))
    print("Missing values        :", int(raw.isnull().sum().sum()))
    print("Exact duplicate rows  :", int(raw.duplicated().sum()))
    print("Rows used for EDA     : {} (leaky columns {} and duplicates dropped)"
          .format(len(df), F.LEAKY_COLUMNS))
    print("Distinct job titles   :", raw["job_title"].nunique())
    print("  of which appear <10 times :",
          int((raw["job_title"].value_counts() < 10).sum()))
    print("Employee residences   :", raw["employee_residence"].nunique())
    print("Company locations     :", raw["company_location"].nunique())


# ==========================================================================
# 3.2  The target: salary_in_usd
# ==========================================================================
def target_distribution(raw, df):
    banner("3.2  |  TARGET DISTRIBUTION  (salary_in_usd)")
    for name, frame in (("raw 3,755 rows", raw), ("de-duplicated", df)):
        s = frame[F.TARGET]
        print("{:<16} min ${:,.0f}   max ${:,.0f}   mean ${:,.0f}   median ${:,.0f}"
              .format(name, s.min(), s.max(), s.mean(), s.median()))
    print("Skew (de-duplicated)  : {:.2f}  -> right-skewed, which is why the "
          "model is fitted on log1p(salary)".format(df[F.TARGET].skew()))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df[F.TARGET], bins=40, kde=True, ax=axes[0], color="#2a6f8e")
    axes[0].set_title("Salary in USD - right-skewed")
    axes[0].set_xlabel("salary_in_usd")
    sns.histplot(np.log1p(df[F.TARGET]), bins=40, kde=True, ax=axes[1],
                 color="#8e5a2a")
    axes[1].set_title("log1p(salary) - long right tail pulled in")
    axes[1].set_xlabel("log1p(salary_in_usd)")
    save(fig, "01_target_distribution.png")


# ==========================================================================
# 3.3  Seniority - the strongest driver
# ==========================================================================
def by_experience(df):
    banner("3.3  |  MEDIAN SALARY BY EXPERIENCE LEVEL")
    med = df.groupby("experience_level")[F.TARGET].median().reindex(F.EXPERIENCE_ORDER)
    cnt = df["experience_level"].value_counts().reindex(F.EXPERIENCE_ORDER)
    for lvl in F.EXPERIENCE_ORDER:
        print("  {}  median ${:>9,.0f}   ({} rows)".format(lvl, med[lvl], cnt[lvl]))
    print("  SE / EN ratio       : {:.1f}x".format(med["SE"] / med["EN"]))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=list(med.index), y=list(med.values), hue=list(med.index),
                legend=False, palette=PALETTE, ax=ax)
    for i, v in enumerate(med.values):
        ax.text(i, v, "${:,.0f}".format(v), ha="center", va="bottom")
    ax.set_title("Median salary by experience level (2,584 rows)")
    ax.set_xlabel("experience_level")
    ax.set_ylabel("median salary_in_usd")
    save(fig, "02_experience_level.png")


# ==========================================================================
# 3.4  Country
# ==========================================================================
def by_country(raw, df):
    banner("3.4  |  COUNTRY")
    print("US rows: {} of {} raw   |   {} of {} de-duplicated".format(
        int((raw["employee_residence"] == "US").sum()), len(raw),
        int((df["employee_residence"] == "US").sum()), len(df)))
    for c in ["US", "CA", "GB", "IN"]:
        sub = df[df["employee_residence"] == c]
        print("  {}  median ${:>9,.0f}   ({} rows)".format(
            c, sub[F.TARGET].median(), len(sub)))

    top = df["employee_residence"].value_counts().head(10).index
    med = (df[df["employee_residence"].isin(top)]
           .groupby("employee_residence")[F.TARGET].median()
           .sort_values(ascending=False))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=list(med.values), y=list(med.index), hue=list(med.index),
                legend=False, palette=PALETTE, ax=ax)
    ax.set_title("Median salary - 10 most common employee residences")
    ax.set_xlabel("median salary_in_usd")
    ax.set_ylabel("employee_residence")
    save(fig, "03_country.png")


# ==========================================================================
# 3.5  Year
# ==========================================================================
def by_year(df):
    banner("3.5  |  MEDIAN SALARY BY WORK YEAR")
    med = df.groupby("work_year")[F.TARGET].median()
    cnt = df["work_year"].value_counts().sort_index()
    for y in med.index:
        print("  {}  median ${:>9,.0f}   ({} rows)".format(y, med[y], cnt[y]))
    print("  2022 + 2023 rows    : {} of {}".format(
        int(df["work_year"].isin([2022, 2023]).sum()), len(df)))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.lineplot(x=list(med.index), y=list(med.values), marker="o", ax=ax,
                 color="#2a6f8e")
    for x, v in zip(med.index, med.values):
        ax.text(x, v, " ${:,.0f}".format(v), va="bottom")
    ax.set_xticks(list(med.index))
    ax.set_title("Median salary by work year")
    ax.set_xlabel("work_year")
    ax.set_ylabel("median salary_in_usd")
    save(fig, "04_work_year.png")


# ==========================================================================
# 3.6  Remote ratio - the surprise
# ==========================================================================
def by_remote(df):
    banner("3.6  |  REMOTE RATIO")
    corr = df["remote_ratio"].corr(df[F.TARGET])
    print("  Pearson correlation remote_ratio vs salary_in_usd: {:.4f}".format(corr))
    med = df.groupby("remote_ratio")[F.TARGET].median()
    cnt = df["remote_ratio"].value_counts().sort_index()
    for r in med.index:
        print("  {:>3} %  median ${:>9,.0f}   ({} rows)".format(r, med[r], cnt[r]))
    print("  Not monotonic: the 50 % (hybrid) bucket is the LOWEST and the")
    print("  thinnest, so remote share is mostly a proxy for country/employer.")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="remote_ratio", y=F.TARGET, hue="remote_ratio",
                legend=False, palette=PALETTE, ax=ax)
    ax.set_title("Salary spread by remote ratio (corr = {:.2f})".format(corr))
    ax.set_xlabel("remote_ratio (%)")
    ax.set_ylabel("salary_in_usd")
    save(fig, "05_remote_ratio.png")


# ==========================================================================
# 3.7  Company size
# ==========================================================================
def by_company_size(df):
    banner("3.7  |  COMPANY SIZE")
    med = df.groupby("company_size")[F.TARGET].median().reindex(F.COMPANY_SIZE_ORDER)
    cnt = df["company_size"].value_counts().reindex(F.COMPANY_SIZE_ORDER)
    for s in F.COMPANY_SIZE_ORDER:
        print("  {}  median ${:>9,.0f}   ({} rows)".format(s, med[s], cnt[s]))
    print("  Medium pays the most AND holds most of the data, so the S and L")
    print("  groups are thin and their medians are unstable.")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=list(med.index), y=list(med.values), hue=list(med.index),
                legend=False, palette=PALETTE, ax=ax)
    for i, v in enumerate(med.values):
        ax.text(i, v, "${:,.0f}".format(v), ha="center", va="bottom")
    ax.set_title("Median salary by company size")
    ax.set_xlabel("company_size")
    ax.set_ylabel("median salary_in_usd")
    save(fig, "06_company_size.png")


# ==========================================================================
# 3.8  Engineered job_category + numeric correlation check
# ==========================================================================
def job_category_and_correlation(df):
    banner("3.8  |  JOB CATEGORY (engineered) AND NUMERIC CORRELATIONS")
    eng = F.engineer_features(df)
    eng[F.TARGET] = df[F.TARGET].values
    med = eng.groupby("job_category")[F.TARGET].median().sort_values(ascending=False)
    cnt = eng["job_category"].value_counts()
    for c in med.index:
        print("  {:<22} median ${:>9,.0f}   ({} rows)".format(c, med[c], cnt[c]))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=list(med.values), y=list(med.index), hue=list(med.index),
                legend=False, palette=PALETTE, ax=ax)
    ax.set_title("Median salary by engineered job_category (93 titles -> 8 groups)")
    ax.set_xlabel("median salary_in_usd")
    ax.set_ylabel("")
    save(fig, "07_job_category.png")

    num = eng[F.NUMERIC_FEATURES + [F.TARGET]].corr()
    print("\n  Correlation with salary_in_usd:")
    for c in F.NUMERIC_FEATURES:
        print("    {:<18} {:+.4f}".format(c, num.loc[c, F.TARGET]))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(num, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Numeric feature correlations")
    save(fig, "08_correlation.png")


def main():
    os.makedirs(IMAGE_DIR, exist_ok=True)
    raw, df = load()
    overview(raw, df)
    target_distribution(raw, df)
    by_experience(df)
    by_country(raw, df)
    by_year(df)
    by_remote(df)
    by_company_size(df)
    job_category_and_correlation(df)
    banner("STEP 3 DONE - charts written to {}/".format(IMAGE_DIR))


if __name__ == "__main__":
    main()
