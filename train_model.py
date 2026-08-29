"""
train_model.py
--------------
Runs the WHOLE machine-learning pipeline end to end and writes the pickle
files that app.py loads.

    python train_model.py

Steps performed (step 3 - EDA - lives in eda.py, not here):
    2. Dataset loading
    4. Preprocessing          (leakage removal, duplicates, train/test split)
    5. Feature engineering    (features.engineer_features + encoders)
    6. Multiple models        (7 regressors compared with cross-validation)
    7. Hyper-parameter tuning (GridSearchCV on the best families)
    8. Evaluation             (R2 / MAE / RMSE on the untouched test set)
    9. Pickle generation      (models/salary_model.pkl + models/model_meta.pkl)
"""

import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor,
                              HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

import features as F

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = "ds_salaries.csv"
MODEL_DIR = "models"


def banner(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# ==========================================================================
# STEP 2 - DATASET
# ==========================================================================
def load_data():
    banner("STEP 2  |  DATASET")
    df = pd.read_csv(DATA_PATH)
    print("Raw shape          : {} rows x {} columns".format(*df.shape))
    print("Missing values     :", int(df.isnull().sum().sum()))
    print("Exact duplicates   :", int(df.duplicated().sum()))
    return df


# ==========================================================================
# STEP 4 - PREPROCESSING
# ==========================================================================
def preprocess(df):
    banner("STEP 4  |  PREPROCESSING")

    # 4.1 Drop target-leaking columns ------------------------------------
    # `salary` is the same pay in local currency and `salary_currency` names
    # that currency. Given both, salary_in_usd is a fixed FX multiplication -
    # the model would score ~1.00 R2 and would have learned nothing useful.
    df = df.drop(columns=F.LEAKY_COLUMNS)
    print("4.1 dropped leaky columns :", F.LEAKY_COLUMNS)

    # 4.2 Drop exact duplicate rows --------------------------------------
    # The dataset has no employee id, so ~1171 rows are byte-identical to
    # another row. If we keep them, the SAME row can land in train *and*
    # test, and the test score measures memorisation instead of skill.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("4.2 dropped duplicates    : {}  ->  {} rows kept".format(
        before - len(df), len(df)))

    # 4.3 Look at the target range ---------------------------------------
    # A handful of records are noisy (a $5k and a $450k entry both exist).
    # We keep them, but the log transform in step 6 stops those extremes
    # from dominating the squared error.
    print("4.3 target range          : ${:,.0f} - ${:,.0f}".format(
        df[F.TARGET].min(), df[F.TARGET].max()))
    return df


# ==========================================================================
# STEP 5 - FEATURE ENGINEERING + ENCODING PIPELINE
# ==========================================================================
def build_preprocessor():
    """ColumnTransformer that turns the engineered frame into a numeric matrix."""
    return ColumnTransformer(
        transformers=[
            # Ordered categories -> a single integer that respects the order
            ("ordinal", OrdinalEncoder(
                categories=[F.EXPERIENCE_ORDER, F.COMPANY_SIZE_ORDER],
                handle_unknown="use_encoded_value", unknown_value=-1,
            ), F.ORDINAL_FEATURES),

            # Unordered categories -> one-hot.
            # min_frequency=10 folds every rare job title / country into one
            # shared "infrequent" column, which tames the 93-title and
            # 78-country long tails without hand-written rules.
            ("nominal", OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=10, sparse_output=False,
            ), F.NOMINAL_FEATURES),

            # Already numeric -> standardise (matters for Ridge / Lasso)
            ("numeric", StandardScaler(), F.NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


# ==========================================================================
# STEP 6 - MULTIPLE MODELS
# ==========================================================================
def candidate_models():
    return {
        "Linear Regression":    LinearRegression(),
        "Ridge":                Ridge(random_state=RANDOM_STATE),
        "Lasso":                Lasso(random_state=RANDOM_STATE, max_iter=5000),
        "Decision Tree":        DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest":        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting":    GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def wrap(model, preprocessor):
    """preprocessing -> model, with the target learned in log space.

    Salaries are right-skewed, so we fit on log1p(salary) and invert with
    expm1. TransformedTargetRegressor does the inversion automatically, which
    means every metric printed below is already in plain US dollars.
    """
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", preprocessor), ("model", model)]),
        func=np.log1p, inverse_func=np.expm1,
    )


def compare_models(X_train, y_train):
    banner("STEP 6  |  MULTIPLE MODELS  (5-fold CV on the training set)")
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in candidate_models().items():
        t0 = time.time()
        est = wrap(model, build_preprocessor())
        r2 = cross_val_score(est, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        mae = -cross_val_score(est, X_train, y_train, cv=cv,
                               scoring="neg_mean_absolute_error", n_jobs=-1)
        rows.append({"Model": name,
                     "CV R2": r2.mean(),
                     "CV R2 std": r2.std(),
                     "CV MAE ($)": mae.mean(),
                     "Fit time (s)": time.time() - t0})
        print("  {:<22} R2={:.4f} (+/-{:.4f})   MAE=${:,.0f}".format(
            name, r2.mean(), r2.std(), mae.mean()))
    return (pd.DataFrame(rows)
              .sort_values("CV R2", ascending=False)
              .reset_index(drop=True))


# ==========================================================================
# STEP 7 - HYPER-PARAMETER TUNING
# ==========================================================================
PARAM_GRIDS = {
    "Ridge": {"regressor__model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
    "Lasso": {"regressor__model__alpha": [0.0001, 0.001, 0.01, 0.05]},
    "Decision Tree": {
        "regressor__model__max_depth": [4, 6, 8, 12],
        "regressor__model__min_samples_leaf": [5, 10, 20],
    },
    "Random Forest": {
        "regressor__model__n_estimators": [300, 600],
        "regressor__model__max_depth": [8, 12, None],
        "regressor__model__min_samples_leaf": [1, 4, 8],
    },
    "Gradient Boosting": {
        "regressor__model__n_estimators": [200, 400],
        "regressor__model__learning_rate": [0.03, 0.05, 0.1],
        "regressor__model__max_depth": [2, 3, 4],
        "regressor__model__subsample": [0.8, 1.0],
    },
    "HistGradientBoosting": {
        "regressor__model__learning_rate": [0.03, 0.05, 0.1],
        "regressor__model__max_leaf_nodes": [15, 31],
        "regressor__model__min_samples_leaf": [10, 20, 40],
    },
}


def tune(name, X_train, y_train):
    grid = PARAM_GRIDS.get(name)
    est = wrap(candidate_models()[name], build_preprocessor())
    if not grid:                      # e.g. plain Linear Regression
        est.fit(X_train, y_train)
        print("  {:<22} (no hyper-parameters to tune)".format(name))
        return est, {}, float("nan")
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(est, grid, cv=cv, scoring="r2", n_jobs=-1)
    gs.fit(X_train, y_train)
    clean = {k.replace("regressor__model__", ""): v
             for k, v in gs.best_params_.items()}
    print("  {:<22} best CV R2={:.4f}   {}".format(name, gs.best_score_, clean))
    return gs.best_estimator_, clean, gs.best_score_


# ==========================================================================
# STEP 8 - EVALUATION
# ==========================================================================
def evaluate(est, X, y):
    pred = est.predict(X)
    return {
        "R2":     r2_score(y, pred),
        "MAE":    mean_absolute_error(y, pred),
        "RMSE":   float(np.sqrt(mean_squared_error(y, pred))),
        "MAPE_%": float(np.mean(np.abs((y - pred) / y)) * 100),
    }


def main():
    df = load_data()
    df = preprocess(df)

    banner("STEP 5  |  FEATURE ENGINEERING")
    X = F.engineer_features(df)
    y = df[F.TARGET].values
    print("Engineered columns :", list(X.columns))
    print("Feature matrix     :", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)
    print("Train / Test split : {} / {}".format(len(X_train), len(X_test)))

    leaderboard = compare_models(X_train, y_train)
    print("\nLeaderboard:\n" + leaderboard.to_string(index=False))

    banner("STEP 7  |  HYPER-PARAMETER TUNING  (top 3 families)")
    top3 = leaderboard["Model"].head(3).tolist()
    print("Tuning:", top3, "\n")
    tuned = {}
    for name in top3:
        est, params, cvscore = tune(name, X_train, y_train)
        tuned[name] = {"estimator": est, "params": params, "cv_r2": cvscore}

    banner("STEP 8  |  EVALUATION  (untouched 20 % test set)")
    results = []
    for name, info in tuned.items():
        m = evaluate(info["estimator"], X_test, y_test)
        results.append({"Model": name, "Tuned CV R2": info["cv_r2"], **m})
        print("  {:<22} R2={:.4f}  MAE=${:,.0f}  RMSE=${:,.0f}  MAPE={:.1f}%".format(
            name, m["R2"], m["MAE"], m["RMSE"], m["MAPE_%"]))

    results_df = (pd.DataFrame(results)
                    .sort_values("R2", ascending=False)
                    .reset_index(drop=True))
    best_name = results_df.loc[0, "Model"]
    best_est = tuned[best_name]["estimator"]
    print("\n>>> BEST MODEL:", best_name)

    # Refit the winner on 100 % of the data before shipping it ------------
    print("Refitting the winner on the full dataset before pickling...")
    best_est.fit(X, y)

    # ======================================================================
    # STEP 9 - PICKLE GENERATION
    # ======================================================================
    banner("STEP 9  |  PICKLE GENERATION")
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "salary_model.pkl")
    joblib.dump(best_est, model_path)

    meta = {
        "best_model_name": best_name,
        "best_params": tuned[best_name]["params"],
        "test_metrics": {k: v for k, v in results_df.iloc[0].items()
                         if k != "Model"},
        "leaderboard": leaderboard.to_dict("records"),
        "tuned_results": results_df.to_dict("records"),
        "feature_columns": list(X.columns),
        "n_rows_used": int(len(df)),
        "target_median": float(np.median(y)),
        # dropdown options for the Streamlit UI, most common first
        "job_titles": df["job_title"].value_counts().index.tolist(),
        "employee_residences": df["employee_residence"].value_counts().index.tolist(),
        "company_locations": df["company_location"].value_counts().index.tolist(),
        "work_years": sorted(int(v) for v in df["work_year"].unique()),
        "experience_levels": F.EXPERIENCE_ORDER,
        "employment_types": ["FT", "PT", "CT", "FL"],
        "company_sizes": F.COMPANY_SIZE_ORDER,
        "remote_ratios": [0, 50, 100],
    }
    meta_path = os.path.join(MODEL_DIR, "model_meta.pkl")
    joblib.dump(meta, meta_path)

    for p in (model_path, meta_path):
        print("  saved {}  ({:.1f} KB)".format(p, os.path.getsize(p) / 1024))

    banner("DONE - now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
