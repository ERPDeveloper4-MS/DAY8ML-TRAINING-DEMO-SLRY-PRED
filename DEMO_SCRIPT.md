# Demo Script — 12 Steps in Under 10 Minutes

Speaking notes for presenting this project. Each step has **what to say** (read it
almost word for word) and **what to show** on screen.

**Before you start:** open a terminal in this folder, and have `notebook.ipynb`
and the browser ready.

```
venv\Scripts\streamlit run app.py
```

---

## 1. Problem

**Say:**
- I built a system that predicts the annual salary of a data professional in US dollars.
- It is a **regression** problem — the answer is a number, not a category.
- The use case is a fresher or a recruiter checking whether an offer is reasonable.

**Show:** the running app, before touching anything.

---

## 2. Dataset

**Say:**
- *Data Science Salaries 2023* from Kaggle — **3,755 rows, 11 columns**, years 2020 to 2023.
- Zero missing values, so no imputation was needed.
- The target column is `salary_in_usd`, already currency-converted.

**Show:** `notebook.ipynb` §2 — the data dictionary table.

---

## 3. EDA

**Say:**
- I made **8 charts**, and every chart has its conclusion written underneath it.
- Three things drive salary: **what the job is, how senior you are, and which country you live in.**
- Two findings went against expectations:
  - **Remote work has no effect** — hybrid roles actually show the *lowest* median, because they cluster in lower-paying countries.
  - **Medium companies pay more than large ones**, so "bigger is better" is false here.

**Show:** `images/` — open `02_experience_level.png`, `03_country.png`, `05_remote_ratio.png`.

---

## 4. Preprocessing

**Say:**
- Two cleaning operations, both with a reason.
- **Dropped `salary` and `salary_currency` — they leak the answer.** For the 3,224 rows already in USD, `salary` is *identical* to the target. Keeping them scores R² ≈ 1.00 while learning nothing.
- **Dropped 1,171 exact duplicate rows** (3,755 → 2,584). The file has no employee ID, so identical rows would land in both train and test and inflate the score.
- Then an 80/20 split → 2,067 train, 517 test.

**Show:** `train_model.py` lines 68–93.

> This is the step that earns the most marks. Do not rush it.

---

## 5. Feature Engineering

**Say:**
- I created **4 new columns**:
  - `job_category` — 93 job titles collapsed into 8 families
  - `remote_type` — readable version of remote ratio
  - `is_cross_border` — does the employee live in a different country from the company
  - `years_since_2020` — lets a linear model treat the yearly rise as one slope
- Encoding: **ordered** categories (seniority, company size) as ordered numbers; **unordered** ones as one-hot with `min_frequency=10`, which folds rare titles and countries into a single bucket.
- All of it lives in `features.py` so training and the live app use the **exact same code** — that prevents train/serve skew.

**Show:** `features.py`, then the app's "Show exactly what was fed to the model" expander.

---

## 6. Multiple Models

**Say:**
- I compared **7 models** with 5-fold cross-validation: Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting, HistGradientBoosting.
- **Ridge won** with CV R² 0.4313.
- I trained on `log(salary)` because salaries are right-skewed, and the pipeline converts predictions back to dollars automatically.

**Show:** app → **Model Performance** tab → the leaderboard.

**If asked why Lasso is negative:** it ran at its default `alpha=1.0`, but the target is in log space around 11.8, so that penalty crushes every coefficient to zero. It is a live demonstration of why step 7 exists.

---

## 7. Hyperparameter Tuning

**Say:**
- `GridSearchCV` on the top 3 models, 5-fold, scored on R².
- Ridge → best `alpha = 1.0`.
- HistGradientBoosting → `learning_rate 0.05`, `max_leaf_nodes 15`, `min_samples_leaf 20`.

**Show:** `train_model.py` lines 178–217.

---

## 8. Evaluation

**Say:**
- Final scores on the **untouched 20% test set**: **R² 0.4006, MAE $36,930, RMSE $51,205.**
- Being honest: R² of 0.40 is modest, and that is the truth for this dataset.
- The reason is what the data does **not** have — no company name, no skills, no actual years of experience. Two people can both be `SE / Data Scientist / US` and earn $120k and $250k.
- I also measured which inputs matter: **5 of 11 features carry 97% of the predictive power.** I verified this by retraining with only those 5 — R² only dropped from 0.4006 to 0.3988.

**Show:** app → **Model Performance** tab → the metric cards.

> Saying "I could have scored 1.00 by keeping the leaky column, but that would be
> cheating" turns a modest score into evidence you understood the problem.

---

## 9. Pickle File Generation

**Say:**
- I saved **two** files with `joblib`.
- `salary_model.pkl` — the **entire pipeline**, encoders included, not just the model. Ship only the model and you would have to rebuild the encoders in the app, which is how train/serve skew happens.
- `model_meta.pkl` — the metrics and the dropdown lists, so `app.py` hardcodes nothing.
- The winner is refitted on all 2,584 rows before saving; the reported metrics still come from the held-out test.

**Show:** `models/` folder, then `train_model.py` lines 277–310.

---

## 10. Application Code

**Say:**
- A single-file Streamlit app, `app.py`.
- Sidebar collects the 8 inputs; three tabs show the prediction, the model scores, and a data explorer.
- Loaders are cached so the pickle is read once, not on every click.
- If the pickle is missing it shows a plain instruction to run `train_model.py` instead of a traceback.

**Show:** the app itself, and the sidebar form.

---

## 11. Deployment

**Say:**
- Runs locally with `streamlit run app.py`.
- `requirements.txt` pins every dependency — scikit-learn is pinned **exactly**, because pickles are not compatible across versions.
- For Streamlit Community Cloud: push to GitHub, connect the repo, set the main file to `app.py`. The `models/*.pkl` files must be committed.

**Show:** `requirements.txt`.

---

## 12. Final Prediction System

**Say:**
- The whole prediction is three lines: build a one-row DataFrame, run `engineer_features`, call `model.predict`.
- The app shows a **±MAE band**, and labels it honestly as an average-error band, **not** a confidence interval.
- It also shows real salaries of similar people from the dataset, so the user can sanity-check the number.

**Show — do these three live:**

| Profile | Expected |
|---|---|
| SE · Machine Learning Engineer · US · Medium | ≈ $185,000 |
| EN · Data Analyst · IN · Small · fully remote | ≈ $13,000 |
| EX · Data Architect · US · Large | high six figures |

Then open **"Show exactly what was fed to the model"** to reveal the four
engineered columns appearing live.

---

## Closing line

> "The model explains about 40% of salary variation with a typical error of
> $37,000. That is modest, and it is honest — the dataset simply does not contain
> company, skills, or real years of experience. The most valuable thing I found
> was that dropping the two leaky columns was essential: keeping them gives a
> perfect-looking score that means nothing."

---

## If something breaks

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | You are not in the venv — use `venv\Scripts\python` |
| `AttributeError: _RemainderColsList` | scikit-learn version mismatch → re-run `python train_model.py` |
| App says files missing | Run `python train_model.py` first |
| Notebook can't find `features` | Start Jupyter from **inside** this folder |
