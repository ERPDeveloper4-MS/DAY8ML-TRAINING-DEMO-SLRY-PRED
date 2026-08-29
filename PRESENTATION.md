## Opening

> "Good morning. My project is **Data Science Salary Prediction**.
> I built a system that tells you how much a data job should pay.
> You enter the job details, and it gives you a salary in dollars."

---

### 1. Problem

> "First, the problem.
> When a student gets a job offer, they don't know if it is good or bad.
> So I made a tool that predicts the salary.
> The answer is a **number**, not yes or no. So this is a **regression** problem."

---

### 2. Dataset

> "I took the dataset from Kaggle — *Data Science Salaries 2023*.
> It has **3,755 rows and 11 columns**.
> Each row is one person's job — their title, country, experience, and salary.
> Good news: there were **no missing values**."

*Show: the CSV file*

---

### 3. EDA

> "Then I studied the data and made **8 charts**.
> I found three main things:
>
> One — **experience matters most.** A fresher gets 61,000 dollars. A senior gets 148,000. That is more than double.
>
> Two — **country matters a lot.** Same job: 147,000 dollars in America, but only 20,000 in India. Seven times difference.
>
> Three — this was surprising — **work from home makes no difference.** I thought remote jobs pay more. But the data said no."

*Show: the **EDA & Insights** tab*

---

### 4. Preprocessing

> "Now cleaning. I did two things.
>
> **First, I removed two columns — `salary` and `salary_currency`.**
> Why? Because `salary` is the same answer in another currency.
> It is like giving a student the answer key during the exam.
> The model would score 100 percent, but it learned nothing.
>
> **Second, I removed 1,171 duplicate rows.**
> The same row was written twice.
> There is no ID number, so I cannot tell if it is two people or one person counted twice.
> So 3,755 rows became **2,584 rows**."

*Show: `train_model.py`, lines 68 to 93*

**This step is the most important one in the project.**

---

### 5. Feature Engineering

> "Then I created **4 new columns**.
>
> The biggest one is **job category**. There were 93 different job titles. Many appeared only two or three times. That is too few to learn from.
> So I grouped them into **8 families** — like putting many subjects into a few streams.
> For example, *Data Scientist*, *Applied Scientist* and *Research Scientist* all go into one group.
>
> I also made: remote type, cross-border flag, and years since 2020."

---

### 6. Multiple Models

> "Next I tried **7 different models** — Linear, Ridge, Lasso, Decision Tree, Random Forest, and two Boosting models.
> I did not pick one and hope. I compared all of them.
> **Ridge won.**"

*Show: the **Model Performance** tab*

---

### 7. Hyperparameter Tuning

> "Then I tuned the top 3 models using **GridSearchCV**.
> It tries many settings and keeps the best one.
> For Ridge, the best setting was **alpha equals 1.0**."

---

### 8. Evaluation

> "Final result on unseen test data:
> **R-squared is 0.40. Average error is 36,930 dollars.**
>
> I will be honest — 0.40 is not very high.
> But that is the truth for this data.
>
> Why? The dataset does not have company name. It does not have skills. It does not have real years of experience.
> Two people can both be *Senior Data Scientist in America*. One earns 120,000, one earns 250,000.
> The model can only guess the middle.
>
> I could have got 100 percent by keeping the salary column. But that would be cheating, not learning."

---

### 9. Pickle File

> "Then I saved the model using **joblib**.
> I saved **two files**.
> One has the full model. One has the scores and dropdown lists.
> This way the app just loads the file. It does not train again every time."

*Show: the `models` folder*

---

### 10. Application Code

> "Then I built the web app using **Streamlit**.
> It is one file — `app.py`.
> On the left you enter job details. On the right you get the answer.
> It has 5 tabs and both **light mode and dark mode**."

---

### 11. Deployment

> "To run it, the command is `streamlit run app.py`.
> All the libraries are listed in `requirements.txt`.
> It can also be put online free using Streamlit Cloud."

---

### 12. Final Prediction System — Live Demo

> "Now let me show you live."

**Demo 1** — Senior, Machine Learning Engineer, US, Medium company

> "Senior ML Engineer in America. It says about **185,000 dollars**."

**Demo 2** — Entry level, Data Analyst, India, Small company, fully remote

> "Now a fresher Data Analyst in India. It says about **13,000 dollars**.
> You can see the model understood both experience and country."

**Then open** *"Show exactly what was fed to the model"*

> "And here you can see my 4 new columns being created live."

---

### Closing

> "So in short — I cleaned the data honestly, compared 7 models, tuned the best one, and built a working web app.
>
> The model explains about 40 percent of salary. The typical error is 37,000 dollars.
>
> The most important thing I learned is this: **removing the leaky column was necessary.**
> Keeping it gives a perfect-looking score that means nothing.
>
> Thank you. Any questions?"

---

## If they ask a question

**"Why is your accuracy low?"**

> "Because the data has no company name, no skills, no real years of experience. Same job title can pay 120,000 or 250,000. It is a data limit, not a code mistake."

**"Why did simple Ridge beat Random Forest?"**

> "Because my data is small — only 2,000 training rows. Big models learn the noise. Ridge is simple, so it worked better."

**"Why remove 31 percent of rows?"**

> "Because they were exact duplicates. If the same row goes into training and testing, the test score becomes fake."

**"Which inputs matter most?"**

> "Five of them carry 97 percent of the power — job category, job title, experience level, employee country and company country. Remote ratio contributes exactly zero."

**"How can you improve it?"**

> "Better data, not a better model. If I had company name and skills, the score would go up a lot."

---

*If something breaks during the demo, say "One moment, let me restart the app", then run `streamlit run app.py`. Stay calm — it looks fine.*
