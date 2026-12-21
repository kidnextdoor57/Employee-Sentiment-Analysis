# Employee Sentiment Analysis

Sentiment analysis of **2,191 internal emails** written by **10 employees** between **January 2010 and December 2011**. A pretrained BERT model scores every email; the scores are then used to rank employees, flag possible flight risks, track sentiment over time and test whether simple email features can predict sentiment.

**Contents:** [Highlights](#highlights) · [Project overview](#project-overview) · [Dataset](#dataset) · [Methodology and findings](#methodology-and-findings) · [Limitations](#limitations) · [Getting started](#getting-started) · [Project structure](#project-structure)

---

## Highlights

### 1. Top three most positive and most negative employees

Employees are ranked by **total sentiment score** (number of positive emails minus number of negative emails).

**Most positive**

| Rank | Employee | Total score |
|:---:|---|:---:|
| 1 | bobette.riner@ipgdirect.com | 46 |
| 2 | lydia.delgado@enron.com | 30 |
| 3 | johnny.palmer@enron.com | 29 |

**Most negative** (the three lowest totals)

| Rank | Employee | Total score |
|:---:|---|:---:|
| 1 | rhonda.denton@enron.com | -2 |
| 2 | don.baughman@enron.com | 3 |
| 3 | kayne.coulter@enron.com | 7 |

> Only rhonda.denton has a net negative score. The other two are the lowest of a mostly positive group.

### 2. Employees flagged as flight risks

An employee is flagged when they send **at least 4 negative emails within a rolling 30-day window**. The table shows each employee's peak count, from highest to lowest.

| Employee | Peak negative emails in 30 days |
|---|:---:|
| lydia.delgado@enron.com | 11 |
| don.baughman@enron.com | 10 |
| johnny.palmer@enron.com | 10 |
| kayne.coulter@enron.com | 10 |
| rhonda.denton@enron.com | 9 |
| john.arnold@enron.com | 9 |
| patti.thompson@enron.com | 9 |
| eric.bass@enron.com | 8 |
| sally.beck@enron.com | 8 |
| bobette.riner@ipgdirect.com | 7 |

All 10 employees reach the threshold of 4, so the flag on its own does not separate them; the peak counts are more informative.

### 3. Key insights

- **Emails lean positive.** Roughly 47% of emails are Positive, 38% Negative and 15% Neutral. Positive emails outnumber negative ones in most months, and the gap widens from about mid-2011.
- **BERT's scores are polarised.** Most emails score 1 or 5, and very few score 2.
- **The flight-risk flag is not selective.** Every employee exceeds the threshold (peaks of 7-11 negative emails in 30 days).
- **Burst risk and net sentiment tell different stories.** lydia.delgado has the highest negative burst (11) but the second-highest total score (30), because she is also the highest-volume sender (284 emails).
- **Three employees stand out on both measures.** don.baughman, kayne.coulter and rhonda.denton combine high negative bursts (9-10) with the lowest total scores.
- **Monthly rankings are volatile.** 8 of 10 employees take the "most positive" spot in at least one month, and the "most negative" spot rotates across all 10. With about 9 emails per employee per month, single-month scores are noisy.
- **Simple email features do not predict sentiment.** The strongest correlation with sentiment is -0.21 (number of question marks), and a Linear Regression model explains only about 4% of the variance on the test set.

### 4. Recommendations

1. **Use the flags as a prompt for a supportive check-in, not as a conclusion.** Combine them with other information such as workload, engagement surveys or manager feedback.
2. **Start with employees flagged on both measures:** don.baughman, kayne.coulter and rhonda.denton, followed by lydia.delgado (highest burst).
3. **Make the flag more selective.** A threshold of 10 negative emails in 30 days would shortlist 4 employees (lydia.delgado, don.baughman, johnny.palmer, kayne.coulter). Normalising by each person's email volume would also help.
4. **Compare employees fairly.** Use the share of negative emails or the average score per email instead of summed scores, and track trends over quarters rather than single months.
5. **Validate the labels.** Check BERT's scores against a manually labelled sample, or try a model trained on workplace text, and score more than the first 512 characters of each email.
6. **Predict sentiment from the text itself.** Use TF-IDF or sentence embeddings instead of length and punctuation features.

---

## Project overview

**Objective:** measure employee sentiment from email text, identify employees who may be at risk of disengaging, rank employees over time, and test whether sentiment can be predicted from simple email features.

```
Raw emails -> clean text and dates -> BERT sentiment score (1-5) -> Negative / Neutral / Positive
           -> exploratory analysis and flight-risk detection
           -> employee scores (monthly, cumulative, overall) and monthly rankings
           -> feature engineering -> regression model
```

**Tools:** Python, pandas, NumPy, matplotlib, seaborn, scikit-learn, PyTorch, Hugging Face Transformers.

## Dataset

| Column | Description |
|---|---|
| `Subject` | Email subject line |
| `body` | Email text |
| `date` | Date sent |
| `from` | Sender's email address |

- **2,191 emails** from **10 senders** across **24 months** (Jan 2010 - Dec 2011).
- No missing values in any column.
- 1,251 unique subjects and 1,522 unique message bodies, so some messages are repeated (for example forwarded or templated emails).
- Emails per sender range from 172 (rhonda.denton) to 284 (lydia.delgado); bobette.riner is the only sender outside the `enron.com` domain.

---

## Methodology and findings

### 1. Sentiment labelling with BERT

- **Model:** `nlptown/bert-base-multilingual-uncased-sentiment`, which predicts a 1-5 star rating. The highest-scoring class (index 0-4) plus 1 gives the score.
- **Preparation:** dates are converted to datetimes and a year-month period is created; newline characters and `=` symbols are removed from the text; only the first 512 characters of each email are scored.
- **Categories:** scores 1-2 are **Negative**, 3 is **Neutral** and 4-5 are **Positive**.
- **Spot-check:** one email scored 2 (an apology for cancelling a lunch plan) reads as mildly negative, which is consistent with the label. This is a single example, not a formal validation.

### 2. Exploratory data analysis

**Raw scores.** The distribution is U-shaped: score 1 is the most common (about 770 emails), then 5 (about 575), 4 (about 460) and 3 (about 330); score 2 is rare (about 60).

![Raw sentiment scores](figures/Raw_sentiment_1-5.png)

**Sentiment categories.** About 1,030 emails are Positive, 830 Negative and 330 Neutral.

![Sentiment label distribution](figures/Sentiment_Label_Distribution.png)

**Most positive emails sent.** lydia.delgado (135), bobette.riner (114), john.arnold (114), patti.thompson (110) and johnny.palmer (109). These are raw counts, so they partly reflect how many emails each person sends.

**Trend over time.** Positive emails outnumber negative ones in most months, but the two lines come close or cross in a few (for example January and April 2010). From about mid-2011 positive emails clearly lead (roughly 41-50 against 30-36 per month). Neutral emails stay low throughout (about 6-22 per month) and negative volume shows no strong long-term trend.

![Emails per month by sentiment](figures/Emails_per_month_by_sentiment.png)

### 3. Flight-risk detection

The `flight_risk` function keeps only negative emails, sorts them by date and, for each sender, counts the negative emails inside a rolling 30-day window. Senders whose peak count reaches the threshold (4) are flagged. All 10 employees are flagged, with peaks between 7 and 11 (full list in the [Highlights](#2-employees-flagged-as-flight-risks)).

![Flight risk chart](figures/Flight_Risk_negative_sent_in_30_days.png)

### 4. Employee scoring and ranking

Each email is converted to a score (Positive = +1, Neutral = 0, Negative = -1) and summed per employee. This gives a **monthly score** (240 rows = 10 employees x 24 months), a **cumulative score** (running total) and an **overall total score**. The ten totals add up to 203, which equals the number of positive emails minus the number of negative emails.

| Rank | Employee | Emails sent | Total score | Peak negative emails in 30 days |
|:---:|---|:---:|:---:|:---:|
| 1 | bobette.riner@ipgdirect.com | 217 | 46 | 7 |
| 2 | lydia.delgado@enron.com | 284 | 30 | 11 |
| 3 | johnny.palmer@enron.com | 213 | 29 | 10 |
| 4 | patti.thompson@enron.com | 225 | 27 | 9 |
| 5 | sally.beck@enron.com | 227 | 22 | 8 |
| 6 | john.arnold@enron.com | 256 | 21 | 9 |
| 7 | eric.bass@enron.com | 210 | 20 | 8 |
| 8 | kayne.coulter@enron.com | 174 | 7 | 10 |
| 9 | don.baughman@enron.com | 213 | 3 | 10 |
| 10 | rhonda.denton@enron.com | 172 | -2 | 9 |

![Employee sentiment ranking](figures/Employee_Sentiment_Ranking.png)

Because the scores are sums, they depend on how many emails a person writes as well as on their tone.

### 5. Monthly rankings

For every month, the three employees with the highest monthly score (most positive) and the three with the lowest (most negative) are identified. Ties are broken alphabetically by sender address.

- The most positive spot rotates: 8 of the 10 employees rank #1 in at least one month, and none for more than 4 of the 24 months (eric.bass, john.arnold and patti.thompson lead 4 months each). rhonda.denton and don.baughman never rank #1 but do appear at #2 and #3.
- The most negative spot rotates across all 10 employees. bobette.riner occupies it most often (4 months) even though she has the highest overall total. Part of this may come from the alphabetical tie-break, which favours addresses that sort first.

### 6. Feature engineering

Seven numeric features were created from each email:

| Feature | Meaning |
|---|---|
| `message_len` | Number of characters |
| `word_count` | Number of words |
| `exclamations_num` | Number of `!` |
| `questions_num` | Number of `?` |
| `is_reply` | 1 if the subject starts with "RE:" |
| `no_subject` | 1 if the email has no subject |
| `month_index` | Months since the start of the data (1-24) |

**Correlation (Spearman).** `message_len` and `word_count` are almost perfectly correlated (0.97), so `message_len` is dropped. All features have weak correlations with sentiment: the strongest is `questions_num` (-0.21), then `exclamations_num` (+0.08), and the rest are within +/-0.06.

![Spearman correlation heatmap](figures/Spearman_Correlation.png)

**Distributions and skewness.** `word_count` is right-skewed, and the two count features are concentrated at 0. A log transform (`word_count`) and a square-root transform (`exclamations_num`, `questions_num`) are applied. Skewness afterwards is -0.62, 2.96 and 6.38; the count features stay skewed because most of their values are zero.

![Feature distributions](figures/Feature_Distributions.png)

**Preprocessing pipeline.** The feature steps are wrapped in scikit-learn components so training and test data are processed identically: `feature_extract` -> `Dropper` -> `ColumnTransformer` (log / square-root transforms) -> `StandardScaler`.

### 7. Predictive modelling

- **Task:** predict the 1-5 sentiment score (regression) from the engineered features.
- **Split:** 80/20 train/test split (1,752 training and 439 test emails, `random_state = 43`) and 5-fold cross-validation on the training set.
- **Models:** Linear Regression against a Dummy baseline that always predicts the average score.

**Cross-validation results**

| Model | RMSE | MAE | R² |
|---|:---:|:---:|:---:|
| Linear Regression | 1.589 | 1.412 | 0.052 |
| Dummy baseline | 1.633 | 1.458 | -0.002 |

**Test-set results (Linear Regression):** MAE 1.46, MedAE 1.80, RMSE 1.64, R² 0.036.

The test results are consistent with cross-validation, so there is no sign of overfitting, but the model explains less than 4% of the variance. Its predictions stay in a narrow band around 2.5-3.5 whatever the true score is, so length, punctuation, reply / subject flags and time carry very little information about the sentiment BERT detects from the wording.

![Diagnostic plots](figures/Diagnostic_Plots_Actual_vs_Predicted_and_Residuals.png)

---

## Limitations

- Sentiment labels are **model estimates**, not human annotation. The BERT model was trained on product reviews rather than workplace emails, and only the first 512 characters of each email are scored. The labels were only spot-checked.
- Sentiment is an indirect signal. A "flight risk" flag is a heuristic and does not show that someone intends to leave.
- Summed scores depend on email volume, and monthly scores rest on only about 9 emails per employee.
- Some email bodies are repeated, which can over-weight templated messages.
- Individual-level results are sensitive; handle them with care and in line with your data-privacy obligations.

## Getting started

**Requirements:** Python 3 and the following packages.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn torch transformers jupyter
```

**Run the analysis**

1. Place `training_sentiment.csv` in the `data/` folder.
2. Update the file path in the data-loading cell of the notebook so it points to your copy of the CSV.
3. Open `sentiment_analysis.ipynb` in Jupyter and run the cells from top to bottom. The first run downloads the BERT model, and the labelling step can take a while.
4. Charts are saved as PNG files named after their titles; the copies in `figures/` are the ones shown in this README.

## Project structure

```
Employee-Sentiment-Analysis/
├── README.md
├── sentiment_analysis.ipynb   # full analysis: labelling, EDA, scoring, rankings, modelling
├── data/
│   └── training_sentiment.csv # email dataset
└── figures/                   # charts used in this README
```
