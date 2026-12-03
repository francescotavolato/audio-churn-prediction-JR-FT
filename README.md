# audio-churn-prediction-JR-FT
Kaggle project: predicting churn for an audio streaming service

## The task

The data is the activity log of a music streaming app: one row per user action (playing a song, a thumbs up,
an ad, a visit to the Downgrade page...), from 1 October to 20 November 2018.
For every test user we predict whether they churn (1) or stay (0).
A user counts as churned if they reached the `Cancellation Confirmation` page.

Submissions are scored with **balanced accuracy**.

## Repository structure

```
Data/
  raw/          train.parquet, test.parquet, example_submission.csv (from Kaggle, not on GitHub)
  processed/    feature tables written by 02_features.ipynb (not on GitHub)
notebooks/
  01_eda.ipynb        exploratory analysis of the raw data
  02_features.ipynb   builds one row of features per user, saves them to Data/processed/
  03_baseline.ipynb   logistic regression baseline, cross-validation, first submission
submissions/    submission files (not on GitHub)
src/            reusable code
requirements.txt
```

Run the notebooks in order: `03_baseline.ipynb` reads the feature tables that `02_features.ipynb` creates.

## Setup

1. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Download the competition data from Kaggle and put the three files in `Data/raw/`:
   ```
   kaggle competitions download -c churn-prediction-26-27 -p Data/raw
   ```
   (unzip it there if it arrives as a zip). The data files are too large for GitHub and are excluded by `.gitignore`.

## Results so far

| Model | Balanced accuracy (5-fold CV) |
|---|---|
| Always predict "stays" | 0.500 |
| Logistic regression, 7 features | 0.650 |
