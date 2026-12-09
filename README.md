# audio-churn-prediction-JR-FT
Kaggle project: predicting churn for an audio streaming service

## The task

The data is the activity log of a music streaming app: one row per user action (playing a song, a thumbs up,
an ad, a visit to the Downgrade page...), from 1 October to 20 November 2018.
The test log stops at a cut-off on **20 November 2018**. For every test user we predict whether they churn
(reach the `Cancellation Confirmation` page) in the **10 days after the cut-off** (1) or not (0).

Submissions are scored with **balanced accuracy**.

**How we copy that in the training data** (notebook 05): we pick a cut-off in the training log (10 November),
build features only from data before it, and label a user 1 if they cancel in the following 10 days.
Notebook 17 repeats this at three cut-offs (27 October, 3 November, 10 November) to get more training examples.

## Repository structure

```
Data/
  raw/          train.parquet, test.parquet, example_submission.csv (from Kaggle, not on GitHub)
  processed/    feature tables and settings written by the notebooks (not on GitHub)
notebooks/
  01_eda.ipynb                       exploratory analysis of the raw data
  02_features.ipynb ... 04           first features and baseline (earlier label: churn at any time)
  05_cutoff_setup.ipynb              the 10-day task: cut-off, labels, 17 features
  06, 07                             holdout vs cross-validation; 10-fold CV chosen
  08_model1 ... 13_model5_final      logistic regression series (Models 1-5)
  14_knn.ipynb                       k-nearest neighbours
  15_trees.ipynb                     decision tree, random forest, LightGBM
  16_ensemble.ipynb                  train/test shift, new features, logistic regression + LightGBM ensemble
  17_more_data.ipynb                 final model: three cut-off dates + listening features
  18_lda_qda.ipynb                   LDA and QDA (equal priors)
  19_model4c_post_lasso.ipynb        Model 4c: Lasso selects the features, plain logistic regression refits them
src/
  churn_features.py                  shared feature code (labels, Model 3 features, notebook 16 and 17 features)
Potential models/                    submission files (CSVs not on GitHub)
submissions/                         submission files (not on GitHub)
requirements.txt
```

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
3. Run the notebooks in order. Later notebooks read what earlier ones save in `Data/processed/`:
   05 → 10 → 11 → 12 → 13, then 14–19. Notebook 17 only needs the raw data and
   `Data/processed/model4a_features.json` (from notebook 11); notebooks 18 and 19 need the Model 3 tables
   (notebook 10) and `model4a_features.json`.

## Results

All scores are balanced accuracy on the 10-day task. Cross-validation is 10-fold stratified (`random_state=42`)
unless noted; "fresh" = 10 folds × 5 repeats (`random_state=7`); "grouped" = user-grouped CV on the 10 November users.

| Model | Notebook | Cross-validation | Kaggle public |
|---|---|---|---|
| Always predict "stays" | 03 | 0.500 | |
| Model 1: logistic regression, 2 features | 08 | 0.563 | 0.529 |
| Model 2: logistic regression, 17 features | 09 | 0.633 | 0.593 |
| Model 3: logistic regression, 40 engineered features | 10 | 0.674 | 0.653 |
| Model 4a: logistic regression, 8 features (subset selection) | 11 | 0.692 | 0.670 |
| Model 4b: logistic regression, Lasso (32 features) | 12 | 0.680 | 0.657 |
| Model 5: Model 4a + tuned cut-off | 13 | 0.694 (fresh 0.689) | 0.667 |
| LDA, 8 features, equal priors | 18 | 0.685 | 0.665 |
| QDA, 8 features, regularised | 18 | 0.672 | 0.627 |
| Model 4c: post-Lasso logistic regression, 13 features | 19 | 0.683 (fresh 0.681) | 0.657 |
| KNN, k = 800, 8 features | 14 | fresh 0.674 | |
| Decision tree, depth 4 | 15 | fresh 0.667 | |
| Random forest | 15 | fresh 0.671 | |
| LightGBM, 40 features | 15 | fresh 0.687 | 0.647 |
| LightGBM without the 2 window features | 16 | 0.688 | 0.654 |
| Ensemble: logistic regression + LightGBM | 16 | fresh 0.696 | 0.674 |
| Ensemble + 17 new behavioural features | 16 | fresh 0.703 | 0.671 |
| **Ensemble, 3 cut-off dates + listening features (final)** | **17** | **grouped 0.716** | **0.678** |

The public leaderboard uses only part of the test users (a few dozen churners), so public scores move by about
±0.03 by chance. Models were chosen on the cross-validation scores.
