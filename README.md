Carolina B. Prado - 20260528


Week 2: 16/Sept Practical Class

  Tested out "decision_tree" and "logistic_regression"
  
  - Logistic Regression is better as the Decision Tree model overfits the model a lot
  
  
  ex: logistic regression results
      
      
      Train accuracy: 0.680
      Test accuracy:  0.678
      Gap (train - test): +0.002 
    
    
    decision tree results
      Train accuracy: 0.829
      Test accuracy:  0.629
      Gap (train - test): +0.199


Week 3: 23/Sept Practical Class

  Learned how to run a diagnosis in our dataset and pre process (cleaning the data)
  ex on the results:
  
    logistic_regression results
      Train accuracy: 0.676
      Test accuracy:  0.657
      Gap (train - test): +0.019
      
    decision tree results
      Train accuracy: 0.792
      Test accuracy:  0.611
      Gap (train - test): +0.180
      
  With the preprocessing, the decision tree is still overfitting the model, and the logistic regression results is generalizing very well.

Week 4: 30/Sept Practical Class


  Changed the evaluation to 5-fold cross-validation and kept a locked test set apart (20%, not evaluated yet)
  Chose target encoder + robust scaler for the preprocessing 
  Added a fairness check: false positive rate (FPR) by race, compared to COMPAS's own score
  ex on the results:

  
    logistic_regression results (5-fold CV)
      Train accuracy: 0.675
      Validation accuracy: 0.672 (std 0.013)
      Gap (train - validation): +0.003

      
    false positive rate by race (people who did not reoffend but were predicted to)
      African-American   my model: 0.26   COMPAS: 0.45
      Caucasian          my model: 0.13   COMPAS: 0.23
      Hispanic           my model: 0.15   COMPAS: 0.23

      
  The logistic regression is generalizing very well (train and validation almost the same).
  My model makes fewer false positives than COMPAS, but African-American defendants are still wrongly flagged about 2x more than Caucasian defendants, even without race as a feature.


Week 5: 07/Oct Practical Class

  Added hyperparameter tuning with Optuna (TPE sampler), on the development set only, every candidate scored by 5-fold CV of the whole pipeline
  Added nested cross-validation to get an honest score for the tuned model (the best trial's score is optimistic)
  The fairness check now also shows people with unknown race ("unknown", 66 people) instead of silently dropping them
  ex on the results:

    decision tree (nested CV, tuned)
      Default: 0.611 (std 0.015), gap +0.084
      Tuned:   0.675 (std 0.020), gap +0.009
      Chosen: max_depth 9, min_samples_leaf 101, gini

  Tuning fixed the decision tree's overfitting: forcing every leaf to hold ~100 people stops it from memorising individuals.
  After tuning, decision tree, random forest and logistic regression are all tied (0.673-0.678, within one std).


Week 6: 14/Oct Practical Class

  Added two new ensembles: oblique random forest (splits are random linear combinations of features) and AdaBoost (shallow trees built one after another, each focusing on the rows the previous ones got wrong)
  Redid the random forest's search space: n_estimators fixed at 200 (more trees never overfit), tuning only the tree size and max_features
  Challenge 1: added 3 engineered features (priors_per_adult_year, has_juvenile_record, juv_felony_share), fixed formulas so no leakage
  ex on the results:

    random forest (nested CV, tuned)
      Default: 0.652 (std 0.019), gap +0.081
      Tuned:   0.678 (std 0.014), gap +0.011
      Chosen: max_depth 22, min_samples_leaf 42, max_features 0.5

    oblique random forest (nested CV, tuned)
      Default: 0.650 (std 0.009), gap +0.113
      Tuned:   0.682 (std 0.014), gap +0.011
      Chosen: max_depth 4, min_samples_leaf 2, n_components 10

    AdaBoost (nested CV, tuned)
      Default: 0.676 (std 0.012), gap +0.006
      Tuned:   0.682 (std 0.016), gap +0.005
      Chosen: max_depth 4, n_estimators 220, learning_rate 0.025

  Tuning fixed the forests' overfitting again (gap from ~0.08-0.11 down to 0.01). AdaBoost barely needed it: with stumps it was already not overfitting.
  All five models now land between 0.673 and 0.682 -- less than one std apart, so it's a tie: the limit is the information in these features, not the model.
  The engineered features helped only logistic regression (0.673 -> 0.678, better in 4 of 5 folds); the forest and AdaBoost didn't gain (folds go both ways).



Week 7 31/Oct 
Added three new models: gradient boosting, HistGradientBoosting (the same algorithm on binned features, much faster) and Naive Bayes (a fast probabilistic baseline)
  Changed how every model is judged: the pipeline now keeps out-of-fold probabilities (not just yes/no) and reports 8 metrics, but tunes and ranks on one: ROC-AUC
  Added a no-model floor (a dummy on the same folds) and a scoreboard (results/runs.csv): every run is kept with its untuned score, tuned score and floor
  The results file now has a confusion matrix
  ex on the results (ROC-AUC, nested CV, tuned):
    gradient boosting
      Untuned: 0.726
      Tuned:   0.727 (std 0.013)
      Chosen: n_estimators 480, learning_rate 0.016, max_depth 2, subsample 0.61
    decision tree
      Untuned: 0.582
      Tuned:   0.719 (std 0.012)
  Tuning matters most for the models that overfit by default (decision tree +0.14, both forests +0.04); the boosters and logistic regression were already good untuned.
  The top 5 (both forests, AdaBoost, both boosters) are all at 0.726-0.727: the corrected paired t-test can't separate them (p > 0.5). Logistic regression is only 0.004 behind.




  Week 8: 04/Nov Practical Class

  Added XGBoost: gradient boosting with extra brakes inside every split (gamma, reg_alpha, reg_lambda, min_child_weight), tuned with its own search space
  Added feature selection as a step of the pipeline, between preprocessing and the model: a VoteSelector where a random forest, gradient boosting and an L1 logistic regression vote, and a feature is kept with at least min_votes votes (tuned, 1 to 3)
  Selection is learned from the labels, so it is re-fit inside every fold (selecting on all rows first can make pure noise look like a good model)
  The pipeline caches the fitted preprocessing + selection steps during a run, so tuning the model doesn't refit them every trial
  The scoreboard and the results file now record the feature-selection setting, and every run prints the features the final model keeps
  ex on the results (ROC-AUC, nested CV, tuned):
    xgboost without selection
      Untuned: 0.723
      Tuned:   0.728 (std 0.014)
      Chosen: n_estimators 120, learning_rate 0.078, max_depth 4, gamma 1.83, reg_alpha 1.67
    xgboost with selection
      Untuned: 0.720
      Tuned:   0.726 (std 0.010)
      Chosen: n_estimators 403, learning_rate 0.021, max_depth 2, gamma 2.72, min_votes 2
      Features kept: 3 of 13 (age, priors_count, priors_per_adult_year)
    with vs without: difference -0.002, folds won 1/5, p = 0.38
  With only 3 of the 13 features, XGBoost is almost as good (-0.002, well inside the fold-to-fold std of ~0.013), and the corrected test can't tell them apart (p = 0.38).
  Tuned XGBoost without selection is now the top of the scoreboard (0.728), but it is tied with the other ensembles from week 7 (0.726-0.727).

  Week 9: 11/Nov Practical Class

  Made the pipeline work beyond COMPAS (option A: the Adult income data, still a yes/no question)
  main.py now takes the config file as an argument: python main.py (COMPAS, as before) or python main.py config_adult.yaml
  New config_adult.yaml with its own data, diagnostics, preprocessing and output sections; CV, models and search spaces unchanged
  Fixed what only worked for COMPAS: engineered features switched on per config, "?" placeholders become missing in every text column (not only the ones with spelling fixes), the fairness report compares with COMPAS's own score only when the data has one
  New src/predict.py: after the final refit, the 2,000 new people in adult_new.csv are predicted (same cleaning, no rows dropped) and saved to predictions/adult_new_predictions.csv
  The COMPAS run gives exactly the same numbers as before
  ex on the results (Adult, xgboost, CV on the development set):
    without selection, untuned
      ROC-AUC 0.905   accuracy 0.858   F1 0.664   (37 features)
    with selection, untuned
      ROC-AUC 0.913   accuracy 0.864   F1 0.686   (8 features)
    with selection, tuned (nested CV)
      ROC-AUC 0.908 (std 0.014)   accuracy 0.857   F1 0.664   (8 features)
      Chosen: n_estimators 299, learning_rate 0.161, max_depth 3, gamma 3.02, min_votes 1
  Selection keeps 8 of 37 features and none of the 25 anonymous v columns; dropping them raised ROC-AUC from 0.905 to 0.913
  Tuning didn't help here (0.908 vs 0.913 untuned, inside the fold-to-fold std of ~0.015): the config's default XGBoost was already good on this data. All three runs reach the targets (ROC-AUC >= 0.90, accuracy >= 0.855, F1 >= 0.66)

  Week 10: 18/Nov Practical Class

  Missing values: where the gaps are, why rows can't just be deleted (a deployed model can't delete a person), and the label trap
  Label trap: filling gaps with the mean of each class, on all rows, leaks the label (ROC-AUC 0.724 -> 0.790 in the class notebook) and can't run on new people, who have no label. Our imputers learn only from the features
  The numeric imputer is now chosen in the config (preprocessing.imputation.numeric_strategy): median, mean, knn, iterative (MICE, one completed dataset) or random_forest (missForest idea)
  Numeric columns are now scaled first, then imputed (KNN needs every column on one scale); with the median this gives exactly the same numbers as before
  The imputer is printed, saved in the report header and in a new imputer column of the scoreboard
  ex on the results (ROC-AUC, xgboost, untuned, CV):
    median          0.723 (std 0.016)   F1 0.607
    mean            0.723 (std 0.016)   F1 0.606
    knn             0.723 (std 0.014)   F1 0.611
    iterative       0.724 (std 0.016)   F1 0.612
    random_forest   0.723 (std 0.013)   F1 0.606   by far the slowest
  All tied: the numeric imputer only sees the numeric columns, and they say little about each other, so no model-based imputer guesses much better than the median. Kept the median.

  Second part (11_deployment): main.py now saves the final fitted pipeline to models/model.joblib (Adult: models/adult_model.joblib)
  New predict.py (next to main.py) loads it and predicts a CSV from the terminal, with no training:
    python predict.py data/compas_new_people.csv predictions.csv
  The output has one row per input row: id, probability of reoffending and the prediction at 0.5 (20 rows in, 20 rows out, duplicates and "?" included)

  Week 11: 25/Nov Practical Class

  Outliers: invalid (breaks a rule, already turned into a gap) vs extreme (38 priors, a real person) vs anomalous (a rare combination)
  New AnomalyScore step, right after preprocessing and before feature selection: Isolation Forest or LOF fitted on each fold's training rows, appends how unusual each person is as one more column (anomaly_score)
  LOF needs n_neighbors bigger than the largest group of identical people (14 in COMPAS), otherwise the scores explode; we use 20
  The method is chosen in the config (anomaly.method: none, isolation_forest, lof) and recorded on the scoreboard and in the report
  My guess before running: the score won't help, the unusual people are the ones with many priors and the model already sees that
  Check: the top 5% most unusual by Isolation Forest reoffend 72% of the time vs 44% for everyone else (LOF: 55% vs 45%)
  ex on the results (ROC-AUC, xgboost, untuned, CV):
    none               0.723 (std 0.016)
    isolation_forest   0.718 (std 0.013)   vs none -0.005, folds won 1/5, p = 0.10
    lof                0.719 (std 0.018)   vs none -0.004, folds won 1/5, p = 0.11
  Guess was right: the outliers do reoffend more, but because of their priors and juvenile counts, which the model already has. The score adds nothing new and even costs a little. Kept "none"

  Week 12: 02/Dec Practical Class

  Time-dependent data (Beijing PM2.5 example): for any row with a date, ask "at the moment of the prediction, could I have known this?"
  Time-ordered folds (never shuffled), a gap as long as the label's horizon, past-only fills (ffill, expanding median, not interpolate) and past-only windows (shift(1).rolling, never center=True)
  Leaks seen in the notebook: centred window +0.13 fake ROC-AUC, shuffled folds +0.05, interpolate +0.01, no gap +0.01
  COMPAS has one row per person and no dates, so the pipeline doesn't change; applied it in the group project instead (time-ordered folds with a 90-day gap)

  Week 13: 09/Dec Practical Class

  Explaining the model: permutation importance (global, how much the score drops when a column is shuffled), SHAP (how much each feature moved one prediction away from the average person) and LIME (a small linear model around one person)
  New src/explain.py; main.py explains the final model after the refit and saves the plots in results/explain_<run>/ (rankings, SHAP bar/beeswarm, waterfall + LIME + side by side per person)
  Few-shot learning (15_few_shot): just the idea (class means of a pretrained embedding + cosine + softmax), no pipeline change
  ex on the results (xgboost, 13 features, selection off):
    permutation importance (ROC-AUC drop)   mean |SHAP|
    priors_per_adult_year   0.122           0.117
    age                     0.025           0.042
    priors_count            0.012           0.036
  Same top 3 in both. Our week 6 feature priors_per_adult_year is now the top one; priors_count drops because the two share the same information



# Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                  # entry point: run the whole pipeline
├── config.yaml               # all tunable settings live here
├── requirements.txt
├── src/
│   ├── bin/
│   │   └── data_diagnostics.py  # EDA-only tools (week 3) -- not used by main.py
│   ├── data.py               # loading
│   ├── preprocessing.py      # leak-safe cleaning, engineered features, deployable preprocessing pipeline, and train/test split
│   ├── model.py              # model registry (dummy, LR, tree, RF, oblique RF, AdaBoost) + build_pipeline()
│   ├── tuning.py             # Optuna tuning + nested cross-validation (week 5)
│   ├── evaluate.py           # cross-validation, classification report + fairness check
│   └── results.py            # saves each run's report to disk
├── results/                  # created automatically -- one file per run (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md              # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 3 | EDA + preprocessing -- diagnose the data, then fix it | `src/data_diagnostics.py` (missingness-mechanism test via chi-square + Cramér's V, domain-rule invalid-value detection, two-way duplicate check) and `src/preprocessing.py` (leak-safe category cleanup, mechanism-matched imputation with `_was_missing` indicators for MNAR columns, a deployable `ColumnTransformer`, **and** the train/test split itself, all in the one file rather than split across two) replace the old naive `dropna()`/`pd.get_dummies()` preprocessing; encoder/scaler pair (count encoding + robust scaling) chosen by an empirical grid over 15 repeated splits, checked against the runner-up with a paired comparison so the win isn't just noise; three redundant columns (found via correlation + VIF) dropped; `config.yaml` gains `diagnostics` and `preprocessing` sections -- see "Preprocessing decisions" below. |
| 4 | Cross-validation -- evaluating a model honestly | Locked final test set (20%, stratified, seed 42, never evaluated) via `split_dev_test()`; stratified 5-fold CV of the **whole** pipeline (preprocessing inside every fold) on the development set, reporting train/validation/gap per fold with mean ± std (`src/evaluate.py`); classification report and fairness check now computed on out-of-fold predictions; final model refit on all development rows; `clean_dataset()` made row-preserving with de-duplication moved to the training-only `drop_duplicate_rows()`; sklearn's `TargetEncoder` (internal cross-fitting) replaces `category_encoders`'; target + robust scaling chosen by hand; `src/model.py` gains `dummy` and `random_forest`; `config.yaml` gains `test_set` and `cv` sections; `data_diagnostics.py` moved to `src/bin/` (EDA-only, not used by `main.py`). |
| 5 | Hyperparameter tuning | New `src/tuning.py`: `tune_pipeline()` (Optuna study with a seeded TPE sampler, every trial = 5-fold CV of the whole pipeline on the development set), `nested_cross_validate()` (honest estimate of the tuning procedure: inner folds choose, outer folds judge) and `tuning_report()` (best trials + optimism check); `build_pipeline()` in `src/model.py` is now the single place where preprocessing + model are assembled; `config.yaml` gains a `tuning` section with one search space per model; `main.py` runs nested CV, then tunes on all development rows and refits the tuned pipeline; the fairness report shows rows with unknown race as "unknown"; `optuna` added to `requirements.txt`. |
| 6 | Ensembles in depth -- random forest, oblique random forest, AdaBoost | `src/model.py` gains `oblique_random_forest()` (a `BaggingClassifier` of oblique trees: `SparseRandomProjection` → `DecisionTreeClassifier`, so every split is a random linear combination of features) and `adaboost()` (`AdaBoostClassifier` over trees of depth `max_depth`, 1 = stumps), both registered in `_MODELS`; `config.yaml`'s `model` section now runs the random forest (`n_estimators: 200`, fixed -- more trees never overfit) with the other models as commented examples, and `tuning.search_spaces` gains `oblique_random_forest` and `adaboost` while the random forest's space is redone (tree size + `max_features`, no longer `n_estimators`); Challenge 1: new `add_engineered_features()` in `src/preprocessing.py`, called in `main.py` before `split_features_target()`, adding three fixed-formula features (`priors_per_adult_year`, `has_juvenile_record`, `juv_felony_share`) listed in `preprocessing.numeric_features`. No new packages. |
| 7 | Boosting + evaluation metrics | `src/model.py` gains `gradient_boosting`, `hist_gradient_boosting` and `naive_bayes`; `cv.metrics` (8 metrics) and `cv.selection_metric` (ROC-AUC) in `config.yaml`; `src/evaluate.py` keeps out-of-fold probabilities, scores every metric and adds `corrected_paired_test()` (Nadeau & Bengio); tuning and nested CV maximise the selection metric; a no-model floor (dummy, same folds) on every run; `src/results.py` adds the scoreboard (`results/runs.csv`, one row per run) and a confusion matrix in the report. |
| 8 | XGBoost + feature selection | `src/model.py` gains `xgboost` (`XGBClassifier`) and a `VoteSelector` (random forest, gradient boosting and L1 logistic regression vote; features with at least `min_votes` votes are kept); `build_pipeline()` takes `selection_config` and `memory` and adds a `"select"` step between `"prep"` and `"model"`; `config.yaml` gains a `feature_selection` section (`select__min_votes` tuned with the model) and an `xgboost` search space (incl. `gamma`, `reg_alpha`); `main.py` caches the fitted steps in a temporary folder per run, prints the features kept and adds a `feature_selection` column to the scoreboard; the report header records the selection setting; `xgboost` added to `requirements.txt`. |
| 9 | Beyond COMPAS (option A: Adult income) | `main.py` takes the config file as an argument (default `config.yaml`); new `config_adult.yaml`; `src/preprocessing.py` gains `_placeholders_to_nan()` (placeholder tokens → NaN in every text column, not only those in `canonical_categories`) and `split_features_target()` reads the benchmark column from the config; `fairness_report()` compares with an existing score only if `data.benchmark_score` is set; `add_engineered_features()` runs only with `preprocessing.engineered_features: true`; `output.scoreboard` per config; new `src/predict.py` predicts the rows of `predict.path` after the final refit (rows out = rows in). The COMPAS run is unchanged. |
| 10 | Missing values | `src/preprocessing.py` gains `_NUMERIC_IMPUTERS` (`median`, `mean`, `knn` = `KNNImputer`, `iterative` = `IterativeImputer` (MICE, one completed dataset), `random_forest` = `IterativeImputer` with a `RandomForestRegressor` (missForest idea)), all learned from the features only; `build_preprocessor()` now scales the numeric columns first and then imputes with `imputation.numeric_strategy`; `config.yaml` / `config_adult.yaml` gain `numeric_strategy`, `n_neighbors`, `max_iter`, `n_estimators`; `main.py` prints the imputer and adds an `imputer` column to the scoreboard; the report header records both imputers. The default (median) gives the same numbers as before. |
| 11 | Outliers | `src/preprocessing.py` gains `AnomalyScore` (Isolation Forest or LOF with `novelty=True`, fitted on the training rows of each fold, appends `anomaly_score`); `build_pipeline()` takes `anomaly_config` and adds an `"anomaly"` step between `"prep"` and `"select"`; `config.yaml` gains an `anomaly` section (`method: "none"` by default); `main.py` adds an `anomaly` column to the scoreboard and passes the feature names through the step; the report header records the method. No new packages. |
| 12 | Time-dependent data | No change: COMPAS has no dates (the rules were applied in the group project: time-ordered folds, 90-day gap, past-only features). |
| 13 | Explanations (+ few-shot, no change) | New `src/explain.py`: `permutation_importances()` (on the validation rows of each fold), `shap_explanation()` (TreeExplainer in probability units), `lime_explanations()`, `explain_global()` and `explain_rows()` with their plots; `config.yaml` gains an `explain` section; `main.py` explains the final model after the refit and saves the plots to `results/explain_<run>/`; `shap`, `lime`, `matplotlib`, `joblib` added to `requirements.txt`. |


## Preprocessing decisions

*(New this week -- written straight from the diagnosis in `Practical/W3/notebooks/01_eda_introduction.ipynb` and the empirical grid in `02_preprocessing.ipynb`. Full walkthrough lives in those two notebooks; this is the summary.)*

| Column(s) | Issue found | Mechanism | What was done |
|---|---|---|---|
| `age` | 2.0% missing | MCAR | median impute, no indicator needed |
| `juv_fel_count` | 3.0% missing | MCAR | median impute, no indicator needed |
| `priors_count` | ~7% missing (incl. placeholder tokens) | MNAR -- tied to `age_cat` | median impute + `priors_count_was_missing` flag |
| `c_charge_degree` | 3.2% missing | MNAR -- tied to `age_cat` | mode impute + `c_charge_degree_was_missing` flag |
| `race` | ~1% missing (placeholder tokens) | MCAR | mode impute, no indicator (excluded from model features anyway) |
| `sex` | ~1.5% missing (incl. placeholder tokens) | MCAR | mode impute, no indicator needed |
| `age`, `decile_score`, `juv_fel_count`, `priors_count` | invalid values (out-of-range or negative) | domain rule | converted to `NaN` before imputation |
| `sex` / `race` / `c_charge_degree` / `score_text` | inconsistent category spelling (casing, whitespace, abbreviations) | data entry | canonicalized to one spelling per category |
| whole rows | 72 exact-duplicate rows, all sharing a repeated `id` | data entry | dropped, kept first occurrence |
| `prior_offenses`, `age_in_months`, `juvenile_total` | redundant with other columns (correlation r=1.00, or -- for `juvenile_total` -- an exact sum caught only by VIF) | multicollinearity | dropped |

**Encoder/scaler pair**: target encoding + robust scaling, chosen by hand (week 4): target encoding is compact (one column per feature) and informative; robust scaling uses median/IQR so the few extreme counts don't set the scale.


## Model evaluation

The final test set (20% of the data, stratified, seed 42) is locked: it is never used to fit, compare or choose anything. Every model is evaluated with stratified 5-fold cross-validation on the remaining 80% (the development set, 5,771 rows). The whole pipeline -- imputation, encoding, scaling and model -- is re-fit inside every fold, so a validation fold never influences its own preprocessing. All models use the same folds (`cv.random_state: 42`), so the comparison is like-for-like.

| Model | Holdout accuracy (W3) | CV accuracy (mean ± std) | CV train–val gap |
|---|---|---|---|
| Dummy | 0.550 | 0.549 ± 0.000 | +0.000 |
| Logistic regression | 0.657 | 0.672 ± 0.013 | +0.003 |
| Decision tree | 0.611 | 0.611 ± 0.015 | +0.084 |
| Random forest | — | 0.652 ± 0.017 | +0.080 |

I trust the CV numbers more than the week 3 holdout: they use every development row for validation and come with a standard deviation (~1.5 points), which shows how much a single split can move the score. The week 2/3 conclusion still holds: logistic regression is the best model, about 2 points ahead of the random forest (more than one std), and it doesn't overfit (gap ≈ 0). Both tree-based models overfit by ~8 points with default hyperparameters, which is what week 5's tuning will address. The decision tree's gap dropped from 0.180 (W3) to 0.084, most likely because sklearn's `TargetEncoder` cross-fits its encoding instead of leaking the target into the training rows. All models beat the dummy baseline (0.549).
### Metrics and the scoreboard

From week 7 every run keeps the out-of-fold probability of reoffending for each development row and reports eight metrics from it, but it is tuned and ranked on one **selection metric**, chosen before comparing models.

**Selection metric: ROC-AUC.** COMPAS is used as a risk score to rank defendants, and ROC-AUC measures exactly that: the probability that a random reoffender gets a higher score than a random non-reoffender, over every threshold at once. Where to draw the line (0.5 or anything else) is a separate decision about which error is worse, and it should not be baked into how the model is chosen. ROC-AUC is also less noisy than accuracy across folds, so paired comparisons between models can actually see differences.

Same rules as before: development set only, stratified 5-fold CV on the same folds, Optuna with 30 trials and 5 inner folds, nested CV for every tuned number, engineered features included. "Untuned" is the same model with its `config.yaml` params, scored by plain CV; the floor is a dummy on the same folds. The last column compares the best model (oblique random forest) with each of the others using the corrected paired t-test (Nadeau & Bengio) on the 5 fold scores.

| Model | Untuned: CV ROC-AUC | Tuned: nested CV ROC-AUC (mean ± std) | Floor | Best vs this model: difference, folds won, p |
|---|---|---|---|---|
| Oblique random forest | 0.682 | 0.727 ± 0.013 | 0.500 | — |
| Gradient boosting | 0.726 | 0.727 ± 0.013 | 0.500 | +0.000, 3/5, p = 0.91 |
| AdaBoost | 0.722 | 0.726 ± 0.012 | 0.500 | +0.001, 4/5, p = 0.59 |
| HistGradientBoosting | 0.714 | 0.726 ± 0.014 | 0.500 | +0.001, 3/5, p = 0.79 |
| Random forest | 0.682 | 0.726 ± 0.014 | 0.500 | +0.001, 4/5, p = 0.62 |
| Logistic regression | 0.723 | 0.723 ± 0.012 | 0.500 | +0.004, 5/5, p = 0.08 |
| Naive Bayes | 0.695 | 0.721 ± 0.010 | 0.500 | +0.006, 5/5, p = 0.09 |
| Decision tree | 0.582 | 0.719 ± 0.012 | 0.500 | +0.008, 5/5, p = 0.05 |
| Dummy | 0.500 | — | 0.500 | — |

Tuning matters most where the defaults overfit: the decision tree goes from 0.582 to 0.719 and both forests from 0.682 to ~0.726, because large minimum leaf sizes (44–153 people) stop them from memorising individuals. The boosters and logistic regression were already close to their best with default settings (gains of 0.000–0.012). Tuned, the five ensembles land within 0.001 of each other, far less than the fold-to-fold std (~0.013), and the corrected test cannot separate any of them (p > 0.5). Logistic regression, Naive Bayes and the decision tree are slightly behind and lose in all 5 folds, but only the decision tree's gap is borderline significant (p = 0.05); logistic regression is just 0.004 behind (p = 0.08). The conclusion from weeks 5–6 holds with a better metric: the limit is the information in these features, not the model. Since no ensemble is reliably better, logistic regression's small loss in ranking buys a model that is much easier to explain, which matters for a tool used in court decisions.


### Hyperparameter tuning

Hyperparameters are chosen with Optuna (TPE sampler, seed 42) on the development set only: each trial sets one candidate on a fresh copy of the whole pipeline and scores it by stratified 5-fold CV, so imputation, encoding and scaling are re-fit inside every fold of every trial, and every trial uses the same folds. The locked test set is never touched. Because the best trial's score is the maximum of many noisy scores, it is optimistic: the number reported is from **nested cross-validation** -- for each of the 5 outer folds, the whole tuning is run on the other 4 and the winner is scored on the held-out fold. The hyperparameters kept are from the same tuning run once on all development rows. Decision tree and logistic regression: 30 trials; random forest: 15 trials (each trial is ~100× slower).

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| Decision tree | 0.611 ± 0.015 | 0.675 ± 0.020 | 0.680 | −0.000 | `max_depth=9`, `min_samples_leaf=101`, `criterion=gini` |
| Logistic regression | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | `C=0.072` |
| Random forest | 0.652 ± 0.017 | 0.678 ± 0.013 | 0.682 | +0.003 | `n_estimators=151`, `max_depth=8`, `min_samples_leaf=26`, `max_features=log2` |

The tree-based models gained the most from tuning (+6.4 points for the decision tree, +2.6 for the random forest, both well above the fold-to-fold std), and their overfitting disappeared (train–validation gap from ~0.08 to ~0.01): large minimum leaf sizes stop them from memorising individual people. Logistic regression gained nothing -- a linear model on a few features with ~5,800 rows has little variance for regularisation to remove. Tuning changed the ranking: all three models are now within half a point of each other, less than one standard deviation, so no model is clearly best on accuracy. I would report the nested CV score (e.g. 0.673 ± 0.016 for logistic regression), not the best trial's score, since only the nested one comes from rows that took no part in choosing the hyperparameters. With accuracy tied, logistic regression remains my choice: it has the lowest false positive rates in every group (African-American 0.25, Caucasian 0.12) and its coefficients are directly interpretable -- though, like every model here, it still wrongly flags African-American defendants about twice as often as Caucasian ones.

### Ensembles

Same rules as week 5: development set only, stratified 5-fold CV of the whole pipeline on the same folds, Optuna with 30 trials and 5 inner folds, and nested CV for every tuned number. Ensembles use 200 trees (fixed: more trees only cost time); what gets tuned is how big each tree is and, for AdaBoost, how deep the weak learners are, how many rounds, and the learning rate. These runs use the original features (no engineered features), so they compare directly with week 5.

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | — | — | — |
| Decision tree | 0.611 ± 0.015 (+0.084) | 0.675 ± 0.020 (+0.009) | 0.680 | `max_depth=9`, `min_samples_leaf=101`, `criterion=gini` |
| Random forest | 0.652 ± 0.019 (+0.081) | 0.678 ± 0.014 (+0.011) | 0.683 | `max_depth=22`, `min_samples_leaf=42`, `max_features=0.5` |
| Oblique random forest | 0.650 ± 0.009 (+0.113) | 0.682 ± 0.014 (+0.011) | 0.683 | `tree__max_depth=4`, `tree__min_samples_leaf=2`, `n_components=10` |
| AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.016 (+0.005) | 0.684 | `max_depth=4`, `n_estimators=220`, `learning_rate=0.025` |

Tuning mattered most where the defaults overfit: both forests grow full trees by default (gaps of +0.081 and +0.113), and tuning brings them to 0.678–0.682 with a gap of about 0.01. AdaBoost with stumps was already well-behaved by default (gap +0.006, 0.676), so tuning only adds half a point. Tuned, all five models land between 0.673 and 0.682: the whole spread (0.009) is smaller than the fold-to-fold std (~0.014), so no model is clearly best and picking a "winner" would be picking noise; when five very different models hit the same ceiling, the limit is the information in the features, not the model. The chosen hyperparameters mostly match how each model works: the random forest keeps deep trees but with leaves of ~40 people (averaging removes the rest of the variance), and AdaBoost picks depth-4 trees with a very small learning rate (0.025), so each round only nudges the ensemble. The oblique forest is the odd one: the final tuning picked very shallow trees (depth 4), but its outer folds chose anything from depth 5 to 21, which says the score surface is flat and its hyperparameters are not well determined. I would report the nested CV score, not the best trial's (e.g. 0.682 ± 0.016 for AdaBoost), and with accuracy tied I'd still pick logistic regression: it has the lowest false positive rates (African-American 0.25 vs 0.28–0.30 for the ensembles, Caucasian 0.12 vs 0.15–0.17) and stays interpretable.

### Feature engineering (Challenge 1)

`add_engineered_features()` adds three columns, each a fixed formula on one row, so nothing is learned from the data and it is safe before the split (and on new data):

- `priors_per_adult_year` = `priors_count / max(age - 17, 1)`: the rate of prior offences per year of adulthood. "2 priors at 19" and "2 priors at 45" are very different histories, and a tree would need a staircase of splits to approximate the ratio.
- `has_juvenile_record` = 1 if `juv_fel_count + juv_misd_count + juv_other_count > 0`, else 0 (13.5% of people). This is a flag rather than the sum itself, which is the `juvenile_total` dropped in week 3 as redundant (VIF).
- `juv_felony_share` = `juv_fel_count / (juv_fel + juv_misd + juv_other)`, set to 0 when there is no juvenile record (the denominator is guarded against zero). It measures how serious the juvenile record was, not how long it was.

If any juvenile count is missing, both juvenile features stay `NaN` and are imputed inside the Pipeline like every other numeric column.

| Model (tuned) | Nested CV without features | Nested CV with features | Difference | Folds that improved |
|---|---|---|---|---|
| Logistic regression | 0.673 ± 0.016 | 0.678 ± 0.013 | +0.005 | 4 of 5 |
| Random forest | 0.678 ± 0.014 | 0.674 ± 0.009 | −0.004 | 2 of 5 |
| AdaBoost | 0.682 ± 0.016 | 0.677 ± 0.010 | −0.005 | 2 of 5 |

Only logistic regression gains, and consistently (4 of 5 folds), but +0.005 is still smaller than the fold-to-fold std, so it is a hint, not a proven improvement. The tree ensembles don't gain: their differences go both ways across folds, because splits on `age` and `priors_count` together already approximate a rate, while a linear model can't combine two features into a ratio on its own and only benefits if we hand it over. The features also lowered logistic regression's false positive rates (African-American 0.25 → 0.22, Caucasian 0.12 → 0.10), though the ~2× gap between groups remains. Same lesson as the notebook: a feature can help one model family and not another, so measure, don't assume.



### Feature selection

From week 8 the pipeline can put a learned selection step between preprocessing and the model. The `VoteSelector` fits three models on the training rows of each fold: a random forest and gradient boosting vote for every feature with above-average importance, and an L1-penalised logistic regression votes for every feature it doesn't shrink to zero. A feature is kept with at least `min_votes` votes. Because it looks at the labels, it is part of the Pipeline and re-fit inside every fold (and every trial); `min_votes` is tuned with the model's hyperparameters, so the number reported is still nested CV.

Same rules as before: development set only, the same 5 folds, Optuna with 30 trials and 5 inner folds, engineered features included. Both runs are XGBoost, tuned, identical except for `feature_selection.enabled`.

| XGBoost (tuned) | Untuned: CV ROC-AUC | Tuned: nested CV ROC-AUC (mean ± std) | Features used |
|---|---|---|---|
| Without selection | 0.723 | 0.728 ± 0.014 | all 13 |
| With selection | 0.720 | 0.726 ± 0.010 | 3 (`min_votes` chosen per outer fold: 1, 2, 2, 1, 1; 2 on all development rows) |

Corrected paired t-test (with − without): difference −0.002, with selection better in 1 of 5 folds, p = 0.38.

Features kept by the final model: `age`, `priors_count`, `priors_per_adult_year`.

The smaller model is as good: dropping 10 of the 13 features costs 0.002 ROC-AUC, far less than the fold-to-fold std (~0.013), and the corrected test can't separate the two (p = 0.38), even though the full model wins in 4 of 5 folds. The three features kept are the ones that have carried the model since week 2 (age and prior record), plus the engineered `priors_per_adult_year` from week 6, which combines them. The chosen `min_votes` changes between outer folds (1 in three folds, 2 in two), so the features with only one vote don't make a clear difference either way. I would keep selection on: for the same score, a model on 3 features is much easier to explain and to audit for fairness (the false positive rates by race barely move: African-American 0.28 vs 0.29, Caucasian 0.15 vs 0.16), and it does not use `sex` or the charge degree at all.

### Beyond COMPAS (week 9, option A: Adult income)

Until week 8 the pipeline had only seen COMPAS. To find what quietly depended on it, it now also runs on the Adult income data (1994 US Census, 6,000 people: does this person earn more than 50,000 USD a year?), with its own config file:

```bash
python main.py                      # COMPAS, config.yaml (unchanged)
python main.py config_adult.yaml    # Adult: results in results_adult/, predictions in predictions/

### Beyond COMPAS (week 9, option A: Adult income)

Until week 8 the pipeline had only seen COMPAS. To find what quietly depended on it, it now also runs on the Adult income data (1994 US Census, 6,000 people: does this person earn more than 50,000 USD a year?), with its own config file:

```bash
python main.py                      # COMPAS, config.yaml (unchanged)
python main.py config_adult.yaml    # Adult: results in results_adult/, predictions in predictions/
```

**What broke, why, and the fix**

| What broke | Why | Fix |
|---|---|---|
| No way to run another config | `load_config()` always read `config.yaml` | `main.py` takes the config path as an argument |
| `KeyError: 'priors_count'` | `add_engineered_features()` uses COMPAS's columns and always ran | `preprocessing.engineered_features` (true for COMPAS, false for Adult) |
| `?` kept as a category, **silently** | `_canonicalize_categories()` only turned placeholders into NaN in the columns listed in `canonical_categories`; `workclass`, `occupation` and `native_country` need no spelling fixes, so they were never listed | `_placeholders_to_nan()` runs on every text column (missing counts now 379, 381, 86, as expected) |
| `KeyError: 'score_text'` in the fairness report | it always compared with COMPAS's own score | `data.benchmark_score` in the config; no benchmark, no comparison |
| `age: {min: 18}` would erase 74 valid 17-year-olds | the validity rules were COMPAS's | Adult's own rules: `age` 17–90, `hours_per_week` 1–99, capital gain/loss ≥ 0 |
| Runs of both datasets on one scoreboard | one `results/runs.csv` | `output.results_dir` and `output.scoreboard` per config |
| No way to predict new people | the pipeline only evaluated | `src/predict.py` + a `predict` section in the config |

**Data decisions (`config_adult.yaml`).** Audited attribute: `sex`. `race` is kept out of the model too, as the other protected attribute. Not features: `id`, `fnlwgt` (a census sampling weight, not a trait of the person) and `education` (one to one with `education_num`). All 25 undocumented `v01`–`v25` columns are features, and feature selection decides. `workclass` and `occupation` get a missingness flag (people with an unknown job earn > 50K half as often); the `?` in `native_country` and the gaps in `v01`–`v06` are only imputed. `capital_gain = 99999` is the census top code, kept as a real value. Target encoding, as for COMPAS (one-hot turns `native_country`'s 41 values into ~40 columns and scored lower, 0.904).

**Results** (XGBoost, development set, 5 folds; targets: ROC-AUC ≥ 0.90, accuracy ≥ 0.855, F1 ≥ 0.66):

| Run | ROC-AUC | Accuracy | F1 | Features used |
|---|---|---|---|---|
| No model (always "≤ 50K") | 0.500 | 0.76 | 0.00 | – |
| Without selection, untuned | 0.905 | 0.858 | 0.664 | all 37 |
| With selection, untuned | 0.913 | 0.864 | 0.686 | 8 |
| **With selection, tuned (nested CV, final)** | **0.908 ± 0.014** | **0.857** | **0.664** | 8 |

Features kept by the final model: `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `marital_status`, `occupation`, `relationship` (none of the `v` columns).

The 2,000 people in `adult_new.csv` are predicted by the final (tuned, refit) model: `predictions/adult_new_predictions.csv` (`id`, `probability`, `prediction` at threshold 0.5; 19.1% predicted > 50K, close to the 24% base rate).

The hardest assumption to find was the placeholder one: nothing crashed, the model trained, and `?` simply became one more category of `workclass`, `occupation` and `native_country`. Only the cleaning check (missing counts) showed it. The other breaks were loud `KeyError`s pointing straight at a COMPAS column. What got the pipeline to the targets was mostly the data, not the model: the right columns out (`fnlwgt`, `education`), the missingness flags, and above all feature selection, which dropped all 25 anonymous `v` columns and raised ROC-AUC from 0.905 to 0.913 without any tuning. Tuning then didn't add anything (0.908 nested vs 0.913 untuned, a difference well inside the fold-to-fold std): the default XGBoost from the COMPAS config was already a good fit, and the tuned run still clears all three targets. In the fairness report, the model flags women who earn ≤ 50K far less often than men (false positive rate 0.03 vs 0.08, with selection, untuned), which mostly follows the different base rates in the data.


### Missing values (week 10)

Deleting rows with a gap would keep 84% of the development set, and it isn't an option anyway: a deployed model can't delete a person, so the pipeline must know how to fill gaps. Gaps that carry information (`priors_count`, `c_charge_degree` for COMPAS; `workclass`, `occupation` for Adult) also get a `<col>_was_missing` flag, so filling them doesn't erase that signal.

Methods that fill a gap using the label (mean/mode by class, random-forest proximities) are not used: in cross-validation they leak the label (filling by class on all rows took ROC-AUC from 0.724 to 0.790 in the class notebook, which is not a real improvement), and at prediction time there is no label to fill with. Every imputer in the pipeline learns from the feature columns only, inside each fold.

The numeric imputer is set in `preprocessing.imputation.numeric_strategy`. Numeric columns are scaled first (scalers ignore gaps when they learn the scale), so KNN compares columns on one scale.

| `numeric_strategy` | What it is | ROC-AUC (XGBoost, untuned, 5-fold CV) |
|---|---|---|
| `median` (default) | `SimpleImputer(strategy="median")` | 0.723 ± 0.016 |
| `mean` | `SimpleImputer(strategy="mean")` | 0.723 ± 0.016 |
| `knn` | `KNNImputer(n_neighbors=5)` | 0.723 ± 0.014 |
| `iterative` | `IterativeImputer` (MICE, one completed dataset) | 0.724 ± 0.016 |
| `random_forest` | `IterativeImputer` + `RandomForestRegressor` (missForest idea) | 0.723 ± 0.013 (by far the slowest) |

They are all tied (differences of at most 0.001, against a fold-to-fold std of ~0.015). A model-based imputer is only as good as the columns it can see: ours only sees the numeric columns, which say little about each other (the number of juvenile charges barely tells you someone's age). In the class notebook, letting the imputers also see `age_cat` halved their error on `age`, while the median couldn't use it. The median stays the default: same score, simplest and fastest. (`iterative` and `random_forest` print a `ConvergenceWarning`: after `max_iter: 10` rounds the filled values still move a little. Harmless here, since the scores don't change.)

### Predicting new data (week 10)

    python main.py                                                  # train, evaluate, save models/model.joblib
    python predict.py data/compas_new_people.csv predictions.csv    # predict, no training

`predictions.csv` has one row per input row: `id`, `probability` (of reoffending in two years) and `prediction` (1 if the probability is at least 0.5). Rows are never dropped: duplicates get the same answer twice, gaps and `"?"` are filled by the saved imputer, and unseen categories don't crash the encoders. For Adult: `python predict.py data/adult_new.csv predictions/adult.csv --config config_adult.yaml`.

### Outliers (week 11)

The `anomaly` step adds how unusual each person is as a feature. Isolation Forest and LOF flag different people (global vs local unusual). The most unusual people do reoffend more (72% vs 44%), but the score didn't help the model (0.718 / 0.719 vs 0.723): it only repeats what priors and the juvenile counts already say. Kept `method: "none"`.

### Explaining the model (week 13)

Top 3 features are the same for permutation importance and SHAP: `priors_per_adult_year`, `age`, `priors_count`. Correlated features share credit, so `priors_count` looks less important than it is (the model gets the same information from `priors_per_adult_year`).

- **Person 9783** (probability 0.87): many priors for their age (`priors_per_adult_year` = 1.0) adds +0.30 to the average 0.49; 6 priors and being under 25 add a bit more. LIME agrees (`priors_per_adult_year > 0.33` +0.33, `priors_count > 4` +0.13, `age <= 25` +0.10), fidelity R² 0.60, so reasonably trustworthy.
- **Person 2656** (probability 0.14): few priors per adult year (−0.20) and being older (age −0.10, age_cat −0.03) pull the probability down. LIME points the same way (`priors_per_adult_year <= 0.12` −0.12, `age > 42` −0.09), but its fidelity R² is only 0.14, so here only SHAP should be trusted.


## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Environment Troubleshooting

Two Windows issues come up often enough to note here -- if you hit either, this saves you re-diagnosing it from scratch.

**PowerShell blocks the venv activation script, every new terminal.** The `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` line above only fixes it for that one terminal window -- close it and it's back. For a fix that actually sticks across sessions, run this **once**, instead:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
If it still doesn't stick (common on locked-down school/lab machines with a Group Policy that resets it on every logon), skip PowerShell entirely: use **Git Bash** (`source venv/Scripts/activate`) or **cmd.exe** (`venv\Scripts\activate.bat`) instead -- neither is affected by PowerShell's execution policy.

**Windows blocks the terminal/Python from reading or writing files in Documents (or Desktop/Pictures).** Shows up as an "Access is denied" error, or a silent failure to create/update a file, only when the project sits inside one of those folders. Two independent settings can cause this -- check both:
- **Windows Security -> Virus & threat protection -> Manage ransomware protection** -- turn off **Controlled folder access**, or add your terminal/Python/editor to its allowed-apps list.
- **Settings -> Privacy & security -> File system** -- make sure the terminal/Python has access.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, diagnoses and cleans the data (week 3's `data_diagnostics.py`/`preprocessing.py`), preprocesses and trains the model, and prints:
- **train accuracy and test accuracy, side by side.** Comparing the two is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises.
- a classification report on the test set
- a false-positive-rate-by-race comparison between our model and
  COMPAS's own score

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the pipeline, and isn't tracked in git (see `.gitignore`) since it's generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Push to GitHub via Terminal

Standard workflow, from the project's root folder, with the venv active:
```bash
git add .
git commit -m "short description of what changed"
git push
```

**If `git push` asks for a password and rejects your normal GitHub password:** GitHub no longer accepts account passwords for git over HTTPS -- you need a **Personal Access Token (PAT)** instead.
1. On GitHub: **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** -> **Generate new token**, with at least `repo` scope.
2. When `git push` prompts for a password, paste the token instead (username stays your GitHub username).
3. So you're not asked every time: `git config --global credential.helper manager` (Windows, usually already set up by Git for Windows) or `git config --global credential.helper store` (caches it in plaintext -- fine on a personal machine, not a shared one).

Alternative: set up an SSH key once (`ssh-keygen -t ed25519`, then add the public key under **GitHub -> Settings -> SSH and GPG keys**) and use the repo's SSH remote URL (`git@github.com:...`) instead of HTTPS -- no token to manage or renew.

## Dataset

See `data/README.md`.
