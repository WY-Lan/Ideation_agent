# Measurement protocol

## Sample and splits

Each task is either regression or binary classification on heterogeneous columns. Classification uses the two most frequent classes where applicable and balanced class counts. The feature regimes are numerical columns alone and numerical plus categorical columns. Source datasets can contribute to more than one regime. The training split takes up to 70% of available observations with a cap of 10,000. The remaining observations are allocated 30% to validation and 70% to testing with a cap of 50,000 for either split. Early stopping, when used, draws its monitoring subset from training. The external validation split selects hyperparameters.

The source pool was screened for practically relevant tasks with approximately independent observations, at least 3,000 examples and four usable features, fewer than 500 features and a feature-to-sample ratio below 0.1. Very easy and deterministic tasks were screened out. Columns with substantial missingness and residual incomplete records were removed. Categorical columns with more than 20 levels were excluded. Neural estimators used a quantile transform of numerical inputs. Encoding depended on the estimator's support for categorical variables. Some regression targets were transformed before fitting. Effective sample sizes vary by dataset and comparison.

## Evaluation and aggregation

A candidate evaluation used one, two, three or five shared splits depending on test-set size, with more splits for smaller test sets. Archived candidate scores may already average these splits.

Classification uses accuracy and regression uses the coefficient of determination. Within each panel and dataset, the test score is centered on a lower score quantile of the retained candidate pool, then divided by the difference between its maximum and that quantile. The quantile is 0.10 for classification and 0.50 for regression. Normalized regression values below zero are set to zero. Raw metrics and normalized metrics have different units.

Search prefixes start with a default configuration and continue with a permutation of the available random candidates. The configuration with maximum validation score in the prefix supplies the test score, with ties broken by first occurrence. The comparison tables aggregate archived evaluations under repeated orderings. A dataset is included at a given budget when every compared estimator has a usable default and enough valid candidates. Comparisons give the eligible datasets equal weight. Use the recorded denominator for each budget. The fitted-intervention tables describe separate experiments in the numerical classification regime.

In the underlying evaluations tree estimators used CPUs and neural estimators used GPUs, with hardware varying across evaluations. The numeric archive permits recomputing budget summaries; individual training sessions and the statistical fits in the intervention records were carried out before this analysis.
