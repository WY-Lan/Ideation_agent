# Experiment handoff

The four investigations compare supervised estimators. Each program evaluates one estimator in one setting from a fixed collection of training and validation records. Follow the corresponding program directory to inspect its inputs, scoring procedure and output. The program numbers index methods. They carry no temporal ordering.

## Reading a program

The path is `ideas/<setting>/01_attempt/program_<number>/`. Each `evaluate.py` runs the local evaluation procedure. `metrics.json` contains the resulting primary score under `combined_score`. `correct.json` records whether the archived-score evaluation passed its consistency checks; details are in `replay_checks.json`. An estimator with low test performance can pass these checks. The data used for the measurements came from previously fitted models.

Each program also contains `model.py` and `method.json`. The latter identifies the backend, the implementation or library class, and an archived candidate with its recorded parameters. `model.py:create_model` constructs a fresh estimator or neural network for that example. Shared neural-network sources and their license notices are in `implementations/`. The reported score comes from running `evaluate.py` across the measured candidates.

| Program | Estimator | Role and available settings |
|---|---|---|
| 0 | Random forest | Common comparison baseline in all four settings |
| 1 | Gradient boosting with decision trees | All settings |
| 2 | XGBoost | All settings |
| 3 | Multilayer perceptron (MLP) | All settings |
| 4 | Residual network (ResNet) | All settings |
| 5 | FT-Transformer | All settings |
| 6 | SAINT | All settings |
| 7 | Histogram gradient boosting | Mixed-feature settings only |

The four directory names are `numeric_classification`, `numeric_regression`, `mixed_classification` and `mixed_regression`. Numeric settings use only numerical features. Mixed settings also include categorical features. The classification task is binary. Dataset identifiers are local to each setting; a source dataset may appear in multiple settings.

## Interpreting the primary score

The primary budget is 30 configurations. Within each dataset and search ordering, select the candidate with the best validation score and read its held-out test score. The default is the first candidate. For the primary measure, normalize the test scores using the anchors in `tables/coverage.csv`, give the eligible datasets equal weight, and average over 15 search orderings. A larger score is better. The endpoints of the observed span over orderings describe sensitivity to candidate order. A normalized classification score is distinct from raw accuracy; regression uses raw R² before normalization.

Compare program scores **within the same setting and budget**. The writer framework can also sort every score across all four investigations; such a list mixes populations, normalization anchors and prediction tasks. Use the setting-specific records whenever drawing a comparison. The repeated orderings use the same available fits. Use dataset-level measurements for statements about variation between datasets.

## Finding the measurements

| Path | Unit and use |
|---|---|
| `tables/candidates.csv.gz` | One archived candidate evaluation. Keys are `task,dataset_id,variant_id,candidate_id`; values include validation, test score and recorded mean time in seconds. Hardware varies. |
| `tables/selected.csv.gz` | One selected candidate for a dataset, estimator, ordering and search budget. Join to the candidate table with the four keys above. |
| `tables/order_prefixes.csv.gz` | The actual candidate sequence for a given dataset, method and ordering. Use its prefix to verify the selection rule at each budget. |
| `tables/selected_parameters.csv.gz` | One distinct selected candidate, with the available numerical values of a documented subset of settings. Use the four candidate keys for the join. Of 10,004 candidates, 498 have no finite entry in the exported parameter subset. An empty cell denotes an inapplicable or unavailable value. |
| `tables/coverage.csv` | Available candidate counts and normalization anchors by setting, dataset and estimator. Denominators can change with budget. |
| `tables/dataset_scores.csv` | Raw and normalized test score averaged over search orderings for one dataset, estimator and budget. |
| `tables/budget_summary.csv` | Budget-specific summary measures by setting and estimator. |
| `tables/search_parameters.csv` | Observed numeric hyperparameter ranges, the number of candidates with values and the total number retained. |
| `aggregated/<setting>/` | Machine-readable index of the same measurements. `run_summary.csv` contains budget-30 values by estimator and order. `metric_values.csv` gives scores and denominators across budgets. In `timeseries.csv` the step is the search budget. |
| `posthoc/ranking.json` and `posthoc/analyses/` | Index and data for follow-up analyses. The fitted tables supply terms, estimates, standard errors, statistics and rounded p-values. The paired-budget table contains matched observations and a calculation script. Each attempt documents its own design and available inputs. |
