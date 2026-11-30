# Column subsets

A random forest supplied a feature-importance ordering. Columns were removed starting at the low-importance end. prop_removed is a fraction of the original number of columns.

The response in this fit is normalized held-out classification accuracy at a validation-selected configuration (search budget uncertain: surviving records specify either 20 or 30). Model specification: dataset + model * prop_removed. FT Transformer is the reference learner. Dataset adjustment terms are omitted from the supplied coefficient table. Estimates, standard errors, statistics and p-values are stored at reported precision. A displayed p-value of zero is rounded. The available artifact contains fitted summary statistics. Per-observation responses and covariance matrices are unavailable.
