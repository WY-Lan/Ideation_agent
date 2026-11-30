# Additional columns

Independent Gaussian columns were added using the means and robust scales of sampled training columns. In the fitted model prop_added denotes the total feature-count multiplier. A value of one retains the original feature count.

The response in this fit is normalized held-out classification accuracy at a validation-selected configuration (search budget 20). Model specification: dataset + model * prop_added. FT Transformer is the reference learner. Dataset adjustment terms are omitted from the supplied coefficient table. Estimates, standard errors, statistics and p-values are stored at reported precision. A displayed p-value of zero is rounded. The available artifact contains fitted summary statistics. Per-observation responses and covariance matrices are unavailable.
