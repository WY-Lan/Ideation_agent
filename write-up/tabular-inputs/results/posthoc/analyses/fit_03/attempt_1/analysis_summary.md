# Training response transformation

The training response was locally averaged with a Gaussian kernel on the five highest-ranked input features and binarized at a threshold of 0.5. lengthscale denotes the scale multiplier for the kernel covariance. Validation and test targets retained their original values.

The response in this fit is normalized held-out classification accuracy at a validation-selected configuration (search budget 60). Model specification: dataset + model * lengthscale. FT Transformer is the reference learner. Dataset adjustment terms are omitted from the supplied coefficient table. Estimates, standard errors, statistics and p-values are stored at reported precision. A displayed p-value of zero is rounded. The available artifact contains fitted summary statistics. Per-observation responses and covariance matrices are unavailable.
