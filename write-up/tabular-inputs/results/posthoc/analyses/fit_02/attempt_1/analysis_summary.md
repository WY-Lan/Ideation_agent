# Coordinate transformation

Gaussianized features were transformed jointly by an orthogonal rotation. rotationTRUE denotes the transformed condition. features_removedTRUE denotes prior removal of the lower half of the feature-importance ranking.

The response in this fit is normalized held-out classification accuracy at a validation-selected configuration (search budget 20). Model specification: dataset + model * rotation + features_removed + rotation:features_removed. FT Transformer is the reference learner. Dataset adjustment terms are omitted from the supplied coefficient table. Estimates, standard errors, statistics and p-values are stored at reported precision. A displayed p-value of zero is rounded. The available artifact contains fitted summary statistics. Per-observation responses and covariance matrices are unavailable.
