"""Construct one unfitted estimator using the archived parameter example in method.json."""
from importlib import import_module


def build_model(method, n_numeric, category_sizes=(), categorical_indicator=None):
    """For neural estimators use the post-preprocessing column counts and cardinalities.

    With mixed columns the default layout here is numerical columns followed by
    categorical columns. Pass a boolean mask for another column order. This
    constructor omits training, target transformations and checkpoint loading.
    """
    import numpy as np

    sizes = list(category_sizes)
    mask = np.asarray(categorical_indicator if categorical_indicator is not None
                      else [False] * n_numeric + [True] * len(sizes), dtype=bool)
    if mask.ndim != 1 or len(mask) != n_numeric + len(sizes) or sum(mask) != len(sizes):
        raise ValueError("Column counts and categorical mask differ")
    params = method["example_candidate"]["logged_model_parameters"]
    variant = method["variant_id"]
    regression = method["task"].endswith("regression")
    if method["backend"] in ("scikit-learn", "XGBoost"):
        module, _, name = method["estimator"].rpartition(".")
        options = dict(params)
        if variant == "histgradientboostingtree":
            options["categorical_features"] = mask if sizes else None
        return getattr(import_module(module), name)(**options)
    if variant == "saint":
        from saint.pretrainmodel import SAINT
        wide = len(mask) >= 50
        return SAINT(categories=tuple([1] + sizes), num_continuous=n_numeric,
                     dim=8 if wide else params["params__dim"], depth=params["params__depth"],
                     heads=params["params__heads"], attn_dropout=params["params__dropout"],
                     ff_dropout=params["params__dropout"], dim_out=1, mlp_hidden_mults=(4, 2),
                     cont_embeddings="MLP", attentiontype="colrow", final_mlp_style="sep",
                     y_dim=params["args__num_classes"])
    module, _, name = method["architecture"].rpartition(".")
    options = {key.removeprefix("module__"): value for key, value in params.items()
               if key.startswith("module__")}
    options.update(categories=sizes or None, d_out=1 if regression else 2,
                   categorical_indicator=mask if sizes else None, regression=regression)
    feature_arg = "d_in" if variant == "mlp" else "d_numerical"
    options[feature_arg] = n_numeric
    return getattr(import_module(module), name)(**options)
