"""Model hyperparameters, chosen on the validation split (see README)."""

MODEL_PARAMS = {
    "ease": {"l2": 200.0, "min_count": 2},
    "svd": {"factors": 20},
    "itemknn": {"k": 100, "shrink": 50.0},
}
