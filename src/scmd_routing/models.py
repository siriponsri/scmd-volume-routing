"""Run local Chronos-2 and apply the frozen forecast combiner."""

from time import perf_counter

import numpy as np
import pandas as pd

from .panel import HISTORY_START, PAIR_KEY, available_context, labels, model_groups, shift_month


def chronos_predictions(pipeline, groups, contexts, batch_size, *, horizon=1):
    targets = [{"target": np.stack([contexts[key] for key in group])} for group in groups]
    # Chronos-2 gives each task its own attention group when cross_learning is false.
    # Each submitted multivariate task is exactly one independently declared group.
    quantiles, _ = pipeline.predict_quantiles(
        targets, prediction_length=horizon, quantile_levels=[0.5],
        context_length=48, batch_size=batch_size, cross_learning=False,
    )
    forecasts = {}
    for group, prediction in zip(groups, quantiles, strict=True):
        scores = prediction.numpy()
        if scores.shape != (len(group), horizon, 1):
            raise ValueError(f"Unexpected Chronos-2 quantile shape {scores.shape}")
        forecasts.update(zip(group, scores[:, horizon - 1, 0], strict=True))
    return forecasts


def sanitize(values, fallback):
    values = np.asarray(values, dtype=float)
    failed = ~np.isfinite(values)
    return np.maximum(0, np.where(failed, fallback, values)), int(failed.sum())


def combine(predictions, intercept, slopes):
    return np.expm1(np.maximum(0, intercept + np.log1p(predictions) @ slopes))


def chronos_at_origin(pipeline, origin, current, quantity, trust, batch_size, *,
                      horizon=1, include_ungrouped=True):
    keys = current["product_unit_key"].tolist()
    context = available_context(quantity, keys, origin)
    trailing_months = list(quantity.loc[:, :origin].columns[-12:])
    volume = quantity.loc[keys, trailing_months].sum(axis=1).to_dict()
    trust_rows = pd.concat([trust[month] for month in trailing_months], ignore_index=True)
    groups = model_groups(keys, trust_rows, volume)
    result = current[PAIR_KEY].copy()
    result["current_issue"] = current["quantity"].to_numpy()
    result["shifted_mean"] = current["roll3_quantity_mean"].to_numpy()
    fallback = result["current_issue"]
    timing = {"groups": len(groups), "forecast_keys": len(keys)}
    modes = [("chronos_grouped", groups)]
    if include_ungrouped:
        modes.append(("chronos_ungrouped", [[key] for key in keys]))
    for arm, partitions in modes:
        start = perf_counter()
        predictions = chronos_predictions(pipeline, partitions, context, batch_size, horizon=horizon)
        result[arm], failed = sanitize(result["product_unit_key"].map(predictions), fallback)
        timing[f"{arm}_seconds"] = perf_counter() - start
        timing[f"{arm}_fallbacks"] = failed
    return result, timing


def fit_once(author, product, current, cutoff):
    """Reproduce author training row ordering with all labels through the cutoff."""
    if current.empty or not current["year_month"].eq(cutoff).all():
        raise ValueError("Tree fit must occur at the first origin")
    through_cutoff = product.loc[product["year_month"].le(cutoff)]
    train, audit = author.build_leakage_free_panel(through_cutoff, HISTORY_START, cutoff)
    latest_available = pd.Period(cutoff, freq="M").ordinal
    if (
        train.empty or not audit["result"].astype(bool).all()
        or not train["year_month"].lt(cutoff).all()
        or not train["target_next_month_index"].le(latest_available).all()
    ):
        raise ValueError("SCMD tree training violates the target label cutoff")
    trees = {}
    first_predictions = {}
    for name, features, count in (
        ("trust_lightgbm", author.FULL_FEATURES, 90),
        ("history_lightgbm", author.HISTORY_FEATURES, 70),
    ):
        model, prediction = author.fit_lgbm(train, current, features, count)
        trees[name] = (model, features)
        first_predictions[name] = prediction
    return trees, first_predictions, len(train)


def tree_predictions(trees, current):
    return {
        name: np.clip(np.expm1(model.predict(current[features])), 0, None)
        for name, (model, features) in trees.items()
    }


def fit_trees(author, product, panel, current, cutoff):
    """Fit on calendar-paired targets observed through cutoff and origin-known features."""
    if current.empty or not current["year_month"].eq(cutoff).all():
        raise ValueError("Tree fitting requires the specified first or development origin")
    latest = shift_month(cutoff, -3)
    pairs = panel.loc[panel["year_month"].le(latest)].merge(
        labels(product, HISTORY_START, cutoff, 3), on=PAIR_KEY, validate="one_to_one"
    )
    if pairs.empty or not pairs["target_month"].le(cutoff).all():
        raise ValueError("Three-month training has no eligible pairs or violates the label cutoff")
    # The pinned author's fit_lgbm uses this response column name internally.
    pairs["target_next_log_quantity"] = np.log1p(pairs["actual"])
    trees, predictions = {}, {}
    for name, features, count in (("trust_lightgbm", author.FULL_FEATURES, 90),
                                  ("history_lightgbm", author.HISTORY_FEATURES, 70)):
        model, predictions[name] = author.fit_lgbm(pairs, current, features, count)
        trees[name] = model, features
    return trees, predictions, {"rows_per_tree": len(pairs), "latest_origin": pairs["year_month"].max(),
                                "latest_target": pairs["target_month"].max(), "target_cutoff": cutoff}
