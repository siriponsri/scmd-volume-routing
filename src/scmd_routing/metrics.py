"""Pooled metrics and paired month-block and product-trajectory inference."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from .routing import PRIMARY

MAIN_METRICS = ("rmsle", "wape", "smape", "signed_bias", "cost_weighted_wape")
COMPARISONS = {"rmsle": "trust_lightgbm", "wape": "shifted_mean"}


def loss_totals(actual, predictions):
    actual = np.asarray(actual, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    absolute = np.abs(predictions - actual[:, None])
    log_square = np.square(np.log1p(predictions) - np.log1p(actual)[:, None])
    smape = 2 * absolute / (predictions + actual[:, None] + 1e-9)
    return np.column_stack([np.ones_like(actual), actual, log_square, absolute, smape])


def pooled_metrics(totals):
    """Convert sums to a [batch..., metric, method] array."""
    log_square, absolute, smape = np.split(totals[..., 2:], 3, axis=-1)
    return np.stack([
        np.sqrt(log_square / totals[..., 0, None]),
        absolute / totals[..., 1, None],
        smape / totals[..., 0, None],
    ], axis=-2)


def trajectory_totals(keys, losses):
    unique, indices = np.unique(np.asarray(keys, dtype=str), return_inverse=True)
    return np.column_stack([
        np.bincount(indices, weights=column, minlength=len(unique)) for column in losses.T
    ])


def metric_rows(rows, methods):
    actual = rows["actual"].to_numpy(float)
    predicted = rows[list(methods)].to_numpy(float)
    errors = predicted - actual[:, None]
    pooled = pooled_metrics(loss_totals(actual, predicted).sum(axis=0))
    cost = rows["origin_unit_cost"].to_numpy(float)
    cost_available = np.isfinite(cost) & (cost > 0)
    weighted_denominator = float(cost[cost_available] @ actual[cost_available])
    weighted_error = cost[cost_available] @ np.abs(errors[cost_available])
    return {
        method: {
            "rows": len(rows),
            "rmsle": float(pooled[0, index]),
            "wape": float(pooled[1, index]),
            "smape": float(pooled[2, index]),
            "signed_bias": float(errors[:, index].sum() / actual.sum()),
            "cost_weighted_wape": float(weighted_error[index] / weighted_denominator)
            if weighted_denominator > 0 else None,
            "cost_weighted_rows": int(cost_available.sum()),
            "actual_quantity": float(actual.sum()),
            "cost_weighted_actual_quantity": weighted_denominator,
        }
        for index, method in enumerate(methods)
    }


def moving_block_indices(months, draws, seed, block_length=3):
    """Sample overlapping noncircular length-3 blocks, truncating the last block."""
    if months < block_length:
        raise ValueError("The moving block bootstrap requires at least three months")
    rng = np.random.Generator(np.random.PCG64(seed))
    block_count = (months + block_length - 1) // block_length
    starts = rng.integers(months - block_length + 1, size=(draws, block_count))
    return (starts[..., None] + np.arange(block_length)).reshape(draws, -1)[:, :months]


def diebold_mariano(monthly_loss_difference, lag=2):
    """Two-sided asymptotic DM test with Bartlett Newey-West lag 2."""
    values = np.asarray(monthly_loss_difference, dtype=float)
    n = len(values)
    mean = float(values.mean())
    centered = values - mean
    variance = float(centered @ centered / n)
    for offset in range(1, min(lag + 1, n)):
        variance += 2 * (1 - offset / (lag + 1)) * (centered[offset:] @ centered[:-offset]) / n
    statistic = float(mean / np.sqrt(variance / n)) if variance > 0 else None
    return {
        "months": n, "lag": lag, "mean_loss_delta": mean, "long_run_variance": variance,
        "statistic": statistic, "p_two_sided": float(2 * norm.sf(abs(statistic)))
        if statistic is not None else None,
    }


def trajectory_interval(by_key, draws, seed, metric_index):
    """Resample intact product-unit trajectories using common draws for both arms."""
    differences = np.empty(draws)
    rng = np.random.Generator(np.random.PCG64(seed))
    count = len(by_key)
    for start in range(0, draws, 128):
        end = min(start + 128, draws)
        selected = rng.integers(count, size=(end - start, count))
        weights = np.stack([np.bincount(draw, minlength=count) for draw in selected])
        scores = pooled_metrics(weights @ by_key)
        differences[start:end] = scores[:, metric_index, 0] - scores[:, metric_index, 1]
    return np.quantile(differences, [0.025, 0.975], method="linear").tolist()


def paired_inference(rows, methods, settings, *, include_supporting=True, comparisons=None):
    comparisons = COMPARISONS if comparisons is None else comparisons
    losses = loss_totals(rows["actual"], rows[list(methods)])
    months, month_indices = np.unique(rows["target_month"], return_inverse=True)
    if list(months) != list(pd.period_range(months[0], months[-1], freq="M").strftime("%Y%m")):
        raise ValueError("Expected a contiguous target-month evaluation window")
    totals = np.stack([losses[month_indices == index].sum(axis=0) for index in range(len(months))])
    month_scores = pooled_metrics(totals)
    sums = totals.sum(axis=0)
    overall = pooled_metrics(sums)
    omitted = pooled_metrics(sums - totals)
    draws = moving_block_indices(len(months), settings["draws"], settings["seed"], settings["block_length"])
    bootstrap = pooled_metrics(totals[draws].sum(axis=1))
    challenger = methods.index(PRIMARY)
    result = {}
    for metric_index, (metric, reference) in enumerate(comparisons.items()):
        ref = methods.index(reference)
        delta = float(overall[metric_index, challenger] - overall[metric_index, ref])
        differences = bootstrap[:, metric_index, challenger] - bootstrap[:, metric_index, ref]
        # Squared log loss for RMSLE and absolute loss normalized by actual for WAPE.
        monthly_loss = month_scores[:, metric_index, [challenger, ref]]
        if metric == "rmsle":
            monthly_loss = np.square(monthly_loss)
        result[metric] = {
            "vs": reference, "delta": delta,
            "relative_change": delta / overall[metric_index, ref]
            if overall[metric_index, ref] else None,
            "block_ci95": np.quantile(differences, [0.025, 0.975], method="linear").tolist(),
            "monthly_delta": dict(zip(months, (month_scores[:, metric_index, challenger]
                                               - month_scores[:, metric_index, ref]).tolist(), strict=True)),
            "leave_one_month_out": dict(zip(months, (omitted[:, metric_index, challenger]
                                                     - omitted[:, metric_index, ref]).tolist(), strict=True)),
        }
        if include_supporting:
            result[metric]["diebold_mariano"] = diebold_mariano(monthly_loss[:, 0] - monthly_loss[:, 1], settings["newey_west_lag"])
    if include_supporting:
        for metric_index, (metric, reference) in enumerate(comparisons.items()):
            trajectory = trajectory_totals(
                rows["product_unit_key"], loss_totals(rows["actual"], rows[[PRIMARY, reference]])
            )
            result[metric]["trajectory_ci95"] = trajectory_interval(
                trajectory, settings["draws"], settings["seed"], metric_index
            )
    return result
