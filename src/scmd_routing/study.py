"""Recompute the two frozen horizon evaluations using public inputs."""

from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .benchmark import aggregate, khan_module, load_benchmark_panel, validate_published_reference
from .downloads import asset, scmd_inputs
from .experts import baseline_predictions, expert_predictions, freeze_expert
from .metrics import metric_rows, paired_inference
from .models import chronos_at_origin, combine, fit_once, fit_trees, sanitize, tree_predictions
from .panel import (
    HISTORY_START, PAIR_KEY, labels, month_range, next_month_labels, origin_features,
    quantity_grid, shift_month, trust_quantities,
)
from .routing import PRIMARY, add_controls, origin_auxiliary, rank_controls, routing_counts, top_bucket
from .vintage import vintage_effects


def load_model(root, config):
    import torch
    from chronos import Chronos2Pipeline

    snapshot = asset(root, config, "chronos_config").parent
    asset(root, config, "chronos_weights")
    torch.set_num_threads(config["model"]["threads"])
    return Chronos2Pipeline.from_pretrained(
        snapshot, local_files_only=True, device_map="cpu", torch_dtype=torch.float32
    )


def coefficients(fit):
    return fit["intercept"], fit["slopes"]


def prepare_scoring(forecasts, product, window, horizon):
    targets = product.loc[product["year_month"].between(window["target_start"], window["target_end"])]
    outcomes = (next_month_labels(targets) if horizon == 1 else
                labels(targets, window["target_start"], window["target_end"], horizon))
    scored = forecasts.merge(outcomes, on=PAIR_KEY, validate="one_to_one")
    expected = month_range(window["target_start"], window["target_end"])
    if sorted(scored["target_month"].unique()) != expected or not scored["actual"].gt(0).all():
        raise ValueError("Incomplete positive target-month cohort")
    return scored


def forecast_origin(pipeline, horizon, origin, current, quantities, trust, predictions,
                    quota, batch_size, *, lags=None, expert=None, include_ungrouped=True):
    rows, diagnostics = chronos_at_origin(
        pipeline, origin, current, quantities, trust, batch_size,
        horizon=horizon, include_ungrouped=include_ungrouped,
    )
    for name, predicted in predictions.items():
        rows[name], diagnostics[f"{name}_fallbacks"] = sanitize(predicted, rows["current_issue"])
    if horizon == 1:
        auxiliary, _ = origin_auxiliary(current, quantities, origin, quota)
        rows = rows.merge(auxiliary, on=PAIR_KEY, validate="one_to_one")
    else:
        keys = rows["product_unit_key"]
        for name, values in baseline_predictions(quantities, keys, origin, lags).items():
            rows[name] = values
        if expert is not None:
            rows["ets_tsb"], demand_class = expert_predictions(quantities, keys, origin, expert)
            rows["demand_class"] = demand_class.to_numpy()
        rows["origin_unit_cost"] = current["cost"].to_numpy() / rows["current_issue"]
        rows = rows.merge(rank_controls(rows, quota), on=PAIR_KEY, validate="one_to_one")
    rows["routed"] = top_bucket(rows, quota)
    return rows, diagnostics


def mixed_vintage(author, pipeline, root, product, window, settings, config, trees,
                  final_trust, final_forecasts, final_scored):
    last = window["origin_end"]
    raw = scmd_inputs(root, "provisional", last)
    with TemporaryDirectory(prefix="provisional-", dir=root) as staging:
        provisional, _, _ = aggregate(author, raw, staging, window["origin_start"], last)
    origins = month_range(window["origin_start"], last)
    if sorted(provisional["year_month"].unique()) != origins or provisional.duplicated(PAIR_KEY).any():
        raise ValueError("Incomplete provisional origin months or duplicate keys")
    trust = trust_quantities(raw, origins, end=last)
    quota = config["routing_share_bps"]
    fit = coefficients(settings["grouped_blend"])
    forecasts = []
    for origin in origins:
        replacement = provisional.loc[provisional["year_month"].eq(origin)]
        history = pd.concat([product.loc[product["year_month"].lt(origin)], replacement], ignore_index=True)
        current = origin_features(author, history, end=origin)
        current = current.loc[current["year_month"].eq(origin)]
        rows, _ = forecast_origin(
            pipeline, 3, origin, current, quantity_grid(history, origin),
            {**final_trust, origin: trust[origin]}, tree_predictions(trees, current), quota,
            config["model"]["batch_size"], lags=settings["baseline_lags"], include_ungrouped=False,
        )
        blend = combine(rows[["trust_lightgbm", "chronos_grouped"]].to_numpy(), *fit)
        rows[PRIMARY] = np.where(rows["routed"], rows["chronos_grouped"], blend)
        forecasts.append(rows)
    eligible = pd.concat(forecasts, ignore_index=True)
    scored = prepare_scoring(eligible, product, window, 3)
    return {
        "as_issued_verified": False,
        "scope": "Provisional origin month with finalised earlier history and targets",
        **vintage_effects(final_forecasts, final_scored, eligible, scored),
    }


def run_study(root, config, horizon, window_name, *, include_mixed=False):
    settings = config["one_month" if horizon == 1 else "three_month"]
    window = settings["windows"][window_name]
    first, last = window["origin_start"], window["origin_end"]
    cutoff = window["fit_target_cutoff"]
    quota = config["routing_share_bps"]
    author = khan_module(asset(root, config, "khan_notebook"), config["source_files"]["khan_notebook"]["sha256"])
    product, _, raw = load_benchmark_panel(author, root, window["target_end"])
    pipeline = load_model(root, config)
    history = product.loc[product["year_month"].le(last)]
    panel = origin_features(author, history, end=last)
    origins = panel.groupby("year_month", sort=False)
    trust = trust_quantities(raw, month_range(shift_month(first, -11), last), end=last)
    if horizon == 1:
        quantities = history.pivot(index="product_unit_key", columns="year_month", values="quantity").fillna(0)
        trees, initial, count = fit_once(author, product, origins.get_group(first), cutoff)
        training = {"rows_per_tree": count, "target_cutoff": cutoff}
        smearing = settings["smearing_factors"][window_name]
        ungrouped = coefficients(settings["ungrouped_blend"])
        expert = None
    else:
        quantities = quantity_grid(history, last)
        trees, initial, training = fit_trees(author, product, panel, origins.get_group(first), cutoff)
        if training["latest_origin"] != window["last_training_origin"] or training["latest_target"] != cutoff:
            raise ValueError("Unexpected three-month tree training boundary")
        smearing = settings["smearing_factor"]
        ungrouped = None
        expert = freeze_expert(quantities, cutoff)

    forecasts = []
    diagnostics = {}
    for origin in month_range(first, last):
        current = origins.get_group(origin)
        predictions = initial if origin == first else tree_predictions(trees, current)
        rows, diagnostics[origin] = forecast_origin(
            pipeline, horizon, origin, current, quantities, trust, predictions,
            quota, config["model"]["batch_size"], lags=settings.get("baseline_lags"), expert=expert,
        )
        forecasts.append(add_controls(rows, coefficients(settings["grouped_blend"]), quota,
                                      ungrouped_fit=ungrouped, smear_factor=smearing))
    eligible = pd.concat(forecasts, ignore_index=True)
    scored = prepare_scoring(eligible, product, window, horizon)
    methods = settings["methods"]
    pooled = metric_rows(scored, methods)
    if horizon == 1 and window_name == "historical":
        validate_published_reference(pooled, config["benchmark_reference"], len(scored))
    inference = config["inference"]
    paired = paired_inference(scored, methods, inference, include_supporting=horizon == 1 or window_name == "historical")
    report = {
        "horizon": horizon, "window": window_name, "dates": window, "training": training,
        "pooled": pooled, "paired": paired, "routing": routing_counts(eligible, quota),
        "by_recorded_unit": {str(unit): metric_rows(rows, methods) for unit, rows in scored.groupby("unit")},
        "by_volume_bucket": {str(bucket).lower(): metric_rows(rows, methods)
                             for bucket, rows in scored.groupby("routed")},
        "forecast_diagnostics": diagnostics,
        "post_release_minimum_relative_rmsle_gain_met": (
            bool(paired["rmsle"]["relative_change"] <= -inference["post_release_minimum_relative_rmsle_gain"])
            if window_name == "post_release" else None
        ),
    }
    if horizon == 1:
        report["paired_attribution"] = {
            ref: paired_inference(scored, [PRIMARY, ref], inference, comparisons={"rmsle": ref, "wape": ref})
            for ref in ("blend_grouped", "mean_routed", "naive_routed", "ungrouped_routed")
        }
    else:
        report["routed_minus_reference"] = {
            ref: {
                metric: {
                    "delta": pooled[PRIMARY][metric] - pooled[ref][metric],
                    "relative_change": (
                        (pooled[PRIMARY][metric] - pooled[ref][metric]) / pooled[ref][metric]
                        if pooled[ref][metric] else None
                    ),
                }
                for metric in ("rmsle", "wape")
            }
            for ref in ("trust_lightgbm", "shifted_mean", "recent_mean", "seasonal_naive", "current_issue")
        }
    if include_mixed:
        report["mixed_vintage"] = mixed_vintage(
            author, pipeline, root, product, window, settings, config, trees, trust, eligible, scored,
        )
    return report
