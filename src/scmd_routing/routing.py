"""Rank the complete origin-positive cohort and apply matched controls."""

import numpy as np

from .experts import statistical_expert
from .models import combine
from .panel import PAIR_KEY

PRIMARY = "volume_routed"
BIAS_CORRECTED = "volume_routed_bias_corrected"


def rank_by_volume(forecasts):
    """Use all origin-positive keys, including those missing a next-positive outcome."""
    ranked = forecasts.sort_values(
        ["year_month", "current_issue", "product_unit_key"], ascending=[True, False, True],
    )[PAIR_KEY].copy()
    by_origin = ranked.groupby("year_month", sort=False)
    ranked["volume_rank"] = by_origin.cumcount() + 1
    ranked["origin_forecast_keys"] = by_origin["product_unit_key"].transform("size")
    return ranked


def top_bucket(rows, share_bps):
    """Apply a ceiling quota within each origin."""
    bucket_size = (rows["origin_forecast_keys"].to_numpy() * share_bps + 9999) // 10000
    return rows["volume_rank"].to_numpy() <= bucket_size


def rank_controls(forecasts, share_bps):
    """Compute global and within-recorded-unit ranks before attaching actuals."""
    rank = rank_by_volume(forecasts)
    ordered = rank.sort_values(["year_month", "volume_rank"]).copy()
    ordered["unit"] = ordered["product_unit_key"].str.split("|", n=1).str[1]
    grouped = ordered.groupby(["year_month", "unit"], sort=False)
    counts = grouped["product_unit_key"].transform("size")
    ordered["within_unit_routed"] = grouped.cumcount() < (counts * share_bps + 9999) // 10000
    return ordered


def origin_auxiliary(current, quantity, origin, share_bps):
    refs = current[PAIR_KEY + ["quantity", "cost"]].copy()
    refs["current_issue"] = refs.pop("quantity")
    refs["origin_unit_cost"] = refs.pop("cost") / refs["current_issue"]
    ranks = rank_controls(refs, share_bps)
    refs["ets_tsb"], refs["demand_class"] = statistical_expert(
        quantity, refs["product_unit_key"], origin
    )
    refs = refs.drop(columns="current_issue").merge(ranks, on=PAIR_KEY, validate="one_to_one")
    return refs, ranks


def add_controls(rows, fit, share_bps, *, ungrouped_fit=None, smear_factor=None):
    rows = rows.copy()
    rows["routed"] = top_bucket(rows, share_bps)
    grouped = rows[["trust_lightgbm", "chronos_grouped"]].to_numpy()
    ungrouped = rows[["trust_lightgbm", "chronos_ungrouped"]].to_numpy()
    rows["blend_grouped"] = combine(grouped, *fit)
    if ungrouped_fit is not None:
        rows["blend_ungrouped"] = combine(ungrouped, *ungrouped_fit)
    for name, column in (
        (PRIMARY, "chronos_grouped"), ("mean_routed", "shifted_mean"), ("naive_routed", "current_issue"),
        ("ungrouped_routed", "chronos_ungrouped"),
    ):
        rows[name] = np.where(rows["routed"], rows[column], rows["blend_grouped"])
    if smear_factor is not None:
        if not np.isfinite(smear_factor) or smear_factor <= 0:
            raise ValueError("Expected a positive finite smearing factor")
        # Invert log1p after smearing (1 + quantity) and retain nonnegative forecasts.
        corrected = np.maximum(0, (1 + rows["blend_grouped"]) * smear_factor - 1)
        rows[BIAS_CORRECTED] = np.where(rows["routed"], rows[PRIMARY], corrected)
    rows["equal_log_average"] = combine(grouped, 0.0, (0.5, 0.5))
    return rows


def routing_counts(origin_rows, share_bps):
    ranks = origin_rows.copy()
    ranks["routed"] = top_bucket(ranks, share_bps)
    ranks["vmp"] = ranks["product_unit_key"].str.split("|", n=1).str[0]
    group = ranks.groupby(["year_month", "vmp"], sort=False)["routed"]
    split = group.transform("nunique").gt(1)
    changed = ranks["routed"].ne(ranks["within_unit_routed"])
    return {
        "origin_positive_rows": len(ranks),
        "routed_rows": int(ranks["routed"].sum()),
        "mixed_route_vmp_months": len(ranks.loc[split, ["year_month", "vmp"]].drop_duplicates()),
        "keys_in_mixed_route_vmp": int(ranks.loc[split, "product_unit_key"].nunique()),
        "key_months_in_mixed_route_vmp": int(split.sum()),
        "keys_routed_differently_under_within_unit_ranking": int(ranks.loc[changed, "product_unit_key"].nunique()),
        "key_months_routed_differently_under_within_unit_ranking": int(changed.sum()),
    }
