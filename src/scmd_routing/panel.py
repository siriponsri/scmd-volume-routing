"""Construct origin-known national features and Chronos context groups."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .downloads import raw_csv_path

HISTORY_START = "201904"
PAIR_KEY = ["year_month", "product_unit_key"]


def origin_features(author, product_month, *, end, include_zero=False):
    """Build published features without attaching any future label or cohort mask."""
    if not product_month["year_month"].between(HISTORY_START, end).all():
        raise ValueError("Feature input contains a month outside the supplied history")
    active = product_month.copy()
    by_month = active.groupby("year_month")
    active["unit_cost"] = active["cost"] / active["quantity"]
    active["quantity_share_of_month"] = active["quantity"] / by_month["quantity"].transform("sum")
    active["cost_share_of_month"] = active["cost"] / by_month["cost"].transform("sum")
    active = author._prior_expanding_features(active)
    keys = sorted(active["product_unit_key"].unique())
    months = author.month_range(HISTORY_START, end)
    index = pd.MultiIndex.from_product([keys, months], names=["product_unit_key", "year_month"])
    source_columns = [
        "quantity", "cost", "issue_records", "trust_count", "mean_qty_per_record",
        "median_qty_per_record", "unit_cost", "quantity_share_of_month", "cost_share_of_month",
        "prior_active_months", "prior_mean_trust_count", "prior_max_trust_count",
        "prior_mean_issue_records", "prior_quantity_cv",
    ]
    grid = active.set_index(["product_unit_key", "year_month"])[source_columns].reindex(index)
    grid = grid.fillna(0).reset_index()
    for column in ("quantity", "unit_cost", "issue_records", "trust_count"):
        grid[f"log_{column}"] = np.log1p(grid[column])
    periods = pd.PeriodIndex(grid["year_month"], freq="M")
    grid["month_num"] = periods.month
    grid["month_sin"] = np.sin(2 * np.pi * grid["month_num"] / 12)
    grid["month_cos"] = np.cos(2 * np.pi * grid["month_num"] / 12)
    grid["time_index_centered"] = periods.asi8 - periods.asi8.min()
    grouped = grid.groupby("product_unit_key", sort=False)
    for lag in (1, 2, 3, 6, 12):
        grid[f"lag{lag}_log_quantity"] = grouped["log_quantity"].shift(lag).fillna(0)
    shifted = grouped["log_quantity"].shift().groupby(grid["product_unit_key"])
    for window in (3, 6, 12):
        grid[f"roll{window}_log_quantity_mean"] = (
            shifted.rolling(window, min_periods=1).mean().droplevel(0).fillna(0)
        )
        grid[f"roll{window}_log_quantity_std"] = (
            shifted.rolling(window, min_periods=2).std().droplevel(0).fillna(0)
        )
    grid["roll3_quantity_mean"] = (
        grouped["quantity"].shift().groupby(grid["product_unit_key"])
        .rolling(3, min_periods=1).mean().droplevel(0).fillna(0)
    )
    return grid if include_zero else grid.loc[grid["quantity"].gt(0)].copy()


def trust_quantities(raw, months, *, end):
    results = {}
    identifiers = ["ODS_CODE", "VMP_SNOMED_CODE", "UNIT_OF_MEASURE_IDENTIFIER"]
    columns = [*identifiers, "TOTAL_QUANITY_IN_VMP_UNIT", "INDICATIVE_COST"]
    for month in months:
        if not HISTORY_START <= month <= end:
            raise ValueError(f"Month {month} is outside the supplied SCMD history")
        path = raw_csv_path(raw, f"scmd_final_{month}.csv")
        sample = pd.read_csv(path, usecols=columns, dtype=dict.fromkeys(identifiers, "category"))
        quantity = pd.to_numeric(sample["TOTAL_QUANITY_IN_VMP_UNIT"], errors="coerce")
        cost = pd.to_numeric(sample["INDICATIVE_COST"], errors="coerce")
        active = sample.loc[quantity.gt(0) & cost.gt(0), identifiers].copy()
        active["quantity"] = quantity.loc[active.index]
        results[month] = active.groupby(
            identifiers, sort=False, observed=True
        )["quantity"].sum().reset_index()
    for column in identifiers:
        categories = sorted({category for rows in results.values()
                             for category in rows[column].cat.categories})
        common = pd.CategoricalDtype(categories=categories, ordered=True)
        for rows in results.values():
            rows[column] = rows[column].astype(common)
    return results


def model_groups(keys, trust_rows, volume):
    """Group product-unit keys by unit and dominant trust; tie-break deterministically."""
    totals = trust_rows.groupby(
        ["VMP_SNOMED_CODE", "UNIT_OF_MEASURE_IDENTIFIER", "ODS_CODE"],
        as_index=False, sort=False, observed=True,
    )["quantity"].sum()
    totals.sort_values(["quantity", "ODS_CODE"], ascending=[False, True], inplace=True)
    totals.drop_duplicates(["VMP_SNOMED_CODE", "UNIT_OF_MEASURE_IDENTIFIER"], inplace=True)
    dominant = {(row.VMP_SNOMED_CODE, row.UNIT_OF_MEASURE_IDENTIFIER): row.ODS_CODE
                for row in totals.itertuples(index=False)}
    partitions = defaultdict(list)
    singletons = []
    for key in sorted(keys):
        vmp, unit = key.split("|", 1)
        trust = dominant.get((vmp, unit))
        if trust is None:
            singletons.append([key])
        else:
            partitions[unit, trust].append(key)
    groups = []
    for category in sorted(partitions):
        members = sorted(partitions[category], key=lambda key: (-volume[key], key.split("|", 1)[0]))
        groups.extend(members[index:index + 16] for index in range(0, len(members), 16))
    return groups + singletons


def available_context(quantities, keys, origin):
    history = quantities.loc[list(keys), :origin]
    values = history.to_numpy(dtype=np.float32, copy=True)
    first_positive = np.argmax(values > 0, axis=1)
    values[np.arange(values.shape[1])[None, :] < first_positive[:, None]] = np.nan
    return dict(zip(history.index, values[:, -48:], strict=True))


def shift_month(month, count):
    return (pd.Period(month, freq="M") + count).strftime("%Y%m")


def month_range(start, end):
    return list(pd.period_range(start, end, freq="M").strftime("%Y%m"))


def quantity_grid(product, through):
    return (product.loc[product["year_month"].le(through)]
            .pivot(index="product_unit_key", columns="year_month", values="quantity")
            .reindex(columns=month_range(HISTORY_START, through)).fillna(0))


def labels(product, start, end, horizon):
    outcomes = product.loc[product["year_month"].between(start, end), PAIR_KEY + ["quantity"]]
    outcomes = outcomes.loc[outcomes["quantity"].gt(0)].rename(
        columns={"year_month": "target_month", "quantity": "actual"}
    )
    origins = pd.PeriodIndex(outcomes["target_month"], freq="M") - horizon
    return outcomes.assign(year_month=origins.strftime("%Y%m"))


def next_month_labels(product_month):
    labels = product_month[PAIR_KEY + ["quantity"]].rename(
        columns={"year_month": "target_month", "quantity": "actual"}
    )
    origin = pd.PeriodIndex(labels["target_month"], freq="M") - 1
    labels["year_month"] = origin.strftime("%Y%m")
    return labels
