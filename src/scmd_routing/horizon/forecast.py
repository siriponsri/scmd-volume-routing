"""Origin-eligible population and frozen forecasts."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby, product
from math import ceil

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.special import ndtri

from ..models import combine
from ..panel import available_context, model_groups, origin_features, trust_quantities
from .calendar import ARMS, MEDIAN, QUANTILES, SETTINGS, Issue, maturity_cutoff, month

KEY = "product_unit_key"
MODEL = SETTINGS["chronos"]
SHORT = SETTINGS["short_bridge"]
ETS_GRID = np.array(list(product(*(SETTINGS["ets_grid"][name] for name in ("alpha", "beta", "phi")))))


@dataclass
class Population:
    keys: pd.Index
    context: np.ndarray
    volume: np.ndarray
    baseline: np.ndarray
    point_scale: np.ndarray
    price: np.ndarray
    top: np.ndarray


@dataclass
class Forecast:
    issue: Issue
    population: Population
    estimates: dict
    tree: np.ndarray | None = None


def cohort(history, last_price, share_bps):
    """First positive is at least 12 months old, counting that first month."""
    trailing = SETTINGS["trailing_months"]
    values = history.to_numpy()
    recent = values[:, -trailing:]
    volume = recent.mean(axis=1)
    eligible = (volume > 0) & (values[:, :1 - trailing] > 0).any(axis=1)
    rows = np.flatnonzero(eligible)
    rows = rows[np.argsort(volume[rows], kind="stable")]
    keys = history.index[rows]
    context = history.loc[keys].iloc[:, -MODEL["context_months"]:].to_numpy(dtype=float)
    variation = np.abs(np.diff(context, axis=1)).mean(axis=1)
    scale = np.maximum(variation, SETTINGS["point_scale_floor"] * volume[rows])
    ranked = np.lexsort((keys, -context[:, -1]))
    top = np.zeros(len(keys), dtype=bool)
    top[ranked[:ceil(len(keys) * share_bps / 10_000)]] = True
    return Population(keys, context, volume[rows], context[:, -trailing:].sum(axis=1), scale,
                      last_price.reindex(keys).to_numpy(), top)


def baseline_quantiles(context, length, mature_length):
    h = np.arange(1, length + 1)
    mature = context[:, :mature_length]
    differences = np.diff(mature, axis=1)
    seasonal = mature[:, 12:] - mature[:, :-12]
    seasons = np.ceil(h / 12)
    if seasonal.shape[1] == 0:
        seasonal, seasons = differences, h
    forecasts = {}
    for arm, point, residuals, moves in (
        ("naive", np.repeat(context[:, -1:], length, axis=1), differences, h),
        ("seasonal_naive", context[:, -12:][:, (h - 1) % 12], seasonal, seasons),
    ):
        offsets = np.quantile(residuals, QUANTILES, axis=1).T
        offsets[:, :MEDIAN] = np.minimum(offsets[:, :MEDIAN], 0)
        offsets[:, MEDIAN] = 0
        offsets[:, MEDIAN + 1:] = np.maximum(offsets[:, MEDIAN + 1:], 0)
        forecasts[arm] = point[:, :, None] + np.sqrt(moves)[None, :, None] * offsets[:, None, :]
    return forecasts


def ets_quantiles(context, length, mature_length):
    """Fit additive innovations and damped trend, then advance the state through origin."""
    alpha, beta, phi = ETS_GRID.T[:, None, :]
    rows = np.arange(len(context))
    level = np.broadcast_to(context[:, :1], (len(context), len(ETS_GRID))).copy()
    trend = np.zeros_like(level)
    sse = np.zeros_like(level)
    for value in context.T[1:mature_length]:
        damped = phi * trend
        prediction = level + damped
        error = value[:, None] - prediction
        level = prediction + alpha * error
        trend = damped + beta * error
        sse += error**2
    selected = sse.argmin(axis=1)
    alpha, beta, phi = ETS_GRID[selected].T[:, :, None]
    level, trend = level[rows, selected, None], trend[rows, selected, None]
    for value in context.T[mature_length:]:
        trend = phi * trend
        prediction = level + trend
        error = value[:, None] - prediction
        level = prediction + alpha * error
        trend += beta * error
    h = np.arange(1, length + 1)
    damp_sum = np.cumsum(phi**h, axis=1)
    point = level + trend * damp_sum
    weights = np.concatenate([np.ones((len(rows), 1)), (alpha + beta * damp_sum)[:, :-1]], axis=1)
    sigma2 = sse[rows, selected] / (mature_length - 1)
    deviation = np.sqrt(sigma2[:, None] * np.cumsum(weights**2, axis=1))
    return point[:, :, None] + deviation[:, :, None] * ndtri(QUANTILES)


def chronos_quantiles(pipeline, targets, length):
    values, _ = pipeline.predict_quantiles(
        targets, prediction_length=length, quantile_levels=list(QUANTILES),
        context_length=MODEL["context_months"], batch_size=MODEL["batch_size"],
        cross_learning=MODEL["cross_learning"],
    )
    return [value.numpy() for value in values]


def finish(values, shape):
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid forecast; expected shape {shape} and finite quantiles")
    return np.sort(np.maximum(values, 0), axis=-1)


def full_paths(pipeline, population, issue):
    context = population.context
    length = MODEL["prediction_length"]
    first = issue.origin - (context.shape[1] - 1)
    last = min(issue.origin, maturity_cutoff(issue.decision))
    maturity = max(0, (last - first).n + 1)
    if maturity < 2:
        raise ValueError(f"Insufficient mature fitting history at {issue.origin}")
    targets = [{"target": row} for row in context.astype(np.float32)]
    paths = baseline_quantiles(context, length, maturity)
    paths["ets"] = ets_quantiles(context, length, maturity)
    paths["chronos"] = np.concatenate(chronos_quantiles(pipeline, targets, length), axis=0)
    return {arm: finish(path, (len(context), length, len(QUANTILES))) for arm, path in paths.items()}


class ShortBridge:
    """Two short-horizon reference arms on the same eligible population."""

    def __init__(self, author, raw, product_month):
        self.author = author
        self.raw = raw
        self.product_month = product_month
        self.trees = {}

    @lru_cache(maxsize=24)
    def trust(self, label):
        return trust_quantities(self.raw, [label], end=label)[label]

    def features(self, issue, keys):
        cutoff = month(SHORT["tree_target_end"])
        if cutoff > maturity_cutoff(issue.decision):
            return None
        end = cutoff.strftime("%Y%m")
        if not self.trees:
            train = self.product_month.loc[self.product_month["year_month"].le(end)]
            features = origin_features(self.author, train, end=end)
            for h in SHORT["horizons"]:
                periods = pd.PeriodIndex(train["year_month"], freq="M") - h
                labels = train[[KEY, "quantity"]].rename(columns={"quantity": "actual"})
                labels = labels.assign(year_month=periods.strftime("%Y%m"))
                pairs = features.merge(labels, on=[KEY, "year_month"], validate="one_to_one")
                pairs["target_next_log_quantity"] = np.log1p(pairs["actual"])
                self.trees[h], _ = self.author.fit_lgbm(
                    pairs, pairs.iloc[:1], self.author.FULL_FEATURES, SHORT["tree_estimators"],
                )
        label = issue.origin.strftime("%Y%m")
        history = self.product_month.loc[self.product_month["year_month"].le(label)]
        current = origin_features(self.author, history, end=label, include_zero=True)
        return current.loc[current["year_month"].eq(label)].set_index(KEY).loc[keys, self.author.FULL_FEATURES]

    def issue(self, pipeline, history, population, issues):
        origin = issues[0].origin
        keys = population.keys.to_list()
        trust = pd.concat([self.trust(value.strftime("%Y%m"))
                           for value in pd.period_range(end=origin, periods=12, freq="M")], ignore_index=True)
        groups = model_groups(keys, trust, dict(zip(keys, population.volume, strict=True)))
        contexts = available_context(history, keys, origin.strftime("%Y%m"))
        targets = [{"target": np.stack([contexts[key] for key in group])} for group in groups]
        features = self.features(issues[0], keys)
        output = {}
        for issue in issues:
            h = issue.horizon
            values = {}
            for group, estimate in zip(groups, chronos_quantiles(pipeline, targets, h), strict=True):
                values.update(zip(group, finish(estimate, (len(group), h, len(QUANTILES)))[:, -1], strict=True))
            tree = None if features is None else np.maximum(np.expm1(self.trees[h].predict(features)), 0)
            output[h] = (np.stack([values[key] for key in keys]).astype(float), tree)
        return output


def issue_forecasts(pipeline, wide, prices, schedule, share_bps, bridge=None, *, progress=False):
    forecasts = []
    for origin, subset in groupby(schedule, key=lambda row: row.origin):
        issues = list(subset)
        label = origin.strftime("%Y%m")
        history = wide.loc[:, :label]
        population = cohort(history, prices[label], share_bps)
        if not len(population.keys):
            continue
        paths = full_paths(pipeline, population, issues[0])
        short = [row for row in issues if row.horizon in SHORT["horizons"]]
        bridge_paths = bridge.issue(pipeline, history, population, short) if bridge is not None and short else {}
        for row in issues:
            h = row.horizon
            if h is None:
                start, stop = (row.start - origin).n - 1, (row.end - origin).n
                estimates = {arm: paths[arm][:, start:stop, MEDIAN].sum(axis=1) for arm in ARMS}
            else:
                quantiles = slice(None) if h in SETTINGS["interval_horizons"] else MEDIAN
                estimates = {arm: paths[arm][:, h - 1, quantiles].astype(float, copy=True) for arm in ARMS}
            tree = None
            if h in bridge_paths:
                estimates["grouped"], tree = bridge_paths[h]
            forecasts.append(Forecast(row, population, estimates, tree))
        if progress:
            print(f"{origin}: {len(population.keys):,} eligible series, {len(issues)} issue dates/horizons", flush=True)
    return forecasts


def route_point(forecast, intercept, slopes):
    grouped = forecast.estimates["grouped"][:, MEDIAN]
    blended = combine(np.column_stack((forecast.tree, grouped)), intercept, slopes)
    return np.where(forecast.population.top, grouped, blended)


class Route:
    """Fit chronologically disjoint point and residual-quantile layers."""

    def __init__(self, development):
        self.fits = {}
        for h in SHORT["horizons"]:
            rows = [(forecast, actual) for forecast, actual in development
                    if forecast.issue.horizon == h and forecast.tree is not None]
            low, high = map(month, SHORT["blend_targets"])
            blend = [(forecast, actual) for forecast, actual in rows if low <= forecast.issue.end <= high]
            low, high = map(month, SHORT["wrapper_targets"])
            wrapper = [(forecast, actual) for forecast, actual in rows if low <= forecast.issue.end <= high]
            if min(len(blend), len(wrapper)) < SETTINGS["minimum_development_dates"]:
                continue
            x, y = [], []
            for forecast, actual in blend:
                keep = (forecast.population.context[:, -1] > 0) & (actual > 0)
                x.append(np.column_stack((forecast.tree, forecast.estimates["grouped"][:, MEDIAN]))[keep])
                y.append(actual[keep])
            x, y = np.log1p(np.concatenate(x)), np.log1p(np.concatenate(y))
            slopes, _ = nnls(x - x.mean(axis=0), y - y.mean())
            intercept = float(y.mean() - x.mean(axis=0) @ slopes)
            errors = [np.log1p(actual) - np.log1p(route_point(forecast, intercept, slopes))
                      for forecast, actual in wrapper]
            offsets = np.quantile(np.concatenate(errors), QUANTILES)
            self.fits[h] = (intercept, slopes, offsets - offsets[MEDIAN])

    def add(self, forecasts):
        for forecast in forecasts:
            h = forecast.issue.horizon
            if h not in self.fits or forecast.tree is None:
                continue
            cutoff = maturity_cutoff(forecast.issue.decision)
            if cutoff < month(SHORT["blend_targets"][1]):
                continue
            intercept, slopes, offsets = self.fits[h]
            point = route_point(forecast, intercept, slopes)
            estimates = np.full((len(point), len(QUANTILES)), np.nan)
            if cutoff >= month(SHORT["wrapper_targets"][1]):
                estimates = np.maximum(np.expm1(np.log1p(point)[:, None] + offsets), 0)
            estimates[:, MEDIAN] = point
            forecast.estimates["routed"] = estimates
