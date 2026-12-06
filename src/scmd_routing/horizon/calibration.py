"""Development-only conformal intervals and annual event probabilities."""

from functools import lru_cache
from math import ceil

import numpy as np
from scipy.optimize import isotonic_regression

from .calendar import ARMS, INTERVALS, MEDIAN, QUANTILES, SETTINGS, maturity_cutoff, month

MIN_DATES = SETTINGS["minimum_development_dates"]
PERSISTENCE = SETTINGS["annual_persistence_threshold"]
DEVELOPMENT_END = month(SETTINGS["development_target_end"])


def conformal_quantile(scores, dates, level):
    scores = np.asarray(scores, dtype=float)
    rank = ceil((len(scores) + 1) * level / 100)
    if dates < MIN_DATES or rank > len(scores):
        return np.nan
    value = np.partition(scores, rank - 1)[rank - 1]
    return float(value) if np.isfinite(value) else np.nan


def calibrate_intervals(raw, volume, adjustments):
    result = raw.copy()
    inner_lower = inner_upper = raw[:, MEDIAN]
    for level, (lo, hi) in INTERVALS.items():
        change = adjustments[level] * volume
        lower = np.maximum(0, np.minimum(raw[:, lo] - change, inner_lower))
        upper = np.maximum(raw[:, hi] + change, inner_upper)
        result[:, lo], result[:, hi] = lower, upper
        inner_lower = np.where(np.isfinite(lower), lower, inner_lower)
        inner_upper = np.where(np.isfinite(upper), upper, inner_upper)
    q75, q80, q90 = (QUANTILES.index(q) for q in (0.75, 0.8, 0.9))
    span = raw[:, q90] - raw[:, q75]
    weight = np.divide(raw[:, q80] - raw[:, q75], span,
                       out=np.full(len(raw), (0.8 - 0.75) / (0.9 - 0.75)), where=span > 0)
    result[:, q80] = result[:, q75] + weight * (result[:, q90] - result[:, q75])
    return result


def annual_probability(errors, centre, baseline):
    """Use the inclusive upper tail of sorted whole-year errors."""
    required = (PERSISTENCE * baseline - centre) / baseline
    return 1 - np.searchsorted(errors, required, side="left") / len(errors)


def fit_isotonic(probability, event):
    """Pool ties, fit weighted isotonic least squares, and retain interpolation knots."""
    x, groups, counts = np.unique(probability, return_inverse=True, return_counts=True)
    if not len(x):
        return None
    observed = np.bincount(groups, weights=event) / counts
    return x, isotonic_regression(observed, weights=counts).x


def apply_isotonic(probability, knots):
    return np.full_like(probability, np.nan) if knots is None else np.interp(probability, *knots)


class Calibration:
    def __init__(self, development):
        self.monthly = {}
        self.annual = []
        route_start = month(SETTINGS["short_bridge"]["conformal_target_start"])
        for forecast, actual in development:
            row = forecast.issue
            if row.end > DEVELOPMENT_END or row.window != "development":
                raise ValueError("Calibration requires development outcomes only")
            volume = forecast.population.volume
            if row.horizon is None:
                base = forecast.population.baseline
                errors = {arm: (actual - centre) / base for arm, centre in forecast.estimates.items()}
                self.annual.append((forecast, errors, actual >= PERSISTENCE * base))
                continue
            for arm, raw in forecast.estimates.items():
                if arm == "routed" and row.end < route_start:
                    continue
                scores = np.column_stack([
                    np.maximum(raw[:, lo] - actual, actual - raw[:, hi]) / volume
                    for lo, hi in INTERVALS.values()
                ])
                residual = (actual - raw[:, MEDIAN]) / volume
                self.monthly.setdefault((row.horizon, arm), []).append((row.end, scores, residual))

    @lru_cache(maxsize=512)
    def adjustments(self, horizon, arm, cutoff):
        examples = [scores for end, scores, _ in self.monthly.get((horizon, arm), ()) if end <= cutoff]
        scores = np.concatenate(examples) if examples else np.empty((0, len(INTERVALS)))
        return {level: conformal_quantile(column[np.isfinite(column)],
                                          sum(np.isfinite(example[:, index]).any() for example in examples), level)
                for index, (level, column) in enumerate(zip(INTERVALS, scores.T, strict=True))}

    @lru_cache(maxsize=64)
    def cost_offsets(self, horizon, arm, cutoff):
        examples = [errors for end, _, errors in self.monthly.get((horizon, arm), ()) if end <= cutoff]
        if not examples:
            return np.full(len(SETTINGS["critical_ratios"]), np.nan)
        errors = np.concatenate(examples)
        errors = errors[np.isfinite(errors)]
        return np.quantile(errors, SETTINGS["critical_ratios"]) if len(errors) else np.full(
            len(SETTINGS["critical_ratios"]), np.nan)

    @lru_cache(maxsize=64)
    def annual_pools(self, cutoff, offset):
        rows = [(errors, event) for forecast, errors, event in self.annual
                if forecast.issue.end <= cutoff and (forecast.issue.start - forecast.issue.origin).n == offset]
        if len(rows) < MIN_DATES:
            return {}, np.nan
        pools = {arm: np.sort(np.concatenate([errors[arm] for errors, _ in rows])) for arm in ARMS}
        return pools, float(np.concatenate([event for _, event in rows]).mean())

    def probabilities(self, forecast):
        issue = forecast.issue
        base = forecast.population.baseline
        pools, frequency = self.annual_pools(maturity_cutoff(issue.decision), (issue.start - issue.origin).n)
        return {arm: annual_probability(pools[arm], centre, base) if arm in pools else np.full(len(base), np.nan)
                for arm, centre in forecast.estimates.items()} | {
                    "development_frequency": np.full(len(base), frequency)}

    def isotonic(self):
        probabilities = {arm: [] for arm in ARMS}
        events = []
        for forecast, _, event in self.annual:
            issued = self.probabilities(forecast)
            if np.isfinite(issued["development_frequency"]).all():
                events.append(event)
                for arm in ARMS:
                    probabilities[arm].append(issued[arm])
        count = sum(len(event) for event in events)
        knots = {arm: fit_isotonic(np.concatenate(values), np.concatenate(events)) if count else None
                 for arm, values in probabilities.items()}
        return knots, {"pairs_per_arm": count, "dates_per_arm": len(events)}
