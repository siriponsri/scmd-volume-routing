"""Matched point, interval, annual-event and asymmetric-cost endpoints."""

from itertools import groupby

import numpy as np

from .calendar import ARMS, INTERVALS, MEDIAN, QUANTILES, SETTINGS, horizon_columns, maturity_cutoff
from .calibration import PERSISTENCE, apply_isotonic, calibrate_intervals


def pinball_loss(actual, forecast, ratio):
    error = actual - forecast
    return np.maximum(ratio * error, (ratio - 1) * error)


def interval_scores(actual, lower, upper, scale, level):
    available = np.isfinite(actual) & np.isfinite(lower) & np.isfinite(upper)
    coverage = np.where(available, (lower <= actual) & (actual <= upper), np.nan)
    width = np.where(available, (upper - lower) / scale, np.nan)
    distance = np.maximum.reduce([lower - actual, actual - upper, np.zeros_like(actual)])
    score = width + 2 / (1 - level / 100) * distance / scale
    return coverage, width, score


def brier_loss(probability, event):
    return np.square(probability - event)


def mean(values):
    return float(np.mean(values)) if len(values) else None


def aggregate(batches):
    batches = [valid for batch in batches if len(valid := batch[np.isfinite(batch)])]
    return {"pairs": sum(map(len, batches)), "dates": len(batches),
            "pair_mean": mean(np.concatenate(batches)) if batches else None,
            "equal_origin_mean": mean([mean(batch) for batch in batches])}


def relative_margin(challenger, control):
    if challenger is None or control is None or control <= 0:
        return None, False
    return 100 * (1 - challenger / control), challenger <= (1 - SETTINGS["point_margin"]) * control


def monthly_metrics(raw, adjusted, actual, volume):
    for variant, estimates in (("raw", raw), ("recalibrated", adjusted)):
        for level, (lower, upper) in INTERVALS.items():
            values = interval_scores(actual, estimates[:, lower], estimates[:, upper], volume, level)
            for metric, result in zip(("coverage", "width", "interval_score"), values, strict=True):
                yield (variant, metric, level), result
        for ratio in SETTINGS["pinball_quantiles"]:
            loss = pinball_loss(actual, estimates[:, QUANTILES.index(ratio)], ratio)
            yield (variant, "pinball", ratio), loss / volume
            yield (variant, "pinball_units", ratio), loss


def monthly_table(labelled, calibration):
    point, metrics, common_80 = {}, {}, {}
    for forecast, actual in labelled:
        issue = forecast.issue
        population = forecast.population
        interval = issue.horizon in SETTINGS["interval_horizons"]
        cutoff = maturity_cutoff(issue.decision)
        by_arm = {}
        for arm, raw in forecast.estimates.items():
            point_value = raw[:, MEDIAN] if interval else raw
            loss = np.abs(actual - point_value) / population.point_scale
            point.setdefault(arm, []).append(loss)
            if not interval:
                continue
            adjustment = calibration.adjustments(issue.horizon, arm, cutoff)
            issued = calibrate_intervals(raw, population.volume, adjustment)
            for (variant, metric, level), values in monthly_metrics(raw, issued, actual, population.volume):
                metrics.setdefault((arm, variant, metric, level), []).append(values)
                if level == 80 and arm in ARMS:
                    by_arm[arm, variant, metric] = values
        if interval:
            for variant in ("raw", "recalibrated"):
                matched = np.logical_and.reduce([np.isfinite(by_arm[arm, variant, "coverage"]) for arm in ARMS])
                for arm in ARMS:
                    for metric in ("coverage", "width", "interval_score"):
                        values = by_arm[arm, variant, metric][matched]
                        common_80.setdefault((arm, variant, metric), []).append(values)
    point = {arm: aggregate(batches) for arm, batches in point.items()}
    metrics = [{"arm": arm, "variant": variant, "metric": name, "level": level, **aggregate(values)}
               for (arm, variant, name, level), values in metrics.items()]
    common = [{"arm": arm, "variant": variant, "metric": name, "level": 80, **aggregate(values)}
              for (arm, variant, name), values in common_80.items()]
    return point, metrics, common


def reliability(probability, event, bins):
    result = []
    for n in range(bins):
        low, high = n / bins, (n + 1) / bins
        keep = (probability >= low) & ((probability < high) | ((n == bins - 1) & (probability == 1)))
        result.append({"bin": n, "pairs": int(keep.sum()),
                       "mean_probability": mean(probability[keep]), "event_prevalence": mean(event[keep])})
    return result


def nonoverlapping_blocks(dates, length):
    ordered = sorted(set(dates))
    runs = groupby(enumerate(ordered), key=lambda item: item[1].ordinal - item[0])
    return sum(sum(1 for _ in run) // length for _, run in runs)


def annual_table(labelled, calibration, knots):
    probabilities, isotonic, events, dates = {}, {}, [], []
    for forecast, actual in labelled:
        issued = calibration.probabilities(forecast)
        matched = np.logical_and.reduce([np.isfinite(values) for values in issued.values()])
        if not matched.any():
            continue
        base = forecast.population.baseline
        event = actual[matched] >= PERSISTENCE * base[matched]
        events.append(event)
        dates.append(forecast.issue.end)
        for arm, values in issued.items():
            probabilities.setdefault(arm, []).append(values[matched])
            if arm in knots:
                isotonic.setdefault(arm, []).append(apply_isotonic(values[matched], knots[arm]))
    result = []
    if not events:
        return result
    actual = np.concatenate(events)
    frequency = np.concatenate(probabilities["development_frequency"])
    reference = float(brier_loss(frequency, actual).mean())
    for variant, estimates in (("raw", probabilities), ("isotonic", isotonic)):
        for arm, batches in estimates.items():
            values = np.concatenate(batches)
            if not np.isfinite(values).all():
                continue
            brier = float(brier_loss(values, actual).mean())
            result.append({"arm": arm, "variant": variant, "pairs": len(actual), "dates": len(dates),
                           "nonoverlapping_annual_blocks": nonoverlapping_blocks(dates, SETTINGS["annual_months"]),
                           "event_prevalence": mean(actual), "brier": brier, "mean_probability": mean(values),
                           "brier_skill_vs_development_frequency": 1 - brier / reference if reference else None,
                           "reliability": reliability(values, actual, 5 if variant == "raw" else 10)})
    return result


def upper_quantile(raw, ratio):
    right = int(np.searchsorted(QUANTILES, ratio))
    if QUANTILES[right] == ratio:
        return raw[:, right]
    left = right - 1
    weight = (ratio - QUANTILES[left]) / (QUANTILES[right] - QUANTILES[left])
    return raw[:, left] + (raw[:, right] - raw[:, left]) * weight


def cost_table(actual, prices, candidates, ratio):
    """Compare quantity and indicative-price losses on common rows within each unit system."""
    matched = np.isfinite(actual) & np.logical_and.reduce([np.isfinite(values) for values in candidates.values()])
    priced = matched & np.isfinite(prices) & (prices > 0)
    return {
        arm: (pinball_loss(actual[matched], values[matched], ratio),
              prices[priced] * pinball_loss(actual[priced], values[priced], ratio))
        for arm, values in candidates.items()
    }


def costs(labelled, calibration):
    first = min(forecast.issue.decision for forecast, _ in labelled)
    h = labelled[0][0].issue.horizon
    cutoff = maturity_cutoff(first)
    result = []
    for index, ratio in enumerate(SETTINGS["critical_ratios"]):
        by_arm = {}
        for forecast, actual in labelled:
            population = forecast.population
            candidates = {}
            for arm, raw in forecast.estimates.items():
                if arm in ("chronos", "grouped"):
                    candidates[arm] = upper_quantile(raw, ratio)
                else:
                    offset = calibration.cost_offsets(h, arm, cutoff)[index]
                    if np.isfinite(offset):
                        candidates[arm] = np.maximum(0, raw[:, MEDIAN] + population.volume * offset)
            for arm, losses in cost_table(actual, population.price, candidates, ratio).items():
                by_arm.setdefault(arm, []).append(losses)
        table = []
        for arm, batches in by_arm.items():
            units, value = (np.concatenate(losses) for losses in zip(*batches, strict=True))
            table.append({"arm": arm, "critical_ratio": ratio, "pairs": len(units), "priced_pairs": len(value),
                          "pinball_units": mean(units), "pinball_gbp": mean(value)})
        for metric in ("pinball_units", "pinball_gbp"):
            best = min((row[metric] for row in table if row[metric] is not None), default=None)
            for row in table:
                row[f"{metric}_winner"] = best is not None and row[metric] == best
        result.extend(table)
    return result


def band_decisions(common):
    scores = {(row["variant"], row["arm"], row["metric"]): row for row in common}
    coverage = scores["recalibrated", "chronos", "coverage"]
    lo, hi = SETTINGS["coverage_range"]
    supported = coverage["dates"] >= SETTINGS["minimum_evaluation_dates"]
    calibrated = supported and coverage["pair_mean"] is not None and lo <= coverage["pair_mean"] <= hi
    chronos = scores["recalibrated", "chronos", "interval_score"]["pair_mean"]
    useful = calibrated and all(chronos < scores["recalibrated", arm, "interval_score"]["pair_mean"]
                                for arm in ("naive", "seasonal_naive"))
    ranks = {}
    for variant in ("raw", "recalibrated"):
        eligible = sorted((scores[variant, arm, "interval_score"]["pair_mean"], arm) for arm in ARMS
                          if (value := scores[variant, arm, "coverage"]["pair_mean"]) is not None
                          and lo <= value <= hi)
        ranks[variant] = [arm for _, arm in eligible]
    eligible_fan = supported and ranks["recalibrated"][:1] == ["chronos"] and all(
        chronos < scores["recalibrated", arm, "interval_score"]["pair_mean"]
        for arm in ranks["recalibrated"][1:]
    )
    return {"calibration_pass": calibrated, "useful_fan_pass": useful, "coverage_eligible_fan_pass": eligible_fan,
            "coverage_eligible_rank": ranks}


def score_window(labelled, calibration, knots):
    by_horizon = {}
    for forecast, actual in labelled:
        by_horizon.setdefault(forecast.issue.horizon, []).append((forecast, actual))
    report = {"point": [], "monthly": [], "matched_80": [], "annual": [], "cost": [], "criteria": []}
    for h, rows in sorted(by_horizon.items(), key=lambda item: item[0] or 0):
        if h is None:
            report["annual"] = annual_table(rows, calibration, knots)
            continue
        axis = horizon_columns(h)
        point, monthly, common = monthly_table(rows, calibration)
        chronos = point["chronos"]
        margins = {arm: relative_margin(chronos["pair_mean"], point[arm]["pair_mean"])
                   for arm in ARMS if arm != "chronos"}
        for arm, stats in point.items():
            margin, passed = margins.get(arm, (None, None))
            report["point"].append({**axis, "arm": arm, **stats,
                                    "chronos_gain_percent": margin, "one_percent_margin_pass": passed})
        supported = chronos["dates"] >= SETTINGS["minimum_evaluation_dates"]
        criteria = {**axis, "point_vs_two_naive": supported and all(margins[arm][1] for arm in ("naive", "seasonal_naive")),
                    "point_vs_all_controls": supported and all(passed for _, passed in margins.values())}
        if common:
            criteria.update(band_decisions(common))
        report["criteria"].append(criteria)
        report["monthly"].extend({**axis, **row} for row in monthly)
        report["matched_80"].extend({**axis, **row} for row in common)
        if h in SETTINGS["cost_horizons"]:
            report["cost"].extend({**axis, **row} for row in costs(rows, calibration))
    return report
