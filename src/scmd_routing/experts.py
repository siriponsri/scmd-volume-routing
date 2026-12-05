"""Calendar baselines and statistical experts for each forecast horizon."""

import numpy as np
import pandas as pd

ETS_ALPHA = np.arange(1, 101, dtype=float) / 100
TSB_ALPHA = 0.1
TSB_BETA = 0.1
ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def statistical_expert(quantity, keys, origin):
    """One-step ETS(A,N,N) or TSB using the calendar history through origin."""
    history = quantity.loc[list(keys), :origin].to_numpy(float)
    positive = history > 0
    first = positive.argmax(axis=1)
    counts = positive.sum(axis=1)
    if not (counts > 0).all() or not positive[:, -1].all():
        raise ValueError("Statistical expert requires origin-positive keys")
    adi = (history.shape[1] - first) / counts
    mean = history.sum(axis=1) / counts
    cv2 = (np.square(history).sum(axis=1) / counts - np.square(mean)) / np.square(mean)
    rare = adi >= ADI_CUTOFF
    variable = cv2 >= CV2_CUTOFF
    classification = np.select(
        [rare & variable, rare, variable], ["lumpy", "intermittent", "erratic"], default="smooth"
    )
    initial = history[np.arange(len(keys)), first]
    prediction = np.empty(len(keys))
    # For frequent histories, fit smoothing by one-step SSE with first-issue initialization.
    frequent = ~rare
    values = history[frequent]
    levels = np.broadcast_to(initial[frequent, None], (len(values), len(ETS_ALPHA))).copy()
    squared_error = np.zeros_like(levels)
    for month, observations in enumerate(values.T):
        residuals = np.where(month > first[frequent, None], observations[:, None] - levels, 0)
        squared_error += np.square(residuals)
        levels += ETS_ALPHA * residuals
    prediction[frequent] = levels[np.arange(len(values)), squared_error.argmin(axis=1)]

    sizes = initial[rare].copy()
    probabilities = np.ones(len(sizes))
    for month, observations in enumerate(history[rare].T):
        active = month > first[rare]
        issued = observations > 0
        probabilities += TSB_BETA * np.where(active, issued - probabilities, 0)
        sizes += TSB_ALPHA * np.where(active & issued, observations - sizes, 0)
    prediction[rare] = probabilities * sizes
    return prediction, classification


def baseline_predictions(quantity, keys, origin, lags_by_method):
    history = quantity.loc[list(keys), :origin].to_numpy(float)
    first = (history > 0).argmax(axis=1)
    current = history[:, -1]
    result = {}
    for method, lags in lags_by_method.items():
        positions = history.shape[1] - 1 - np.array(lags)
        fallback = positions[None, :] < first[:, None]
        terms = np.where(fallback, current[:, None], history[:, np.maximum(0, positions)])
        result[method] = terms.mean(axis=1)
        result[f"{method}_fallback_terms"] = fallback.sum(axis=1)
    return result


def freeze_expert(quantity, cutoff):
    history = quantity.loc[:, :cutoff]
    history = history.loc[history.gt(0).any(axis=1)]
    values = history.to_numpy(float)
    positive = values > 0
    first, counts = positive.argmax(axis=1), positive.sum(axis=1)
    mean = values.sum(axis=1) / counts
    cv_squared = (np.square(values).sum(axis=1) / counts - np.square(mean)) / np.square(mean)
    rare = (values.shape[1] - first) / counts >= ADI_CUTOFF
    variable = cv_squared >= CV2_CUTOFF
    classes = np.select([rare & variable, rare, variable], ["lumpy", "intermittent", "erratic"],
                        default="smooth")
    alphas = np.full(len(values), TSB_ALPHA)
    frequent = ~rare
    initial = values[np.arange(len(values)), first]
    levels = np.broadcast_to(initial[frequent, None], (frequent.sum(), len(ETS_ALPHA))).copy()
    sse = np.zeros_like(levels)
    for month, observations in enumerate(values[frequent].T):
        residual = np.where(month > first[frequent, None], observations[:, None] - levels, 0)
        sse += np.square(residual)
        levels += ETS_ALPHA * residual
    alphas[frequent] = ETS_ALPHA[sse.argmin(axis=1)]
    return pd.DataFrame({"demand_class": classes, "rare": rare, "alpha": alphas}, index=history.index)


def expert_predictions(quantity, keys, origin, fit):
    """Step-three level forecast. Only observed issues update level and probability."""
    keys = list(keys)
    history = quantity.loc[keys, :origin].to_numpy(float)
    settings = fit.reindex(keys)
    known = settings["alpha"].notna().to_numpy()
    rare = settings["rare"].eq(True).to_numpy()
    alpha = settings["alpha"].fillna(0).to_numpy()
    first = (history > 0).argmax(axis=1)
    sizes = history[np.arange(len(keys)), first].copy()
    probability = np.ones(len(keys))
    for month, observed in enumerate(history.T):
        active = month > first
        issued = observed > 0
        probability += TSB_BETA * np.where(active & rare, issued - probability, 0)
        sizes += alpha * np.where(active & (~rare | issued), observed - sizes, 0)
    return np.where(known, sizes * probability, history[:, -1]), settings["demand_class"].fillna("new")
