"""Observation, decision and label dates for the longer-horizon study."""

from dataclasses import dataclass

import pandas as pd

from ..downloads import read_config

SETTINGS = read_config("horizon")
ARMS = ("chronos", "ets", "naive", "seasonal_naive")
BRIDGE = ("grouped", "routed")
QUANTILES = tuple(SETTINGS["issued_quantiles"])
MEDIAN = QUANTILES.index(0.5)
# Indices in the issued quantile vector, ordered from the inner interval out.
INTERVALS = {
    level: (QUANTILES.index(round((100 - level) / 200, 3)),
            QUANTILES.index(round((100 + level) / 200, 3)))
    for level in SETTINGS["interval_levels"]
}


def month(value):
    return pd.Period(value, freq="M")


def maturity_cutoff(decision):
    return min(month(SETTINGS["development_target_end"]),
               decision - SETTINGS["label_maturity_lag"])


@dataclass(frozen=True)
class Issue:
    window: str
    origin: pd.Period
    start: pd.Period
    end: pd.Period
    horizon: int | None

    @property
    def decision(self):
        return self.origin + SETTINGS["observation_lag"]

    @property
    def lead_status(self):
        if self.start > self.decision:
            return "future"
        return "underway" if self.start == self.decision else "elapsed"


def schedule(windows):
    """Assign each monthly outcome or complete annual outcome by its end month."""
    first = month(SETTINGS["first_origin"])
    rows = []
    for window, (low, high) in windows.items():
        horizons = SETTINGS["interval_horizons"] if window == "development" else SETTINGS["point_horizons"]
        for end in pd.period_range(low, high, freq="M"):
            for h in horizons:
                if end - h >= first:
                    rows.append(Issue(window, end - h, end, end, h))
            start = end - (SETTINGS["annual_months"] - 1)
            origin = start - (SETTINGS["observation_lag"] + 1)
            if origin >= first:
                rows.append(Issue(window, origin, start, end, None))
    return sorted(rows, key=lambda row: (row.origin, row.horizon or 0))


def development_schedule():
    return schedule({"development": (month(SETTINGS["first_origin"]) + 1,
                                     SETTINGS["development_target_end"])})


def horizon_columns(h):
    lead = h - SETTINGS["observation_lag"]
    return {"horizon_from_observation": h, "horizon_from_decision": lead,
            "lead_status": "future" if lead > 0 else "underway" if lead == 0 else "elapsed"}
