"""Run the longer-horizon replay and export aggregate tables."""

import csv
from itertools import groupby
import json
import os

import numpy as np
import pandas as pd

from ..benchmark import khan_module, load_benchmark_panel
from ..cli import save_report
from ..downloads import asset, read_config
from ..study import load_model
from .calendar import SETTINGS, development_schedule, horizon_columns, schedule
from .calibration import Calibration
from .forecast import KEY, Route, ShortBridge, issue_forecasts
from .scoring import score_window

TABLES = ("point", "monthly", "matched_80", "annual", "cost")


def attach_outcomes(forecasts, outcomes):
    for forecast in forecasts:
        issue = forecast.issue
        months = [outcomes[value.strftime("%Y%m")] for value in pd.period_range(issue.start, issue.end, freq="M")]
        target = months[0] if len(months) == 1 else pd.concat(months, axis=1).sum(axis=1)
        yield forecast, target.reindex(forecast.population.keys, fill_value=0).to_numpy(dtype=float)


def successive(criteria, column, grid):
    passing = sorted(row["horizon_from_observation"] for row in criteria if row.get(column))
    through = None
    for h in grid:
        if h not in passing:
            break
        through = h
    return {"through": horizon_columns(through) if through is not None else None,
            "isolated_later_passes": [horizon_columns(h) for h in passing if through is None or h > through]}


def summarize(windows):
    definitions = {
        "calibration": ("calibration_pass", SETTINGS["interval_horizons"]),
        "useful_fan": ("useful_fan_pass", SETTINGS["interval_horizons"]),
        "coverage_eligible_fan": ("coverage_eligible_fan_pass", SETTINGS["interval_horizons"]),
        "point_vs_two_naive": ("point_vs_two_naive", SETTINGS["point_horizons"]),
        "point_vs_all_controls": ("point_vs_all_controls", SETTINGS["point_horizons"]),
    }
    results = {name: {label: successive(rows["criteria"], field, grid)
                     for label, (field, grid) in definitions.items()}
               for name, rows in windows.items()}
    if set(windows) == set(SETTINGS["windows"]):
        results["both_windows"] = {}
        for label, (field, grid) in definitions.items():
            passing = [{row["horizon_from_observation"] for row in rows["criteria"] if row.get(field)}
                       for rows in windows.values()]
            common = [{"horizon_from_observation": h, field: True} for h in set.intersection(*passing)]
            results["both_windows"][label] = successive(common, field, grid)
    return results


def run(root, window, *, progress=True):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    config = read_config("protocol")
    config["model"]["threads"] = SETTINGS["chronos"]["threads"]
    chosen = SETTINGS["windows"] if window == "both" else {window: SETTINGS["windows"][window]}
    end = max(high for _, high in chosen.values()).replace("-", "")
    author = khan_module(asset(root, config, "khan_notebook"), config["source_files"]["khan_notebook"]["sha256"])
    pipeline = load_model(root, config)
    product, _, raw = load_benchmark_panel(author, root, end)
    if not np.isfinite(product[["quantity", "cost"]].to_numpy()).all() or product["quantity"].le(0).any():
        raise ValueError("The verified monthly input produced an invalid national aggregate")
    quantities = product.pivot(index=KEY, columns="year_month", values="quantity").fillna(0).sort_index()
    prices = (product.assign(price=product["cost"] / product["quantity"])
              .pivot(index=KEY, columns="year_month", values="price"))
    bridge = ShortBridge(author, raw, product)
    share = config["routing_share_bps"]
    development = issue_forecasts(pipeline, quantities, prices, development_schedule(), share, bridge,
                                  progress=progress)
    outcomes = {label: rows.set_index(KEY)["quantity"] for label, rows in product.groupby("year_month", sort=False)}
    labelled = list(attach_outcomes(development, outcomes))
    route = Route(labelled)
    route.add(development)
    calibration = Calibration(labelled)
    knots, training = calibration.isotonic()
    del development, labelled

    evaluation = issue_forecasts(pipeline, quantities, prices, schedule(chosen), share, bridge, progress=progress)
    route.add(evaluation)
    evaluation.sort(key=lambda forecast: forecast.issue.window)
    windows = {name: score_window(attach_outcomes(rows, outcomes), calibration, knots)
               for name, rows in groupby(evaluation, key=lambda forecast: forecast.issue.window)}
    return {"source": "recomputed", "vintage": "revised_finalised", "target_windows": chosen,
            "model_revision": config["model"]["revision"], "annual_isotonic_training": training,
            "summary": summarize(windows), "windows": windows}


def write_tables(destination, report):
    destination.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        rows = [
            {"window": window, **{key: value for key, value in row.items() if key != "reliability"}}
            for window, results in report["windows"].items() for row in results[table]
        ]
        if rows:
            with (destination / f"{table}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    save_report(destination / "study.json", report)


def print_report(directory):
    report = json.loads((directory / "study.json").read_bytes())
    print(f"Longer-horizon study ({report['source']})")
    print("Reach on the tested grid in months, from latest observation / decision")
    for window, outcomes in report["summary"].items():
        print(window.replace("_", " "))
        for name, summary in outcomes.items():
            h = summary["through"]
            value = "unavailable" if h is None else f"{h['horizon_from_observation']} / {h['horizon_from_decision']}"
            print(f"  {name.replace('_', ' '):<24} {value}")
    print("\nAnnual Brier loss (lower is better)")
    for window, results in report["windows"].items():
        for row in results["annual"]:
            print(f"  {window}  {row['arm']:<23} {row['variant']:<9} {row['brier']:.6f}")
