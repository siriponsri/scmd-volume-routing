"""Reproduce the public SCMD and Chile reference benchmarks."""

import ast
from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .downloads import asset, raw_csv_path, scmd_inputs, sha256
from .panel import HISTORY_START, PAIR_KEY, month_range

CHILE_ROOT = "healthcare-4503243_ZENODO_AUDITED_UPDATE/"
SCMD_EXPECTED = {
    "raw_rows": 22_671_698, "positive_rows": 21_440_332, "months": 72,
    "product_months": 522_813, "product_unit_keys": 10_841, "labeled_next_month": 488_924,
    "max_monthly_trusts": 216, "max_monthly_vmps": 8_875, "scored_rows": 98_873,
}
SCMD_GATE = {"trust_lightgbm": ("RMSLE", 0.4832), "history_lightgbm": ("RMSLE", 0.4990),
             "current_issue": ("RMSLE", 0.5599), "shifted_mean": ("WAPE", 0.1082)}
CHILE_POLICIES = {
    "Unconstrained economic (diagnostic)": (None, None),
    "Service-constrained 95/95": (0.95, 0.95),
    "Service-constrained 99/99": (0.99, 0.99),
}
CHILE_EXPECTED = {
    "Mean": (3500.5, 1.193), "Previous": (4313.1, 1.081), "SeasonalNaive": (2285.2, 1.117),
    **dict.fromkeys(CHILE_POLICIES, (2782.0, 0.890)),
}


def load_source(name, source, path):
    """Execute the previously inspected, digest-validated author module."""
    if not sys.flags.isolated:
        raise RuntimeError("Run the reference code with python -I")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def khan_module(notebook, expected_digest):
    if sha256(notebook) != expected_digest:
        raise ValueError("Khan notebook failed the registered SHA-256 check")
    source = json.loads(notebook.read_bytes())["cells"][2]["source"]
    tree = ast.parse("".join(source))
    (assignment,) = [node for node in tree.body if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == "PIPELINE_TEXT"]
    return load_source("_khan_benchmark", ast.literal_eval(assignment.value), notebook)


def score_scmd_reference(author, panel):
    train = panel.loc[panel["year_month"].lt("202401")]
    test = panel.loc[panel["year_month"].between("202401", "202502")]
    expected_origins = pd.period_range("2024-01", "2025-02", freq="M").strftime("%Y%m")
    if (set(test["year_month"]) != set(expected_origins)
            or test.duplicated(["year_month", "product_unit_key"]).any()
            or not (test["quantity"].gt(0) & test["target_next_quantity"].gt(0)
                    & (test["target_next_month_index"] - test["month_index"]).eq(1)).all()):
        raise ValueError("Unexpected SCMD reference calendar, pair or eligibility")
    predictions = {
        "current_issue": test["quantity"].to_numpy(float),
        "shifted_mean": test["roll3_quantity_mean"].to_numpy(float),
    }
    for name, features, estimators in (
        ("history_lightgbm", author.HISTORY_FEATURES, 70),
        ("trust_lightgbm", author.FULL_FEATURES, 90),
    ):
        print(f"Fitting SCMD reference {name}", flush=True)
        _, predictions[name] = author.fit_lgbm(train, test, features, estimators)
    return test, {
        name: {"rows": len(test), **author.metrics(test["target_next_quantity"], predicted)}
        for name, predicted in predictions.items()
    }


def scmd_gate(metrics, scored_count):
    differences = {
        name: metrics[name][metric] - expected for name, (metric, expected) in SCMD_GATE.items()
    }
    passed = 98_379 <= scored_count <= 99_367 and all(
        abs(value) <= 0.005 for value in differences.values()
    )
    return {"status": "PASS" if passed else "FAIL", "metric_differences": differences}


def chile_policy_rows(author, monthly, inputs):
    if len(monthly) != 624 or monthly["Medication"].nunique() != 13:
        raise ValueError("Unexpected Chile series or observation count")
    hold = float(inputs["h"].iloc[0]) / 12.0
    for medicine, records in monthly.groupby("Medication", sort=True):
        series = records.sort_values("MonthIndex")
        if series["MonthIndex"].tolist() != list(range(1, 49)):
            raise ValueError(f"Unexpected Chile calendar for {medicine}")
        demand = series["Demand"].to_numpy(float)
        (cost,) = tuple(inputs.loc[inputs["Medication"].eq(medicine)].itertuples())
        for index in range(36, 48):
            train, actual = demand[:index], demand[index]
            fits = author.fit_all(train)
            valid = {name: fit for name, fit in fits.items()
                     if fit is not None and np.isfinite(fit.aic)}
            marginal = min(valid, key=lambda name: valid[name].aic)
            temporal, _ = author.select_temporal_scenario_model(train, marginal)
            selected = valid[marginal] if temporal is None else temporal
            code = marginal if temporal is None else temporal.model
            scale = author.mase_scale(train)
            cost_params = (cost.unit_price, cost.o, hold, cost.s_factor)
            forecasts = {
                "Mean": max(0, int(round(np.mean(train)))),
                "Previous": max(0, int(round(train[-1]))),
                "SeasonalNaive": max(0, int(round(train[-12]))),
            }
            for policy, value in forecasts.items():
                absolute_error = abs(value - actual)
                yield {"PolicyGroup": policy, **author.target_cost(value, actual, *cost_params),
                       "ForecastMAE": absolute_error, "MASE": absolute_error / scale}
            absolute_error = abs(selected.mean() - actual)
            seed = author._stable_seed(medicine, index + 1, code, "rolling-saa")
            for policy, (alpha, beta) in CHILE_POLICIES.items():
                quantity, _ = author.two_stage_saa_target(
                    selected, *cost_params, scenario_count=author.EMPIRICAL_SAA_SCENARIOS,
                    seed=seed, alpha_min=alpha, beta_min=beta,
                )
                yield {"PolicyGroup": policy, **author.target_cost(quantity, actual, *cost_params),
                       "ForecastMAE": absolute_error, "MASE": absolute_error / scale}


def reproduce_chile(archive, expected_digest):
    if sha256(archive) != expected_digest:
        raise ValueError("Rojas archive failed the registered SHA-256 check")
    with ZipFile(archive) as zip_file:
        code = zip_file.read(CHILE_ROOT + "code/01_revision_analysis.py")
        demand = zip_file.read(CHILE_ROOT + "data/source_zenodo/monthly_demand_long.csv")
        inputs = zip_file.read(CHILE_ROOT + "data/source_zenodo/empirical_inputs.csv")
        published = zip_file.read(CHILE_ROOT + "data/revised/rolling_summary.csv")
    author = load_source("_rojas_benchmark", code, archive.parent / CHILE_ROOT / "code/01_revision_analysis.py")
    data = pd.read_csv(BytesIO(demand))
    parameters = pd.read_csv(BytesIO(inputs))
    # The released module defines output paths and creates them at import time.
    detail = pd.DataFrame(chile_policy_rows(author, data, parameters))
    summary = detail.groupby("PolicyGroup").agg(
        Evaluations=("Cost", "size"), MeanCostCLP=("Cost", "mean"), SDCostCLP=("Cost", "std"),
        MedianCostCLP=("Cost", "median"), TotalShortage=("Shortage", "sum"),
        TotalOverstock=("Overstock", "sum"), MeanFillRate=("FillRate", "mean"),
        CycleService=("CycleService", "mean"), MAE=("ForecastMAE", "mean"), MASE=("MASE", "mean"),
    )
    references = pd.read_csv(BytesIO(published)).set_index("PolicyGroup").reindex(summary.index)
    passed = len(summary) == len(CHILE_EXPECTED) and all(
        row["Evaluations"] == 156 and (round(row["MAE"], 1), round(row["MASE"], 3))
        == CHILE_EXPECTED[policy] for policy, row in summary.iterrows()
    )
    detail = summary.to_dict(orient="index")
    return {"status": "PASS" if passed else "FAIL", "series": 13, "observations": len(data),
            "reproduced": detail, "archived": references.to_dict(orient="index"),
            "archive_member_sha256": {"analysis": hashlib.sha256(code).hexdigest(),
                                      "demand": hashlib.sha256(demand).hexdigest(),
                                      "inputs": hashlib.sha256(inputs).hexdigest()},
            "max_absolute_archive_difference": (summary - references).abs().max().to_dict()}

@dataclass(frozen=True)
class PackedMonthlyFiles:
    raw: object

    def __truediv__(self, filename):
        return raw_csv_path(self.raw, filename)


def aggregate(author, raw, staging, start, end):
    """Run the published positive-issue aggregation on verified local files."""
    paths = author.RunPaths.create(Path(staging))
    return author.process_raw_files(replace(paths, raw=PackedMonthlyFiles(raw)), start, end)


def load_benchmark_panel(author, root, end):
    raw = scmd_inputs(root, "finalised", end)
    with TemporaryDirectory(prefix="aggregate-", dir=root) as staging:
        product, _, profile = aggregate(author, raw, staging, HISTORY_START, end)
    if sorted(product["year_month"].unique()) != month_range(HISTORY_START, end) or product.duplicated(PAIR_KEY).any():
        raise ValueError("Incomplete finalised panel or duplicate keys")
    return product, profile, raw


def reproduce_scmd(root, config):
    source = config["source_files"]["khan_notebook"]
    author = khan_module(asset(root, config, "khan_notebook"), source["sha256"])
    product, profile, _ = load_benchmark_panel(author, root, "202503")
    panel, audit = author.build_leakage_free_panel(product)
    if not audit["result"].astype(bool).all():
        raise ValueError("Published temporal leakage audit failed")
    test, metrics = score_scmd_reference(author, panel)
    counts = {
        "raw_rows": int(profile["raw_rows"].sum()),
        "positive_rows": int(profile["positive_rows"].sum()),
        "months": int(profile["year_month"].nunique()),
        "product_months": len(product),
        "product_unit_keys": int(product["product_unit_key"].nunique()),
        "labeled_next_month": len(panel),
        "max_monthly_trusts": int(profile["unique_trusts"].max()),
        "max_monthly_vmps": int(profile["unique_vmp_products"].max()),
        "scored_rows": len(test),
    }
    gate = scmd_gate(metrics, len(test))
    if gate["status"] == "PASS":
        normalized = {name: {metric.lower(): value for metric, value in row.items()}
                      for name, row in metrics.items()}
        validate_published_reference(normalized, config["benchmark_reference"], len(test))
    return {"counts": counts, "expected_counts": SCMD_EXPECTED, "metrics": metrics, "gate": gate}


def validate_published_reference(pooled, expected, row_count):
    if row_count != expected["rows"]:
        raise ValueError("Published SCMD scored rows differ from the reproduced reference")
    for method, metrics in expected["metrics"].items():
        for metric, value in metrics.items():
            if not np.isclose(pooled[method][metric], value, rtol=0, atol=1e-10):
                raise ValueError(f"Published SCMD reference parity failed for {method}/{metric}")
