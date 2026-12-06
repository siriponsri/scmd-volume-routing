import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scmd_routing.horizon import reproduction
from scmd_routing.horizon.calendar import ARMS, MEDIAN, SETTINGS, Issue, maturity_cutoff, month, schedule
from scmd_routing.horizon.calibration import (
    Calibration, annual_probability, apply_isotonic, calibrate_intervals, conformal_quantile, fit_isotonic,
)
from scmd_routing.horizon.forecast import Forecast, cohort
from scmd_routing.horizon.scoring import brier_loss, cost_table, interval_scores, relative_margin


def test_frozen_calendar_and_maturity():
    rows = schedule(SETTINGS["windows"])
    assert len(rows) == 260
    early = next(row for row in rows if row.window == "A" and row.horizon == 1)
    assert (early.origin, early.decision, early.end) == tuple(map(month, ("2024-01", "2024-03", "2024-02")))
    assert early.lead_status == "elapsed"
    assert maturity_cutoff(month("2023-12")) == month("2023-10")
    assert maturity_cutoff(month("2024-03")) == month("2024-01")
    assert maturity_cutoff(month("2026-04")) == month("2024-01")
    annual = next(row for row in rows if row.window == "A" and row.horizon is None)
    assert annual.start == annual.decision + 1
    assert annual.end == annual.start + 11 == month("2024-02")


def test_eligibility_preserves_recorded_exits():
    history = pd.DataFrame(np.zeros((4, 13)), index=["continuing", "exited", "late_entry", "inactive"])
    history.loc["continuing", [1, 12]] = [10, 15]
    history.loc["exited", [1, 11]] = [10, 15]
    history.loc["late_entry", 2] = 10
    history.loc["inactive", 0] = 10
    panel = cohort(history, pd.Series({"continuing": 2}), 500)
    assert list(panel.keys) == ["continuing", "exited"]
    np.testing.assert_array_equal(panel.baseline, [25, 25])
    np.testing.assert_array_equal(panel.top, [True, False])


def test_conformal_rank_and_nested_intervals():
    scores = [5, 2, -1, 4, 3]
    assert conformal_quantile(scores, 3, 80) == 5
    assert np.isnan(conformal_quantile(scores, 2, 80))
    assert np.isnan(conformal_quantile(scores, 3, 95))
    raw = np.array([[0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]])
    adjusted = calibrate_intervals(raw, np.array([1.0]), {50: 1, 80: -4, 95: 1})
    np.testing.assert_allclose(adjusted[0], [0, 3, 3, 5, 7, 7, 7, 11])
    assert adjusted[0, MEDIAN] == raw[0, MEDIAN]


def test_calibration_excludes_immature_and_evaluation_labels():
    keys = pd.Index(["p"])
    population = cohort(pd.DataFrame(np.full((1, 18), 5.0), index=keys), pd.Series({"p": 1}), 500)
    rows = []
    for offset, target in enumerate(pd.period_range("2023-09", "2024-01", freq="M")):
        issue = Issue("development", target - 3, target, target, 3)
        forecast = Forecast(issue, population, {"chronos": np.full((1, 8), 5.0)})
        rows.append((forecast, np.array([5.0 if offset < 4 else 55.0])))
    calibration = Calibration(rows)
    assert calibration.adjustments(3, "chronos", maturity_cutoff(month("2024-02")))[80] == 0
    assert calibration.adjustments(3, "chronos", maturity_cutoff(month("2024-03")))[80] == 10
    assert np.isnan(calibration.adjustments(1, "chronos", maturity_cutoff(month("2024-03")))[80])
    with pytest.raises(ValueError, match="development outcomes only"):
        forecast = Forecast(Issue("A", month("2023-11"), month("2024-02"), month("2024-02"), 3),
                            population, {"chronos": np.full((1, 8), 5.0)})
        Calibration(rows + [(forecast, np.array([1000.0]))])


def test_interval_scores_boundary_width_and_miss_penalty():
    observed = np.array([3.0, 2.0, 7.0])
    low, high, scale = (np.repeat(value, len(observed)) for value in (3.0, 5.0, 2.0))
    coverage, width, score = interval_scores(observed, low, high, scale, 80)
    np.testing.assert_allclose(coverage, [1, 0, 0])
    np.testing.assert_allclose(width, [1, 1, 1])
    np.testing.assert_allclose(score, [1, 6, 11])
    assert relative_margin(99, 100)[1]
    assert not relative_margin(99.01, 100)[1]
    assert relative_margin(0, 0) == (None, False)


def test_brier_and_inclusive_whole_year_error_tail():
    p = annual_probability(np.array([-0.2, 0.0, 0.0, 0.3]), np.array([8.0, 6.0]), np.array([10.0, 10.0]))
    np.testing.assert_allclose(p, [0.75, 0.25])
    np.testing.assert_allclose(brier_loss(p, np.array([True, True])), [0.0625, 0.5625])


def test_isotonic_ties_pooling_and_clipped_interpolation():
    knots = fit_isotonic(np.array([0.1, 0.1, 0.3, 0.8]), np.array([True, False, False, True]))
    np.testing.assert_allclose(knots[1], [1 / 3, 1 / 3, 1])
    np.testing.assert_allclose(apply_isotonic(np.array([0, 0.3, 0.55, 1]), knots), [1 / 3, 1 / 3, 2 / 3, 1])


def test_asymmetric_cost_matches_arms_and_masks_unpriced_rows():
    data = np.array([10.0, 10.0, 10.0, 10.0])
    prices = np.array([2.0, np.nan, 4.0, 0.0])
    estimates = {"under": np.array([8.0, 8.0, 8.0, 8.0]), "over": np.array([12.0, 12.0, np.nan, 12.0])}
    cost = cost_table(data, prices, estimates, 0.8)
    np.testing.assert_allclose(cost["under"][0], [1.6] * 3)
    np.testing.assert_allclose(cost["under"][1], [3.2])
    np.testing.assert_allclose(cost["over"][0], [0.4] * 3)
    np.testing.assert_allclose(cost["over"][1], [0.8])


class FixturePrediction:
    def __init__(self, values):
        self.values = values

    def numpy(self):
        return self.values


class FixturePipeline:
    def predict_quantiles(self, targets, *, prediction_length, quantile_levels, **kwargs):
        forecasts = []
        offsets = 2 * (np.array(quantile_levels) - 0.5)
        for item in targets:
            target = np.atleast_2d(item["target"])
            forecast = np.broadcast_to(target[:, -1, None, None] + offsets,
                                       (len(target), prediction_length, len(quantile_levels)))
            forecasts.append(FixturePrediction(forecast))
        return forecasts, None


def test_offline_replay_writes_only_aggregate_tables(tmp_path, monkeypatch):
    labels = pd.period_range("2019-04", "2026-03", freq="M").strftime("%Y%m")
    products = pd.DataFrame(
        [(label, f"fixture{i}|unit", 10 + i + position % 12, 30.0)
         for position, label in enumerate(labels) for i in range(4)],
        columns=["year_month", "product_unit_key", "quantity", "cost"],
    )

    class FixtureBridge:
        def __init__(self, *args):
            pass

        def issue(self, pipeline, history, population, issues):
            estimates, _ = pipeline.predict_quantiles(
                [{"target": population.context}], prediction_length=1,
                quantile_levels=SETTINGS["issued_quantiles"],
            )
            return {issue.horizon: (estimates[0].numpy()[:, 0], population.context[:, -1] * 0.98)
                    for issue in issues}

    monkeypatch.setattr(reproduction, "asset", lambda *args: tmp_path)
    monkeypatch.setattr(reproduction, "khan_module", lambda *args: object())
    monkeypatch.setattr(reproduction, "load_model", lambda *args: FixturePipeline())
    monkeypatch.setattr(reproduction, "load_benchmark_panel", lambda *args: (products, None, None))
    monkeypatch.setattr(reproduction, "ShortBridge", FixtureBridge)
    # The real runner sets these before loading the model. Restore their fixture values.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "")
    report = reproduction.run(tmp_path, "both", progress=False)
    assert set(report["windows"]) == {"A", "B"}
    assert report["annual_isotonic_training"] == {"pairs_per_arm": 64, "dates_per_arm": 16}
    for window, tables in report["windows"].items():
        assert {row["arm"] for row in tables["cost"] if row["horizon_from_observation"] == 3} == {
            *ARMS, "grouped", "routed",
        }
        long = [row for row in tables["point"] if row["horizon_from_observation"] == 36]
        assert long[0]["pairs"] == (48 if window == "A" else 56)
        assert long[0]["horizon_from_decision"] == 34
        assert len(tables["annual"]) == 9
    reproduction.write_tables(tmp_path, report)
    payload = (tmp_path / "study.json").read_text(encoding="utf-8")
    assert "fixture0|unit" not in payload
    assert json.loads(payload) == report
    with (tmp_path / "cost.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 168


def test_archived_tables_match_summary_and_csv():
    directory = Path(__file__).resolve().parents[1] / "results" / "horizon"
    report = json.loads((directory / "study.json").read_bytes())
    summary = report["summary"]["both_windows"]
    assert summary["point_vs_all_controls"]["through"]["horizon_from_observation"] == 18
    assert summary["point_vs_two_naive"]["through"]["horizon_from_observation"] == 30
    assert summary["useful_fan"]["through"]["horizon_from_decision"] == 4
    for name in reproduction.TABLES:
        with (directory / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        expected = [
            {"window": window, **{key: str(value) if value is not None else "" for key, value in row.items()
                                  if key != "reliability"}}
            for window, tables in report["windows"].items() for row in tables[name]
        ]
        assert rows == expected
