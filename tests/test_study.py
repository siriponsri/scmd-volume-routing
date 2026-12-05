import gzip
import hashlib
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from scmd_routing import downloads
from scmd_routing.downloads import read_config, validate_file
from scmd_routing.metrics import metric_rows, moving_block_indices, paired_inference
from scmd_routing.models import combine
from scmd_routing.routing import PRIMARY, add_controls, rank_controls
from scmd_routing.study import prepare_scoring
from scmd_routing.vintage import vintage_effects


def test_pooled_metrics_and_cost_mask():
    data = pd.DataFrame({"actual": [1.0, 3.0], "forecast": [2.0, 1.0], "origin_unit_cost": [2.0, np.nan]})
    result = metric_rows(data, ["forecast"])["forecast"]
    expected_rmsle = np.sqrt((np.log(3 / 2) ** 2 + np.log(2 / 4) ** 2) / 2)
    assert result["rmsle"] == pytest.approx(expected_rmsle)
    assert result["wape"] == pytest.approx(3 / 4)
    assert result["smape"] == pytest.approx((2 / 3 + 1) / 2)
    assert result["signed_bias"] == pytest.approx(-1 / 4)
    assert result["cost_weighted_wape"] == pytest.approx(1)
    assert result["cost_weighted_rows"] == 1
    data["origin_unit_cost"] = np.nan
    assert metric_rows(data, ["forecast"])["forecast"]["cost_weighted_wape"] is None


def test_routing_quota_and_tie_break_precede_positive_target_join():
    keys = [f"{i:02}|unit" for i in range(21)][::-1]
    rows = pd.DataFrame({
        "year_month": ["202401"] * len(keys), "product_unit_key": keys,
        "current_issue": [100] * len(keys), "trust_lightgbm": [9] * len(keys),
        "chronos_grouped": [30] * len(keys), "chronos_ungrouped": [45] * len(keys),
        "shifted_mean": [2] * len(keys),
    })
    ranked = rows.merge(rank_controls(rows, 500), validate="one_to_one")
    forecasts = add_controls(ranked, (0.0, [1.0, 0.0]), 500, smear_factor=2.0)
    assert set(forecasts.loc[forecasts["routed"], "product_unit_key"]) == {"00|unit", "01|unit"}
    values = forecasts.set_index("product_unit_key")
    assert values.loc["01|unit", PRIMARY] == 30
    assert values.loc["01|unit", "volume_routed_bias_corrected"] == 30
    assert values.loc["01|unit", "ungrouped_routed"] == 45
    assert values.loc["02|unit", "volume_routed_bias_corrected"] == pytest.approx(19)
    targets = pd.DataFrame({"year_month": ["202402"] * 2, "product_unit_key": ["01|unit", "02|unit"],
                            "quantity": [10, 20]})
    scored = prepare_scoring(forecasts, targets, {"target_start": "202402", "target_end": "202402"}, 1)
    assert scored.set_index("product_unit_key")["routed"].to_dict() == {"02|unit": False, "01|unit": True}


def test_combiner_log_scale_clips_before_inversion():
    result = combine(np.array([[3.0, 8.0], [0.0, 0.0]]), -np.log(2), [0.5, 0.5])
    np.testing.assert_allclose(result, [2.0, 0.0])


def test_paired_bootstrap_preserves_month_blocks_and_pooled_denominator():
    settings = {"draws": 16, "block_length": 3, "seed": 123, "newey_west_lag": 2}
    blocks = moving_block_indices(5, 16, 123)
    np.testing.assert_equal(np.diff(blocks[:, :3], axis=1), np.ones((16, 2)))
    np.testing.assert_equal(np.diff(blocks[:, 3:], axis=1), np.ones((16, 1)))
    assert blocks.min() >= 0 and blocks.max() < 5
    methods = [PRIMARY, "trust_lightgbm", "shifted_mean"]
    rows = pd.DataFrame({"target_month": ["202401", "202401", "202402", "202403"],
                         "product_unit_key": ["a", "b", "a", "a"], "actual": [2, 8, 20, 10],
                         PRIMARY: [2, 8, 20, 10], "trust_lightgbm": [4, 8, 20, 10],
                         "shifted_mean": [0, 0, 20, 10]})
    result = paired_inference(rows, methods, settings)
    assert result["wape"]["delta"] == pytest.approx(-10 / 40)
    assert result["wape"]["block_ci95"] == pytest.approx([-0.25, -0.25])
    assert result["wape"]["leave_one_month_out"]["202401"] == 0
    assert result["rmsle"]["delta"] == pytest.approx(-np.log(5 / 3) / 2)
    assert "trajectory_ci95" in result["rmsle"]
    assert "diebold_mariano" not in paired_inference(rows, methods, settings, include_supporting=False)["wape"]


def test_download_verifies_plain_and_gzip_and_rejects_changed_bytes(tmp_path, monkeypatch):
    payload = b"month,quantity\n202401,4\n"
    entry = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "url": "https://example.test/data"}
    for name in ["data.csv", "data.csv.gz"]:
        destination = tmp_path / name
        monkeypatch.setattr(downloads, "urlopen", lambda *args, **kwargs: BytesIO(payload))
        assert downloads.download_verified(destination, entry) == destination
        assert validate_file(destination, entry)
        if name.endswith(".gz"):
            destination.write_bytes(gzip.compress(payload)[:-3])
        else:
            destination.write_bytes(payload.replace(b"4\n", b"9\n"))
        assert not validate_file(destination, entry)
        monkeypatch.setattr(downloads, "urlopen", lambda *args, **kwargs: BytesIO(b"x" * len(payload)))
        with pytest.raises(ValueError, match="mismatch"):
            downloads.download_verified(destination, entry)
        assert not list(tmp_path.glob("*.part"))


def test_mixed_vintage_uses_common_keys_and_finalised_cost_weights():
    final = pd.DataFrame({
        "year_month": ["202401", "202401"], "product_unit_key": ["a|u", "b|u"],
        "actual": [2, 3], "origin_unit_cost": [2, 3],
        PRIMARY: [4, 3], "trust_lightgbm": [3, 3], "shifted_mean": [2, 3],
    })
    mixed = final.iloc[:1].assign(origin_unit_cost=9, volume_routed=2)
    result = vintage_effects(final, final, mixed, mixed)
    assert result["scored"] == {"final": 2, "mixed": 1, "common": 1, "lost": 1, "added": 0}
    assert result["paired"]["mixed"][PRIMARY]["cost_weighted_actual_quantity"] == 4
    with pytest.raises(ValueError, match="targets"):
        vintage_effects(final, final, mixed, mixed.assign(actual=8))


def test_release_configs_include_complete_pin_windows():
    protocol = read_config("protocol")
    files = read_config("scmd_files")
    assert len(files["finalised"]) == 84
    assert len(files["provisional"]) == 14
    assert protocol["routing_share_bps"] == 500
    assert len(protocol["one_month"]["methods"]) == len(protocol["three_month"]["methods"]) == 15



def test_forecast_origin_uses_exact_horizon_and_both_chronos_modes():
    from types import SimpleNamespace

    from scmd_routing.study import forecast_origin

    class ForecastStub:
        def predict_quantiles(self, inputs, *, prediction_length, **settings):
            assert prediction_length == 3
            assert settings == {
                "quantile_levels": [0.5], "context_length": 48,
                "batch_size": 96, "cross_learning": False,
            }
            return [
                SimpleNamespace(numpy=lambda group=group: np.tile(
                    np.array([[[10], [20], [30]]]), (len(group["target"]), 1, 1)
                ))
                for group in inputs
            ], None

    origin = "202404"
    key = "vmp|u"
    months = ["202401", "202402", "202403", origin]
    quantity = pd.DataFrame([[2, 4, 6, 8]], index=[key], columns=months)
    current = pd.DataFrame({
        "year_month": [origin], "product_unit_key": [key], "quantity": [8],
        "cost": [24], "roll3_quantity_mean": [4],
    })
    trust = {month: pd.DataFrame({
        "ODS_CODE": ["a"], "VMP_SNOMED_CODE": ["vmp"],
        "UNIT_OF_MEASURE_IDENTIFIER": ["u"], "quantity": [quantity.loc[key, month]],
    }) for month in months}
    rows, timing = forecast_origin(
        ForecastStub(), 3, origin, current, quantity, trust,
        {"trust_lightgbm": [15]}, 500, 96,
        lags={"shifted_mean": [3, 2, 1], "recent_mean": [2, 1, 0], "seasonal_naive": [9]},
    )
    row = rows.iloc[0]
    assert row["chronos_grouped"] == row["chronos_ungrouped"] == 30
    assert row["shifted_mean"] == 4 and row["recent_mean"] == 6
    assert row["seasonal_naive"] == 8 and row["seasonal_naive_fallback_terms"] == 1
    assert row["origin_unit_cost"] == 3 and row["routed"]
    assert timing["chronos_grouped_fallbacks"] == timing["chronos_ungrouped_fallbacks"] == 0
