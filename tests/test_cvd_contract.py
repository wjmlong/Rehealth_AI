"""Release contracts shared by data ingestion, scoring and the standalone edge SDK."""
import ast
import json
from importlib.resources import files
from pathlib import Path

import pytest

from bodyup_cloud import cvd
from bodyup_cloud.data_sources import STANDARD_FEATURES
from bodyup_cloud.engine.intervention_attributor import InterventionAttributor
from bodyup_cloud.engine.risk_scorer import CVDRiskScorer

ROOT = Path(__file__).resolve().parents[1]


def test_v2_artifact_training_and_sdk_share_the_deployed_schema():
    schema = json.loads(files("bodyup_cloud.config").joinpath("cvd_features.json").read_text(encoding="utf-8"))
    edge_copy = ROOT / "bodyup_edge_sdk/config/cvd_features.json"
    assert json.loads(edge_copy.read_text(encoding="utf-8")) == schema

    # The original V2 training script is independently runnable and trains on import.
    script = ast.parse((ROOT / "train/train_v2_final.py").read_text(encoding="utf-8-sig"))
    columns = {
        name.id: ast.literal_eval(node.value)
        for node in script.body if isinstance(node, ast.Assign)
        for name in node.targets if isinstance(name, ast.Name)
        and name.id in {"FEATURE_COLS", "CAT_FEATURE_NAMES"}
    }
    assert columns["FEATURE_COLS"] == STANDARD_FEATURES == CVDRiskScorer.FEATURE_COLS
    assert columns["CAT_FEATURE_NAMES"] == CVDRiskScorer.CAT_FEATURES


def test_model_input_order_casts_and_missing_keys():
    features = dict.fromkeys(reversed(cvd.FEATURES), 1.5)
    frame = InterventionAttributor(None)._prepare_row({**features, "ignored": 9})
    assert list(frame) == CVDRiskScorer.FEATURE_COLS
    assert all(frame[key].dtype.kind == "i" and frame[key][0] == 1 for key in cvd.CATEGORICAL)
    assert all(frame[key][0] == 1.5 for key in cvd.CONTINUOUS)
    del features["age"]
    with pytest.raises(KeyError, match="age"):
        InterventionAttributor(None)._prepare_row(features)


@pytest.mark.parametrize(("score", "level"), [(0, "low"), (0.3, "moderate"), (0.5, "high"), (0.7, "very_high")])
def test_risk_band_boundaries(score, level):
    assert CVDRiskScorer._grade(score) == InterventionAttributor._grade(score) == level
