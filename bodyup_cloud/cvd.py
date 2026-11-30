"""Input and risk-band contract for the CVD-16 model."""
import json
from importlib.resources import files

import pandas as pd

_schema = json.loads(files("bodyup_cloud.config").joinpath("cvd_features.json").read_text(encoding="utf-8"))
FEATURES = tuple(_schema["feature_cols"])
CATEGORICAL = tuple(_schema["cat_features"])
CONTINUOUS = tuple(_schema["continuous_features"])
VALID_RANGES = {name: tuple(bounds) for name, bounds in _schema["valid_ranges"].items()}


def model_row(features, columns, categorical) -> pd.DataFrame:
    """Select inputs in artifact order and cast categorical values before inference."""
    row = {key: features[key] for key in columns}
    frame = pd.DataFrame([row], columns=columns)
    for key in categorical:
        frame[key] = frame[key].astype(int)
    return frame


def risk_level(score: float) -> str:
    if score < 0.3:
        return "low"
    if score < 0.5:
        return "moderate"
    if score < 0.7:
        return "high"
    return "very_high"
