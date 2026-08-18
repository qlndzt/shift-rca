"""Model interfaces for deterministic and learned selector scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import pandas as pd


DEFAULT_SELECTOR_FEATURE_COLUMNS = (
    "persistence_ratio",
    "earlyness",
    "abs_rel_change_score",
    "robust_zscore_score",
    "variance_shift_score",
    "slope_shift_score",
)

DEFAULT_SELECTOR_FEATURE_WEIGHTS = {
    "persistence_ratio": 2.3,
    "earlyness": 1.0,
    "abs_rel_change_score": 1.0,
    "robust_zscore_score": 0.8,
    "variance_shift_score": 0.45,
    "slope_shift_score": 0.45,
}

LOG_SPECIFICITY_FEATURE_WEIGHTS = {
    "persistence_ratio": 2.15,
    "earlyness": 0.95,
    "log_abs_rel_change_score": 0.55,
    "log_robust_zscore_score": 1.45,
    "variance_shift_score": 0.55,
    "slope_shift_score": 0.18,
}

VARIANT_SELECTOR_FEATURE_WEIGHTS = {
    "baseline": DEFAULT_SELECTOR_FEATURE_WEIGHTS,
    "intra_service": DEFAULT_SELECTOR_FEATURE_WEIGHTS,
    "family_balance": DEFAULT_SELECTOR_FEATURE_WEIGHTS,
    "hybrid": DEFAULT_SELECTOR_FEATURE_WEIGHTS,
    "log_specificity": LOG_SPECIFICITY_FEATURE_WEIGHTS,
    "log_specificity_family": LOG_SPECIFICITY_FEATURE_WEIGHTS,
}


def prepare_feature_frame(
    feature_frame: pd.DataFrame,
    feature_columns: tuple[str, ...] = DEFAULT_SELECTOR_FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Prepare a numeric feature matrix as a dataframe."""
    prepared = feature_frame.copy()
    for column in feature_columns:
        if column not in prepared.columns:
            prepared[column] = 0.0
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce").fillna(0.0)
    return prepared


@dataclass
class WeightedSumSelectorModel:
    """Simple deterministic scoring model used by the selector MVP."""

    feature_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SELECTOR_FEATURE_WEIGHTS)
    )
    bias: float = 0.0

    def score_frame(self, feature_frame: pd.DataFrame) -> pd.Series:
        """Score each metric item using a weighted sum of normalized features."""
        prepared = prepare_feature_frame(feature_frame, tuple(self.feature_weights))
        scores = pd.Series(self.bias, index=prepared.index, dtype=float)
        for column, weight in self.feature_weights.items():
            scores = scores + (prepared[column] * float(weight))
        return scores


def build_selector_model(variant: str | None = None) -> WeightedSumSelectorModel:
    """Construct the deterministic selector model for a named scoring variant."""
    variant_name = (variant or "baseline").strip().lower()
    feature_weights = VARIANT_SELECTOR_FEATURE_WEIGHTS.get(
        variant_name,
        DEFAULT_SELECTOR_FEATURE_WEIGHTS,
    )
    return WeightedSumSelectorModel(feature_weights=dict(feature_weights))


@dataclass
class LinearSelectorModel:
    """Linear model wrapper for future weakly supervised training."""

    feature_columns: tuple[str, ...] = DEFAULT_SELECTOR_FEATURE_COLUMNS
    coefficients: dict[str, float] = field(default_factory=dict)
    intercept: float = 0.0

    def score_frame(self, feature_frame: pd.DataFrame) -> pd.Series:
        """Score each row using learned linear coefficients."""
        prepared = prepare_feature_frame(feature_frame, self.feature_columns)
        scores = pd.Series(self.intercept, index=prepared.index, dtype=float)
        for column in self.feature_columns:
            scores = scores + (prepared[column] * float(self.coefficients.get(column, 0.0)))
        return scores

    def to_dict(self) -> dict:
        """Serialize the learned linear model to a plain dictionary."""
        return {
            "model_type": "linear_selector",
            "feature_columns": list(self.feature_columns),
            "coefficients": {str(key): float(value) for key, value in self.coefficients.items()},
            "intercept": float(self.intercept),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LinearSelectorModel":
        """Deserialize a linear selector model from a dictionary payload."""
        return cls(
            feature_columns=tuple(payload.get("feature_columns") or ()),
            coefficients={
                str(key): float(value)
                for key, value in (payload.get("coefficients") or {}).items()
            },
            intercept=float(payload.get("intercept", 0.0)),
        )


def save_linear_selector_model(
    model: LinearSelectorModel,
    output_path: str | Path,
    metadata: dict | None = None,
) -> str:
    """Persist a learned linear selector model as JSON."""
    payload = model.to_dict()
    if metadata:
        payload["metadata"] = metadata
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(path)


def load_linear_selector_model(model_path: str | Path) -> LinearSelectorModel:
    """Load a learned linear selector model from JSON."""
    payload = json.loads(Path(model_path).read_text(encoding="utf-8"))
    return LinearSelectorModel.from_dict(payload)
