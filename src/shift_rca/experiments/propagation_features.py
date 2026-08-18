"""Compare label-free propagation feature sets under replay-60 adaptation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from shift_rca.experiments.encoder_structures import run_encoder_structure_experiment
from shift_rca.features.schema import (
    CURATED_RERANKER_FEATURE_COLUMNS,
    CURATED_V2_RERANKER_FEATURE_COLUMNS,
)
from shift_rca.features.propagation import (
    PROPAGATION_COMPONENT_COLUMNS,
    PROPAGATION_COMPOSITE_COLUMN,
    PROPAGATION_FEATURE_COLUMNS,
    TRACE_PROPAGATION_FEATURE_COLUMNS,
    append_propagation_features,
    append_trace_propagation_features,
)


FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "curated": CURATED_RERANKER_FEATURE_COLUMNS,
    "onset_v2": CURATED_V2_RERANKER_FEATURE_COLUMNS,
    "propagation_composite": (
        *CURATED_RERANKER_FEATURE_COLUMNS,
        PROPAGATION_COMPOSITE_COLUMN,
    ),
    "propagation_components": (
        *CURATED_RERANKER_FEATURE_COLUMNS,
        *PROPAGATION_COMPONENT_COLUMNS,
    ),
    "propagation_all": (
        *CURATED_RERANKER_FEATURE_COLUMNS,
        *PROPAGATION_FEATURE_COLUMNS,
    ),
    "trace_role": (
        *CURATED_RERANKER_FEATURE_COLUMNS,
        *TRACE_PROPAGATION_FEATURE_COLUMNS,
    ),
    "trace_plus_components": (
        *CURATED_RERANKER_FEATURE_COLUMNS,
        *PROPAGATION_COMPONENT_COLUMNS,
        *TRACE_PROPAGATION_FEATURE_COLUMNS,
    ),
}
DEFAULT_FEATURE_SETS = (
    "curated",
    "onset_v2",
    "propagation_composite",
    "propagation_components",
    "propagation_all",
)
TRACE_FEATURE_SETS = frozenset({"trace_role", "trace_plus_components"})


def _tag_frame(
    frame: pd.DataFrame,
    feature_set: str,
) -> pd.DataFrame:
    tagged = frame.copy()
    tagged["base_method"] = tagged["method"].astype(str)
    tagged["feature_set"] = feature_set
    tagged["method"] = (
        tagged["base_method"] + "__" + tagged["feature_set"]
    )
    return tagged


def run_propagation_feature_experiment(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    split_seeds: list[int],
    feature_set_names: tuple[str, ...] = DEFAULT_FEATURE_SETS,
    dataset_root: Path | None = None,
    dataset: str = "",
    build_missing_trace_summaries: bool = False,
    encoder_architectures: tuple[str, ...] = ("set_transformer",),
    include_mlp: bool = True,
    adapt_cases: int = 15,
    heldout_cases: int = 10,
    learn_steps: list[int] | None = None,
    base_epochs: int = 5,
    row_encoder_base_epochs: int = 20,
    set_encoder_base_epochs: int = 5,
    update_epochs: int = 20,
    replay_cases: int = 60,
    replay_weight: float = 0.5,
    seed: int = 17,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Run each feature set with identical split and replay semantics."""
    unknown = sorted(set(feature_set_names) - set(FEATURE_SETS))
    if unknown:
        raise ValueError(f"unknown feature sets: {unknown}")
    if not feature_set_names:
        raise ValueError("feature_set_names cannot be empty")

    original_augmented = append_propagation_features(original_frame)
    shifted_augmented = append_propagation_features(shifted_frame)
    if set(feature_set_names) & TRACE_FEATURE_SETS:
        if dataset_root is None or not dataset:
            raise ValueError(
                "dataset_root and dataset are required for trace feature sets"
            )
        original_augmented = append_trace_propagation_features(
            original_augmented,
            dataset_root=dataset_root,
            dataset=dataset,
            build_missing_summaries=build_missing_trace_summaries,
        )
        shifted_augmented = append_trace_propagation_features(
            shifted_augmented,
            dataset_root=dataset_root,
            dataset=dataset,
            build_missing_summaries=build_missing_trace_summaries,
        )
    summaries: dict[str, Any] = {}
    run_frames: list[pd.DataFrame] = []
    aggregate_frames: list[pd.DataFrame] = []
    case_frames: list[pd.DataFrame] = []
    update_frames: list[pd.DataFrame] = []

    for feature_set in feature_set_names:
        summary, runs, aggregate, cases, updates = (
            run_encoder_structure_experiment(
                original_frame=original_augmented,
                shifted_frame=shifted_augmented,
                split_seeds=split_seeds,
                feature_columns=FEATURE_SETS[feature_set],
                encoder_architectures=encoder_architectures,
                include_mlp=include_mlp,
                adapt_cases=adapt_cases,
                heldout_cases=heldout_cases,
                learn_steps=learn_steps,
                base_epochs=base_epochs,
                row_encoder_base_epochs=row_encoder_base_epochs,
                set_encoder_base_epochs=set_encoder_base_epochs,
                update_epochs=update_epochs,
                replay_cases=replay_cases,
                replay_weight=replay_weight,
                seed=seed,
            )
        )
        summaries[feature_set] = summary
        run_frames.append(_tag_frame(runs, feature_set))
        aggregate_frames.append(_tag_frame(aggregate, feature_set))
        case_frames.append(_tag_frame(cases, feature_set))
        update_frames.append(_tag_frame(updates, feature_set))

    combined_summary = {
        "protocol": "propagation_feature_replay60_comparison",
        "feature_sets": {
            name: list(FEATURE_SETS[name]) for name in feature_set_names
        },
        "split_seeds": [int(value) for value in split_seeds],
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": list(learn_steps or [0, 5, 10, 15]),
        "replay_cases": int(replay_cases),
        "replay_weight": float(replay_weight),
        "feature_set_runs": summaries,
    }
    return (
        combined_summary,
        pd.concat(run_frames, ignore_index=True),
        pd.concat(aggregate_frames, ignore_index=True),
        pd.concat(case_frames, ignore_index=True),
        pd.concat(update_frames, ignore_index=True),
    )


def _parse_csv(raw: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in raw.split(",") if value.strip())


def _parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-frame", type=Path, required=True)
    parser.add_argument("--shifted-frame", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seeds", default="0,1,2,3,4")
    parser.add_argument("--learn-steps", default="0,5,10,15")
    parser.add_argument(
        "--feature-sets",
        default=",".join(DEFAULT_FEATURE_SETS),
    )
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--dataset", default="")
    parser.add_argument(
        "--build-missing-trace-summaries",
        action="store_true",
    )
    parser.add_argument("--architectures", default="set_transformer")
    parser.add_argument("--exclude-mlp", action="store_true")
    parser.add_argument("--adapt-cases", type=int, default=15)
    parser.add_argument("--heldout-cases", type=int, default=10)
    parser.add_argument("--base-epochs", type=int, default=5)
    parser.add_argument("--row-encoder-base-epochs", type=int, default=20)
    parser.add_argument("--set-encoder-base-epochs", type=int, default=5)
    parser.add_argument("--update-epochs", type=int, default=20)
    parser.add_argument("--replay-cases", type=int, default=60)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    summary, runs, aggregate, cases, updates = (
        run_propagation_feature_experiment(
            original_frame=pd.read_csv(args.original_frame),
            shifted_frame=pd.read_csv(args.shifted_frame),
            split_seeds=_parse_int_list(args.split_seeds),
            feature_set_names=_parse_csv(args.feature_sets),
            dataset_root=args.dataset_root,
            dataset=args.dataset,
            build_missing_trace_summaries=(
                args.build_missing_trace_summaries
            ),
            encoder_architectures=_parse_csv(args.architectures),
            include_mlp=not args.exclude_mlp,
            adapt_cases=args.adapt_cases,
            heldout_cases=args.heldout_cases,
            learn_steps=_parse_int_list(args.learn_steps),
            base_epochs=args.base_epochs,
            row_encoder_base_epochs=args.row_encoder_base_epochs,
            set_encoder_base_epochs=args.set_encoder_base_epochs,
            update_epochs=args.update_epochs,
            replay_cases=args.replay_cases,
            replay_weight=args.replay_weight,
            seed=args.seed,
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": args.output_dir / "propagation_feature_summary.json",
        "runs": args.output_dir / "propagation_feature_runs.csv",
        "aggregate": args.output_dir / "propagation_feature_aggregate.csv",
        "case_records": args.output_dir / "propagation_feature_case_records.csv",
        "updates": args.output_dir / "propagation_feature_updates.csv",
    }
    runs.to_csv(paths["runs"], index=False)
    aggregate.to_csv(paths["aggregate"], index=False)
    cases.to_csv(paths["case_records"], index=False)
    updates.to_csv(paths["updates"], index=False)
    summary["outputs"] = {
        key: str(value) for key, value in paths.items() if key != "summary"
    }
    paths["summary"].write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    final_step = max(summary["learn_steps"])
    shifted = aggregate[
        (aggregate["evaluation_split"] == "shifted_holdout")
        & (aggregate["learned_shift_cases"] == final_step)
    ]
    print(
        shifted.sort_values("metric_avg135_mean", ascending=False)[
            [
                "method",
                "metric_top1_mean",
                "metric_top3_mean",
                "metric_top5_mean",
                "metric_avg135_mean",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
