"""Compare encoder structures under the same replay-60 online protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.models.encoders import (
    ENCODER_ARCHITECTURES,
    EncoderRankerConfig,
    encoder_parameter_count,
    fine_tune_encoder_ranker,
    train_encoder_ranker,
)
from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.adaptation.residual import (
    _case_records_for_model,
    _frame_for_case_keys,
    _sample_original_replay,
    _summarize_case_records,
)
from shift_rca.models.pairwise import (
    PairwiseRankerConfig,
    fine_tune_pairwise_reranker,
    train_pairwise_reranker,
)


MLP_METHOD = "mlp_pairwise_replay60"


def _encoder_method(architecture: str) -> str:
    return f"{architecture}_replay60"


def _aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(
        ["method", "evaluation_split", "learned_shift_cases"],
        sort=True,
    )
    aggregate = grouped.agg(
        seeds=("split_seed", "nunique"),
        metric_top1_mean=("metric_top1", "mean"),
        metric_top1_std=("metric_top1", "std"),
        metric_top3_mean=("metric_top3", "mean"),
        metric_top3_std=("metric_top3", "std"),
        metric_top5_mean=("metric_top5", "mean"),
        metric_top5_std=("metric_top5", "std"),
    ).reset_index()
    std_columns = [column for column in aggregate if column.endswith("_std")]
    aggregate[std_columns] = aggregate[std_columns].fillna(0.0)
    aggregate["metric_avg135_mean"] = aggregate[
        ["metric_top1_mean", "metric_top3_mean", "metric_top5_mean"]
    ].mean(axis=1)
    return aggregate


def _numeric_metadata(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in result.items()
        if key != "model"
        and isinstance(value, (int, float, np.integer, np.floating))
    }


def run_encoder_structure_experiment(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    split_seeds: list[int],
    feature_columns: tuple[str, ...] | None = None,
    encoder_architectures: tuple[str, ...] = ENCODER_ARCHITECTURES,
    include_mlp: bool = True,
    split_seed_offset: int = 2000,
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
    """Run all encoders on identical adaptation, replay, and holdout cases."""
    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if not learn_steps or learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    if max(learn_steps) > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")
    unknown = sorted(set(encoder_architectures) - set(ENCODER_ARCHITECTURES))
    if unknown:
        raise ValueError(f"unknown encoder architectures: {unknown}")
    if not include_mlp and not encoder_architectures:
        raise ValueError("at least one method must be enabled")

    shifted_keys = shifted_frame["case_key"].astype(str).drop_duplicates().tolist()
    if adapt_cases + heldout_cases > len(shifted_keys):
        raise ValueError("adapt_cases + heldout_cases exceeds shifted cases")

    features = tuple(feature_columns or CURATED_RERANKER_FEATURE_COLUMNS)
    mlp_base_config = PairwiseRankerConfig(
        feature_columns=features,
        hidden_dim=32,
        epochs=base_epochs,
        seed=seed,
    )
    mlp_update_config = PairwiseRankerConfig(
        feature_columns=features,
        hidden_dim=32,
        epochs=update_epochs,
        learning_rate=5e-4,
        seed=seed,
    )
    encoder_base_configs = {
        architecture: EncoderRankerConfig(
            architecture=architecture,
            feature_columns=features,
            hidden_dim=16,
            bottleneck_dim=8,
            attention_heads=2,
            inducing_points=8,
            epochs=(
                set_encoder_base_epochs
                if architecture == "set_transformer"
                else row_encoder_base_epochs
            ),
            learning_rate=1e-3,
            seed=seed,
        )
        for architecture in encoder_architectures
    }
    encoder_update_configs = {
        architecture: EncoderRankerConfig(
            architecture=architecture,
            feature_columns=features,
            hidden_dim=16,
            bottleneck_dim=8,
            attention_heads=2,
            inducing_points=8,
            epochs=update_epochs,
            learning_rate=5e-4,
            seed=seed,
        )
        for architecture in encoder_architectures
    }

    base_models: dict[str, Any] = {}
    base_results: dict[str, dict[str, Any]] = {}
    parameter_counts: dict[str, int] = {}
    if include_mlp:
        mlp_result = train_pairwise_reranker(
            original_frame.reset_index(drop=True),
            config=mlp_base_config,
        )
        base_models[MLP_METHOD] = mlp_result["model"]
        base_results[MLP_METHOD] = _numeric_metadata(mlp_result)
        parameter_counts[MLP_METHOD] = int(
            sum(
                parameter.numel()
                for parameter in mlp_result["model"]._build_net().parameters()
                if parameter.requires_grad
            )
        )
    for architecture, config in encoder_base_configs.items():
        method = _encoder_method(architecture)
        result = train_encoder_ranker(
            original_frame.reset_index(drop=True),
            config,
        )
        base_models[method] = result["model"]
        base_results[method] = _numeric_metadata(result)
        parameter_counts[method] = encoder_parameter_count(config)

    run_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    for split_seed in split_seeds:
        rng = np.random.default_rng(split_seed_offset + int(split_seed))
        shuffled = [str(key) for key in rng.permutation(shifted_keys)]
        adapt_keys = shuffled[:adapt_cases]
        holdout_keys = shuffled[adapt_cases : adapt_cases + heldout_cases]
        split_rows.append(
            {
                "split_seed": int(split_seed),
                "adapt_cases": "|".join(adapt_keys),
                "holdout_cases": "|".join(holdout_keys),
            }
        )
        current_models = dict(base_models)
        completed_step = 0

        for learned_cases in learn_steps:
            if learned_cases > completed_step:
                cumulative_frame = _frame_for_case_keys(
                    shifted_frame,
                    adapt_keys[:learned_cases],
                )
                replay_frame = _sample_original_replay(
                    original_frame,
                    case_count=replay_cases,
                    seed=split_seed_offset
                    + int(split_seed) * 1000
                    + int(learned_cases),
                )
                for method, current_model in list(current_models.items()):
                    if method == MLP_METHOD:
                        update = fine_tune_pairwise_reranker(
                            current_model,
                            cumulative_frame,
                            config=mlp_update_config,
                            original_replay_frame=replay_frame,
                            replay_weight=replay_weight,
                        )
                    else:
                        architecture = method.removesuffix("_replay60")
                        update = fine_tune_encoder_ranker(
                            current_model,
                            cumulative_frame,
                            config=encoder_update_configs[architecture],
                            original_replay_frame=replay_frame,
                            replay_weight=replay_weight,
                        )
                    current_models[method] = update["model"]
                    update_rows.append(
                        {
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **_numeric_metadata(update),
                        }
                    )
                completed_step = learned_cases

            evaluations = {
                "shifted_holdout": _frame_for_case_keys(
                    shifted_frame,
                    holdout_keys,
                ),
                "original_counterpart": _frame_for_case_keys(
                    original_frame,
                    holdout_keys,
                ),
            }
            for method, model in current_models.items():
                for evaluation_split, evaluation_frame in evaluations.items():
                    records = _case_records_for_model(
                        evaluation_frame,
                        model,
                        evaluation_split=evaluation_split,
                        heldout_group=f"seed_{split_seed}",
                    )
                    run_rows.append(
                        {
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            "evaluation_split": evaluation_split,
                            **_summarize_case_records(records),
                        }
                    )
                    case_rows.extend(
                        {
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **record,
                        }
                        for record in records
                    )

    runs = pd.DataFrame(run_rows)
    aggregate = _aggregate(runs)
    summary = {
        "protocol": "encoder_structure_replay60_comparison",
        "split_seeds": [int(value) for value in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(value) for value in learn_steps],
        "replay_cases": int(replay_cases),
        "replay_weight": float(replay_weight),
        "parameter_counts": parameter_counts,
        "mlp_base_config": asdict(mlp_base_config),
        "mlp_update_config": asdict(mlp_update_config),
        "encoder_base_configs": {
            key: asdict(value)
            for key, value in encoder_base_configs.items()
        },
        "encoder_update_configs": {
            key: asdict(value)
            for key, value in encoder_update_configs.items()
        },
        "base_train": base_results,
        "splits": split_rows,
    }
    return (
        summary,
        runs,
        aggregate,
        pd.DataFrame(case_rows),
        pd.DataFrame(update_rows),
    )


def _parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def _parse_architectures(raw: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in raw.split(",") if value.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-frame", type=Path, required=True)
    parser.add_argument("--shifted-frame", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seeds", default="0,1,2,3,4")
    parser.add_argument("--learn-steps", default="0,5,10,15")
    parser.add_argument("--adapt-cases", type=int, default=15)
    parser.add_argument("--heldout-cases", type=int, default=10)
    parser.add_argument("--base-epochs", type=int, default=5)
    parser.add_argument("--row-encoder-base-epochs", type=int, default=20)
    parser.add_argument("--set-encoder-base-epochs", type=int, default=5)
    parser.add_argument("--update-epochs", type=int, default=20)
    parser.add_argument("--replay-cases", type=int, default=60)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--architectures",
        default=",".join(ENCODER_ARCHITECTURES),
    )
    parser.add_argument("--exclude-mlp", action="store_true")
    args = parser.parse_args(argv)

    summary, runs, aggregate, cases, updates = (
        run_encoder_structure_experiment(
            original_frame=pd.read_csv(args.original_frame),
            shifted_frame=pd.read_csv(args.shifted_frame),
            split_seeds=_parse_int_list(args.split_seeds),
            encoder_architectures=_parse_architectures(args.architectures),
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
        "summary": args.output_dir / "encoder_structure_summary.json",
        "runs": args.output_dir / "encoder_structure_runs.csv",
        "aggregate": args.output_dir / "encoder_structure_aggregate.csv",
        "case_records": args.output_dir / "encoder_structure_case_records.csv",
        "updates": args.output_dir / "encoder_structure_updates.csv",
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
    shifted = aggregate[
        (aggregate["evaluation_split"] == "shifted_holdout")
        & (aggregate["learned_shift_cases"] == max(summary["learn_steps"]))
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
