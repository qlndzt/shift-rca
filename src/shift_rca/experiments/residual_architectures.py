"""Compare small residual-adapter architectures on held-out shifted RCA cases."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.adaptation.residual import (
    ResidualAdapterConfig,
    _case_records_for_model,
    _frame_for_case_keys,
    _sample_original_replay,
    _summarize_case_records,
    alpha_for_labeled_cases,
    initialize_residual_adapter,
    residual_adapter_parameter_count,
    train_residual_pairwise_adapter,
)
from shift_rca.models.pairwise import PairwiseRankerConfig, train_pairwise_reranker


MODEL_SPECS: tuple[tuple[str, str, int], ...] = (
    ("mlp_residual_16", "mlp", 16),
    ("bottleneck_encoder_8", "bottleneck", 8),
    ("autoencoder_ranker_8", "autoencoder", 8),
)


def _parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def _adapter_configs(
    *,
    feature_columns: tuple[str, ...],
    seed: int,
    epochs_per_update: int,
    learning_rate: float,
    original_consistency_weight: float,
    reconstruction_weight: float,
) -> dict[str, ResidualAdapterConfig]:
    configs: dict[str, ResidualAdapterConfig] = {}
    for model_name, adapter_arch, hidden_dim in MODEL_SPECS:
        configs[model_name] = ResidualAdapterConfig(
            feature_columns=feature_columns,
            adapter_arch=adapter_arch,
            hidden_dim=hidden_dim,
            epochs_per_update=epochs_per_update,
            learning_rate=learning_rate,
            original_consistency_weight=original_consistency_weight,
            reconstruction_weight=reconstruction_weight if adapter_arch == "autoencoder" else 0.0,
            seed=seed,
        )
    return configs


def _aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return runs
    grouped = runs.groupby(["model", "evaluation_split", "learned_shift_cases"], sort=True)
    aggregate = grouped.agg(
        seeds=("split_seed", "nunique"),
        metric_top1_mean=("metric_top1", "mean"),
        metric_top1_std=("metric_top1", "std"),
        metric_top3_mean=("metric_top3", "mean"),
        metric_top3_std=("metric_top3", "std"),
        metric_top5_mean=("metric_top5", "mean"),
        metric_top5_std=("metric_top5", "std"),
        service_top5_mean=("service_top5", "mean"),
        service_top5_std=("service_top5", "std"),
    ).reset_index()
    std_columns = [column for column in aggregate.columns if column.endswith("_std")]
    aggregate[std_columns] = aggregate[std_columns].fillna(0.0)
    return aggregate


def run_adapter_architecture_experiment(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    base_config: PairwiseRankerConfig,
    adapter_configs: dict[str, ResidualAdapterConfig],
    split_seeds: list[int],
    split_seed_offset: int = 2000,
    adapt_cases: int = 15,
    heldout_cases: int = 10,
    learn_steps: list[int] | None = None,
    original_replay_cases: int = 20,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate each architecture after 0/5/10/15 revealed shifted labels."""
    if original_frame.empty:
        raise ValueError("original_frame is empty")
    if shifted_frame.empty:
        raise ValueError("shifted_frame is empty")
    if not adapter_configs:
        raise ValueError("adapter_configs is empty")

    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if not learn_steps or learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    if max(learn_steps) > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")

    shifted_keys = shifted_frame["case_key"].astype(str).drop_duplicates().tolist()
    if adapt_cases + heldout_cases > len(shifted_keys):
        raise ValueError("adapt_cases + heldout_cases exceeds shifted case count")

    feature_columns = tuple(base_config.feature_columns)
    for model_name, config in adapter_configs.items():
        if tuple(config.feature_columns) != feature_columns:
            raise ValueError(f"{model_name} feature columns do not match base_config")

    base_result = train_pairwise_reranker(original_frame.reset_index(drop=True), config=base_config)
    base_model = base_result["model"]

    run_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []

    for split_seed in split_seeds:
        rng = np.random.default_rng(split_seed_offset + int(split_seed))
        shuffled = list(rng.permutation(shifted_keys))
        adapt_keys = [str(key) for key in shuffled[:adapt_cases]]
        holdout_keys = [str(key) for key in shuffled[adapt_cases : adapt_cases + heldout_cases]]
        split_rows.append(
            {
                "split_seed": int(split_seed),
                "adapt_cases": "|".join(adapt_keys),
                "holdout_cases": "|".join(holdout_keys),
            }
        )

        for model_name, config in adapter_configs.items():
            current_model = initialize_residual_adapter(
                base_model=base_model,
                normalization_frame=original_frame,
                config=config,
                alpha=0.0,
            )
            completed_step = 0

            for learned_cases in learn_steps:
                if learned_cases > completed_step:
                    labeled_keys = adapt_keys[:learned_cases]
                    replay_frame = _sample_original_replay(
                        original_frame,
                        case_count=original_replay_cases,
                        seed=split_seed_offset + int(split_seed) * 1000 + int(learned_cases),
                    )
                    update = train_residual_pairwise_adapter(
                        base_model=base_model,
                        shifted_labeled_frame=_frame_for_case_keys(shifted_frame, labeled_keys),
                        config=config,
                        original_replay_frame=replay_frame,
                        initial_adapter=current_model,
                        normalization_frame=original_frame,
                        alpha=alpha_for_labeled_cases(learned_cases, config),
                    )
                    current_model = update["model"]
                    update_rows.append(
                        {
                            "model": model_name,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            "pair_count": int(update["pair_count"]),
                            "alpha": float(update["alpha"]),
                            "final_loss": float(update["final_epoch_mean_loss"]),
                            "final_margin_loss": float(update.get("final_margin_loss", 0.0)),
                            "final_reconstruction_loss": float(update.get("final_reconstruction_loss", 0.0)),
                        }
                    )
                    completed_step = learned_cases

                evaluations = {
                    "shifted_holdout": _frame_for_case_keys(shifted_frame, holdout_keys),
                    "original_counterpart": _frame_for_case_keys(original_frame, holdout_keys),
                }
                for evaluation_split, evaluation_frame in evaluations.items():
                    records = _case_records_for_model(
                        evaluation_frame,
                        current_model,
                        evaluation_split=evaluation_split,
                        heldout_group=f"seed_{split_seed}",
                    )
                    metrics = _summarize_case_records(records)
                    run_rows.append(
                        {
                            "model": model_name,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            "evaluation_split": evaluation_split,
                            **metrics,
                        }
                    )
                    for record in records:
                        case_rows.append(
                            {
                                "model": model_name,
                                "split_seed": int(split_seed),
                                "learned_shift_cases": int(learned_cases),
                                **record,
                            }
                        )

    runs = pd.DataFrame(run_rows)
    aggregate = _aggregate_runs(runs)
    case_records = pd.DataFrame(case_rows)
    updates = pd.DataFrame(update_rows)
    summary = {
        "protocol": "heldout_residual_adapter_architecture_comparison",
        "split_seeds": [int(seed) for seed in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(step) for step in learn_steps],
        "original_replay_cases": int(original_replay_cases),
        "base_config": asdict(base_config),
        "base_train": {
            "train_rows": int(base_result["train_rows"]),
            "pair_count": int(base_result["pair_count"]),
            "final_epoch_mean_loss": float(base_result["final_epoch_mean_loss"]),
        },
        "models": {
            model_name: {
                "config": asdict(config),
                "trainable_adapter_parameters": residual_adapter_parameter_count(config),
            }
            for model_name, config in adapter_configs.items()
        },
        "splits": split_rows,
    }
    return summary, runs, aggregate, case_records, updates


def _format_aggregate(aggregate: pd.DataFrame) -> str:
    shifted = aggregate[aggregate["evaluation_split"] == "shifted_holdout"]
    lines: list[str] = []
    for _, row in shifted.sort_values(["learned_shift_cases", "model"]).iterrows():
        lines.append(
            "{model:<24} learned={learned:>2} top1/3/5={top1:.2f}/{top3:.2f}/{top5:.2f}".format(
                model=str(row["model"]),
                learned=int(row["learned_shift_cases"]),
                top1=float(row["metric_top1_mean"]),
                top3=float(row["metric_top3_mean"]),
                top5=float(row["metric_top5_mean"]),
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-frame", type=Path, required=True)
    parser.add_argument("--shifted-frame", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--split-seed-offset", type=int, default=2000)
    parser.add_argument("--adapt-cases", type=int, default=15)
    parser.add_argument("--heldout-cases", type=int, default=10)
    parser.add_argument("--learn-steps", default="0,5,10,15")
    parser.add_argument("--base-epochs", type=int, default=5)
    parser.add_argument("--adapter-epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=5e-3)
    parser.add_argument("--original-replay-cases", type=int, default=20)
    parser.add_argument("--original-consistency-weight", type=float, default=0.05)
    parser.add_argument("--reconstruction-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    original_frame = pd.read_csv(args.original_frame)
    shifted_frame = pd.read_csv(args.shifted_frame)
    feature_columns = tuple(CURATED_RERANKER_FEATURE_COLUMNS)
    base_config = PairwiseRankerConfig(
        feature_columns=feature_columns,
        epochs=args.base_epochs,
        seed=args.seed,
    )
    adapter_configs = _adapter_configs(
        feature_columns=feature_columns,
        seed=args.seed,
        epochs_per_update=args.adapter_epochs,
        learning_rate=args.learning_rate,
        original_consistency_weight=args.original_consistency_weight,
        reconstruction_weight=args.reconstruction_weight,
    )
    summary, runs, aggregate, case_records, updates = run_adapter_architecture_experiment(
        original_frame=original_frame,
        shifted_frame=shifted_frame,
        base_config=base_config,
        adapter_configs=adapter_configs,
        split_seeds=_parse_int_list(args.split_seeds),
        split_seed_offset=args.split_seed_offset,
        adapt_cases=args.adapt_cases,
        heldout_cases=args.heldout_cases,
        learn_steps=_parse_int_list(args.learn_steps),
        original_replay_cases=args.original_replay_cases,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "summary_json": args.output_dir / "adapter_architecture_summary.json",
        "runs_csv": args.output_dir / "adapter_architecture_runs.csv",
        "aggregate_csv": args.output_dir / "adapter_architecture_aggregate.csv",
        "case_records_csv": args.output_dir / "adapter_architecture_case_records.csv",
        "updates_csv": args.output_dir / "adapter_architecture_updates.csv",
    }
    runs.to_csv(output_paths["runs_csv"], index=False)
    aggregate.to_csv(output_paths["aggregate_csv"], index=False)
    case_records.to_csv(output_paths["case_records_csv"], index=False)
    updates.to_csv(output_paths["updates_csv"], index=False)
    summary["outputs"] = {name: str(path) for name, path in output_paths.items() if name != "summary_json"}
    output_paths["summary_json"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(_format_aggregate(aggregate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
