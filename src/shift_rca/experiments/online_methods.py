"""Compare multiple online adaptation methods on held-out shifted RCA cases."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.listwise import ListwiseRankerConfig, fine_tune_listwise_reranker
from shift_rca.adaptation.lightweight import (
    CaseContextConfig,
    PassiveAggressiveConfig,
    case_context_parameter_count,
    initialize_case_context_adapter,
    initialize_passive_aggressive_adapter,
    train_case_context_adapter,
    update_passive_aggressive_adapter,
)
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
from shift_rca.models.pairwise import (
    PairwiseRankerConfig,
    fine_tune_pairwise_reranker,
    train_pairwise_reranker,
)


METHODS = (
    "mlp_residual",
    "pairwise_finetune_replay",
    "pairwise_finetune_hard_replay",
    "listwise_replay",
    "weighted_listwise_replay",
    "listwise_replay_distill",
    "passive_aggressive_replay",
    "case_context_deepsets",
)


def _parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def _aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(["method", "evaluation_split", "learned_shift_cases"], sort=True)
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


def _model_parameter_count(model: Any) -> int:
    net = model._build_net()
    return int(sum(parameter.numel() for parameter in net.parameters() if parameter.requires_grad))


def _sample_hard_original_replay(
    original_frame: pd.DataFrame,
    model: Any,
    *,
    case_count: int,
) -> pd.DataFrame:
    """Select original cases with the smallest root-vs-best-negative margin."""
    if case_count <= 0:
        return original_frame.iloc[0:0].copy()
    case_margins: list[tuple[float, str]] = []
    for case_key, case_rows in original_frame.groupby("case_key", sort=False):
        indexed = case_rows.reset_index(drop=True)
        labels = indexed["exact_label_binary"].astype(int).to_numpy()
        positives = np.where(labels == 1)[0]
        negatives = np.where(labels == 0)[0]
        if positives.size == 0 or negatives.size == 0:
            continue
        scores = model.score_frame(indexed).to_numpy(dtype=float)
        margin = float(scores[int(positives[0])] - np.max(scores[negatives]))
        case_margins.append((margin, str(case_key)))
    selected = [case_key for _, case_key in sorted(case_margins)[:case_count]]
    return _frame_for_case_keys(original_frame, selected)


def run_online_method_comparison(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    base_config: PairwiseRankerConfig,
    residual_config: ResidualAdapterConfig,
    fine_tune_config: PairwiseRankerConfig,
    listwise_config: ListwiseRankerConfig,
    passive_aggressive_config: PassiveAggressiveConfig,
    case_context_config: CaseContextConfig,
    split_seeds: list[int],
    split_seed_offset: int = 2000,
    adapt_cases: int = 15,
    heldout_cases: int = 10,
    learn_steps: list[int] | None = None,
    original_replay_cases: int = 20,
    replay_weight: float = 0.5,
    distillation_weight: float = 0.5,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all methods on identical adaptation and holdout splits."""
    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if not learn_steps or learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    if max(learn_steps) > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")

    shifted_keys = shifted_frame["case_key"].astype(str).drop_duplicates().tolist()
    if adapt_cases + heldout_cases > len(shifted_keys):
        raise ValueError("adapt_cases + heldout_cases exceeds shifted case count")

    base_result = train_pairwise_reranker(original_frame.reset_index(drop=True), config=base_config)
    base_model = base_result["model"]
    trainable_parameters = {
        "mlp_residual": residual_adapter_parameter_count(residual_config),
        "pairwise_finetune_replay": _model_parameter_count(base_model),
        "pairwise_finetune_hard_replay": _model_parameter_count(base_model),
        "listwise_replay": _model_parameter_count(base_model),
        "weighted_listwise_replay": _model_parameter_count(base_model),
        "listwise_replay_distill": _model_parameter_count(base_model),
        "passive_aggressive_replay": len(passive_aggressive_config.feature_columns),
        "case_context_deepsets": case_context_parameter_count(case_context_config),
    }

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

        initial_models = {
            "mlp_residual": initialize_residual_adapter(
                base_model=base_model,
                normalization_frame=original_frame,
                config=residual_config,
                alpha=0.0,
            ),
            "pairwise_finetune_replay": base_model,
            "pairwise_finetune_hard_replay": base_model,
            "listwise_replay": base_model,
            "weighted_listwise_replay": base_model,
            "listwise_replay_distill": base_model,
            "passive_aggressive_replay": initialize_passive_aggressive_adapter(
                base_model,
                passive_aggressive_config,
            ),
            "case_context_deepsets": initialize_case_context_adapter(
                base_model,
                case_context_config,
            ),
        }

        for method in METHODS:
            current_model = initial_models[method]
            completed_step = 0
            for learned_cases in learn_steps:
                if learned_cases > completed_step:
                    cumulative_keys = adapt_keys[:learned_cases]
                    new_keys = adapt_keys[completed_step:learned_cases]
                    cumulative_frame = _frame_for_case_keys(shifted_frame, cumulative_keys)
                    new_frame = _frame_for_case_keys(shifted_frame, new_keys)
                    random_replay_frame = _sample_original_replay(
                        original_frame,
                        case_count=original_replay_cases,
                        seed=split_seed_offset + int(split_seed) * 1000 + int(learned_cases),
                    )
                    replay_frame = (
                        _sample_hard_original_replay(
                            original_frame,
                            base_model,
                            case_count=original_replay_cases,
                        )
                        if method == "pairwise_finetune_hard_replay"
                        else random_replay_frame
                    )

                    if method == "mlp_residual":
                        update = train_residual_pairwise_adapter(
                            base_model=base_model,
                            shifted_labeled_frame=cumulative_frame,
                            config=residual_config,
                            original_replay_frame=replay_frame,
                            initial_adapter=current_model,
                            normalization_frame=original_frame,
                            alpha=alpha_for_labeled_cases(learned_cases, residual_config),
                        )
                    elif method in {"pairwise_finetune_replay", "pairwise_finetune_hard_replay"}:
                        update = fine_tune_pairwise_reranker(
                            current_model,
                            cumulative_frame,
                            config=fine_tune_config,
                            original_replay_frame=replay_frame,
                            replay_weight=replay_weight,
                        )
                    elif method in {
                        "listwise_replay",
                        "weighted_listwise_replay",
                        "listwise_replay_distill",
                    }:
                        method_listwise_config = (
                            replace(listwise_config, loss_type="weighted")
                            if method == "weighted_listwise_replay"
                            else listwise_config
                        )
                        update = fine_tune_listwise_reranker(
                            current_model,
                            cumulative_frame,
                            config=method_listwise_config,
                            original_replay_frame=replay_frame,
                            replay_weight=replay_weight,
                            teacher_model=base_model,
                            distillation_weight=(
                                distillation_weight if method == "listwise_replay_distill" else 0.0
                            ),
                        )
                    elif method == "passive_aggressive_replay":
                        update = update_passive_aggressive_adapter(
                            current_model,
                            new_frame,
                            config=passive_aggressive_config,
                            original_replay_frame=replay_frame,
                        )
                    elif method == "case_context_deepsets":
                        update = train_case_context_adapter(
                            base_model,
                            cumulative_frame,
                            config=case_context_config,
                            initial_model=current_model,
                            original_replay_frame=replay_frame,
                        )
                    else:
                        raise ValueError(f"unsupported method: {method}")

                    current_model = update["model"]
                    update_rows.append(
                        {
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **{
                                key: value
                                for key, value in update.items()
                                if key != "model" and isinstance(value, (int, float, np.integer, np.floating))
                            },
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
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            "evaluation_split": evaluation_split,
                            **metrics,
                        }
                    )
                    for record in records:
                        case_rows.append(
                            {
                                "method": method,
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
        "protocol": "heldout_online_multi_method_comparison",
        "methods": list(METHODS),
        "split_seeds": [int(seed) for seed in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(step) for step in learn_steps],
        "original_replay_cases": int(original_replay_cases),
        "replay_weight": float(replay_weight),
        "distillation_weight": float(distillation_weight),
        "trainable_parameters": trainable_parameters,
        "configs": {
            "base": asdict(base_config),
            "residual": asdict(residual_config),
            "fine_tune": asdict(fine_tune_config),
            "listwise": asdict(listwise_config),
            "passive_aggressive": asdict(passive_aggressive_config),
            "case_context": asdict(case_context_config),
        },
        "base_train": {
            "train_rows": int(base_result["train_rows"]),
            "pair_count": int(base_result["pair_count"]),
            "final_epoch_mean_loss": float(base_result["final_epoch_mean_loss"]),
        },
        "splits": split_rows,
    }
    return summary, runs, aggregate, case_records, updates


def _format_aggregate(aggregate: pd.DataFrame) -> str:
    shifted = aggregate[aggregate["evaluation_split"] == "shifted_holdout"]
    lines: list[str] = []
    for _, row in shifted.sort_values(["learned_shift_cases", "method"]).iterrows():
        lines.append(
            "{method:<28} learned={learned:>2} top1/3/5={top1:.2f}/{top3:.2f}/{top5:.2f}".format(
                method=str(row["method"]),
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
    parser.add_argument("--update-epochs", type=int, default=20)
    parser.add_argument("--residual-learning-rate", type=float, default=5e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=5e-4)
    parser.add_argument("--original-replay-cases", type=int, default=20)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--distillation-weight", type=float, default=0.5)
    parser.add_argument("--pa-aggressiveness", type=float, default=0.05)
    parser.add_argument("--case-context-learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    original_frame = pd.read_csv(args.original_frame)
    shifted_frame = pd.read_csv(args.shifted_frame)
    features = tuple(CURATED_RERANKER_FEATURE_COLUMNS)
    base_config = PairwiseRankerConfig(
        feature_columns=features,
        hidden_dim=32,
        epochs=args.base_epochs,
        seed=args.seed,
    )
    residual_config = ResidualAdapterConfig(
        feature_columns=features,
        adapter_arch="mlp",
        hidden_dim=16,
        epochs_per_update=args.update_epochs,
        learning_rate=args.residual_learning_rate,
        original_consistency_weight=0.05,
        seed=args.seed,
    )
    fine_tune_config = PairwiseRankerConfig(
        feature_columns=features,
        hidden_dim=32,
        epochs=args.update_epochs,
        learning_rate=args.fine_tune_learning_rate,
        seed=args.seed,
    )
    listwise_config = ListwiseRankerConfig(
        feature_columns=features,
        hidden_dim=32,
        epochs=args.update_epochs,
        learning_rate=args.fine_tune_learning_rate,
        loss_type="softmax_ce",
        seed=args.seed,
    )
    passive_aggressive_config = PassiveAggressiveConfig(
        feature_columns=features,
        aggressiveness=args.pa_aggressiveness,
        seed=args.seed,
    )
    case_context_config = CaseContextConfig(
        feature_columns=features,
        hidden_dim=8,
        epochs_per_update=args.update_epochs,
        learning_rate=args.case_context_learning_rate,
        seed=args.seed,
    )
    summary, runs, aggregate, case_records, updates = run_online_method_comparison(
        original_frame=original_frame,
        shifted_frame=shifted_frame,
        base_config=base_config,
        residual_config=residual_config,
        fine_tune_config=fine_tune_config,
        listwise_config=listwise_config,
        passive_aggressive_config=passive_aggressive_config,
        case_context_config=case_context_config,
        split_seeds=_parse_int_list(args.split_seeds),
        split_seed_offset=args.split_seed_offset,
        adapt_cases=args.adapt_cases,
        heldout_cases=args.heldout_cases,
        learn_steps=_parse_int_list(args.learn_steps),
        original_replay_cases=args.original_replay_cases,
        replay_weight=args.replay_weight,
        distillation_weight=args.distillation_weight,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": args.output_dir / "online_method_summary.json",
        "runs": args.output_dir / "online_method_runs.csv",
        "aggregate": args.output_dir / "online_method_aggregate.csv",
        "case_records": args.output_dir / "online_method_case_records.csv",
        "updates": args.output_dir / "online_method_updates.csv",
    }
    runs.to_csv(paths["runs"], index=False)
    aggregate.to_csv(paths["aggregate"], index=False)
    case_records.to_csv(paths["case_records"], index=False)
    updates.to_csv(paths["updates"], index=False)
    summary["outputs"] = {name: str(path) for name, path in paths.items() if name != "summary"}
    paths["summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(_format_aggregate(aggregate))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
