"""Fine-tune + replay adaptation for controlled RCA distribution shifts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import (
    PairwiseRankerConfig,
    fine_tune_pairwise_reranker,
    train_pairwise_reranker,
)
from shift_rca.evaluation.ranking import TOP_K_VALUES, _evaluate_ranked_case, _score_case_metrics


METHOD_NAME = "finetune_replay"


def _parse_int_list(raw: str) -> list[int]:
    values = [part.strip() for part in raw.split(",") if part.strip()]
    return [int(value) for value in values]


def _frame_for_case_keys(frame: pd.DataFrame, case_keys: list[str]) -> pd.DataFrame:
    if not case_keys:
        return frame.iloc[0:0].copy()
    return frame[frame["case_key"].astype(str).isin(set(case_keys))].reset_index(drop=True)


def _sample_original_replay(
    original_frame: pd.DataFrame,
    *,
    case_count: int,
    seed: int,
) -> pd.DataFrame:
    if case_count <= 0:
        return original_frame.iloc[0:0].copy()
    case_keys = original_frame["case_key"].astype(str).drop_duplicates().tolist()
    rng = np.random.default_rng(seed)
    selected = rng.choice(case_keys, size=min(case_count, len(case_keys)), replace=False).tolist()
    return _frame_for_case_keys(original_frame, selected)


def _case_records_for_model(
    frame: pd.DataFrame,
    model,
    *,
    evaluation_split: str,
    heldout_group: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case_key, case_rows in frame.groupby("case_key", sort=False):
        case_rows = case_rows.reset_index(drop=True)
        ranked_metrics = _score_case_metrics(case_rows, model)
        target_metric = str(case_rows.iloc[0]["target_metric"])
        target_service = str(case_rows.iloc[0]["root_service"])
        fault_type = str(case_rows.iloc[0]["fault_type"])
        case_eval = _evaluate_ranked_case(ranked_metrics, target_metric, target_service)
        row: dict[str, Any] = {
            "evaluation_split": evaluation_split,
            "heldout_group": heldout_group,
            "case_key": str(case_key),
            "root_service": target_service,
            "fault_type": fault_type,
            "target_metric": target_metric,
            "top1_metric": ranked_metrics[0] if ranked_metrics else "",
        }
        for k in TOP_K_VALUES:
            row[f"metric_hit_at_{k}"] = int(case_eval["metric"][k])
            row[f"service_hit_at_{k}"] = int(case_eval["service"][k])
        records.append(row)
    return records


def _summarize_case_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "cases": 0,
            "metric_top1": 0.0,
            "metric_top3": 0.0,
            "metric_top5": 0.0,
            "service_top5": 0.0,
        }
    frame = pd.DataFrame(records)
    return {
        "cases": int(len(frame)),
        "metric_top1": float(frame["metric_hit_at_1"].mean()),
        "metric_top3": float(frame["metric_hit_at_3"].mean()),
        "metric_top5": float(frame["metric_hit_at_5"].mean()),
        "service_top5": float(frame["service_hit_at_5"].mean()),
    }


def _aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return runs
    grouped = runs.groupby(["method", "evaluation_split", "learned_shift_cases"], sort=True)
    aggregate = grouped.agg(
        seeds=("seed", "nunique"),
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


def run_finetune_replay_experiment(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    base_config: PairwiseRankerConfig,
    fine_tune_config: PairwiseRankerConfig,
    split_seeds: list[int],
    split_seed_offset: int = 2000,
    adapt_cases: int = 15,
    heldout_cases: int = 10,
    learn_steps: list[int] | None = None,
    replay_cases: int = 20,
    replay_weight: float = 0.5,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run held-out online Fine-tune + Replay curves over shifted cases."""
    if original_frame.empty:
        raise ValueError("original_frame is empty")
    if shifted_frame.empty:
        raise ValueError("shifted_frame is empty")
    if "case_key" not in original_frame.columns or "case_key" not in shifted_frame.columns:
        raise ValueError("both frames must include case_key")

    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    max_learn = max(learn_steps)
    if max_learn > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")

    all_shifted_keys = shifted_frame["case_key"].astype(str).drop_duplicates().tolist()
    if adapt_cases + heldout_cases > len(all_shifted_keys):
        raise ValueError("adapt_cases + heldout_cases exceeds shifted case count")

    base_result = train_pairwise_reranker(original_frame.reset_index(drop=True), config=base_config)
    base_model = base_result["model"]

    run_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    update_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []

    for split_seed in split_seeds:
        rng = np.random.default_rng(split_seed_offset + int(split_seed))
        shuffled = list(rng.permutation(all_shifted_keys))
        adapt_keys = [str(key) for key in shuffled[:adapt_cases]]
        holdout_keys = [str(key) for key in shuffled[adapt_cases : adapt_cases + heldout_cases]]
        split_rows.append(
            {
                "seed": int(split_seed),
                "adapt_cases": "|".join(adapt_keys),
                "holdout_cases": "|".join(holdout_keys),
            }
        )

        current_model = base_model
        completed_step = 0
        for learned_cases in learn_steps:
            if learned_cases > completed_step:
                labeled_keys = adapt_keys[:learned_cases]
                labeled_frame = _frame_for_case_keys(shifted_frame, labeled_keys)
                replay_frame = _sample_original_replay(
                    original_frame,
                    case_count=replay_cases,
                    seed=split_seed_offset + int(split_seed) * 1000 + int(learned_cases),
                )
                update = fine_tune_pairwise_reranker(
                    current_model,
                    labeled_frame,
                    config=fine_tune_config,
                    original_replay_frame=replay_frame,
                    replay_weight=replay_weight,
                )
                current_model = update["model"]
                update_rows.append(
                    {
                        "method": METHOD_NAME,
                        "seed": int(split_seed),
                        "learned_shift_cases": int(learned_cases),
                        "shift_pair_count": int(update["shift_pair_count"]),
                        "replay_pair_count": int(update["replay_pair_count"]),
                        "final_loss": float(update["final_epoch_mean_loss"]),
                    }
                )
                completed_step = learned_cases

            evaluations = {
                "shifted_holdout": _frame_for_case_keys(shifted_frame, holdout_keys),
                "original_counterpart": _frame_for_case_keys(original_frame, holdout_keys),
            }
            for evaluation_split, eval_frame in evaluations.items():
                records = _case_records_for_model(
                    eval_frame,
                    current_model,
                    evaluation_split=evaluation_split,
                    heldout_group=f"seed_{split_seed}",
                )
                summary = _summarize_case_records(records)
                run_rows.append(
                    {
                        "method": METHOD_NAME,
                        "seed": int(split_seed),
                        "learned_shift_cases": int(learned_cases),
                        "evaluation_split": evaluation_split,
                        **summary,
                    }
                )
                for record in records:
                    case_rows.append(
                        {
                            "method": METHOD_NAME,
                            "seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **record,
                        }
                    )

    runs = pd.DataFrame(run_rows)
    aggregate = _aggregate_runs(runs)
    case_records = pd.DataFrame(case_rows)
    updates = pd.DataFrame(update_rows)
    summary = {
        "protocol": "heldout_online_finetune_replay",
        "method": METHOD_NAME,
        "split_seeds": [int(seed) for seed in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(step) for step in learn_steps],
        "base_config": asdict(base_config),
        "fine_tune": {
            "config": asdict(fine_tune_config),
            "updates_all_selector_parameters": True,
            "replay_cases": int(replay_cases),
            "replay_weight": float(replay_weight),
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
    if aggregate.empty:
        return "no aggregate rows"
    rows = []
    shifted = aggregate[aggregate["evaluation_split"] == "shifted_holdout"]
    for _, row in shifted.sort_values("learned_shift_cases").iterrows():
        rows.append(
            "learned={learned:>2} shifted top1/3/5={top1:.2f}/{top3:.2f}/{top5:.2f}".format(
                learned=int(row["learned_shift_cases"]),
                top1=float(row["metric_top1_mean"]),
                top3=float(row["metric_top3_mean"]),
                top5=float(row["metric_top5_mean"]),
            )
        )
    return "\n".join(rows)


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
    parser.add_argument("--base-seed", type=int, default=17)
    parser.add_argument("--fine-tune-epochs", type=int, default=20)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=5e-4)
    parser.add_argument("--replay-cases", type=int, default=20)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    args = parser.parse_args(argv)

    original_frame = pd.read_csv(args.original_frame)
    shifted_frame = pd.read_csv(args.shifted_frame)
    feature_columns = tuple(CURATED_RERANKER_FEATURE_COLUMNS)
    base_config = PairwiseRankerConfig(
        feature_columns=feature_columns,
        epochs=args.base_epochs,
        seed=args.base_seed,
    )
    fine_tune_config = PairwiseRankerConfig(
        feature_columns=feature_columns,
        hidden_dim=base_config.hidden_dim,
        epochs=args.fine_tune_epochs,
        learning_rate=args.fine_tune_learning_rate,
        weight_decay=base_config.weight_decay,
        batch_size=base_config.batch_size,
        margin=base_config.margin,
        dropout=base_config.dropout,
        pair_weights=dict(base_config.pair_weights),
        seed=args.base_seed,
        device=base_config.device,
    )

    summary, runs, aggregate, case_records, updates = run_finetune_replay_experiment(
        original_frame=original_frame,
        shifted_frame=shifted_frame,
        base_config=base_config,
        fine_tune_config=fine_tune_config,
        split_seeds=_parse_int_list(args.split_seeds),
        split_seed_offset=args.split_seed_offset,
        adapt_cases=args.adapt_cases,
        heldout_cases=args.heldout_cases,
        learn_steps=_parse_int_list(args.learn_steps),
        replay_cases=args.replay_cases,
        replay_weight=args.replay_weight,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = args.output_dir / "finetune_replay_runs.csv"
    aggregate_path = args.output_dir / "finetune_replay_aggregate.csv"
    case_records_path = args.output_dir / "finetune_replay_case_records.csv"
    updates_path = args.output_dir / "finetune_replay_update_meta.csv"
    summary_path = args.output_dir / "finetune_replay_summary.json"

    runs.to_csv(runs_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    case_records.to_csv(case_records_path, index=False)
    updates.to_csv(updates_path, index=False)
    summary.update(
        {
            "original_frame": str(args.original_frame),
            "shifted_frame": str(args.shifted_frame),
            "runs_csv": str(runs_path),
            "aggregate_csv": str(aggregate_path),
            "case_records_csv": str(case_records_path),
            "updates_csv": str(updates_path),
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(_format_aggregate(aggregate))
    print(f"summary = {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
