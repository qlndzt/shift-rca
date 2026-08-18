"""Sweep pairwise online update rules on held-out shifted RCA cases."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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


@dataclass(frozen=True)
class PairwiseOnlineVariant:
    name: str
    history_mode: str = "cumulative"
    initialization: str = "continue"
    epochs: int = 20
    learning_rate: float = 5e-4
    replay_cases: int = 20
    replay_weight: float = 0.5


VARIANTS = (
    PairwiseOnlineVariant("ft_current"),
    PairwiseOnlineVariant("ft_lr1e4_e20", learning_rate=1e-4),
    PairwiseOnlineVariant("ft_lr2p5e4_e20", learning_rate=2.5e-4),
    PairwiseOnlineVariant("ft_lr2p5e4_e10", epochs=10, learning_rate=2.5e-4),
    PairwiseOnlineVariant("ft_lr5e4_e10", epochs=10),
    PairwiseOnlineVariant("ft_lr1e3_e10", epochs=10, learning_rate=1e-3),
    PairwiseOnlineVariant("ft_latest_e20", history_mode="latest"),
    PairwiseOnlineVariant("ft_latest_e10", history_mode="latest", epochs=10),
    PairwiseOnlineVariant(
        "ft_latest_lr2p5e4_e10",
        history_mode="latest",
        epochs=10,
        learning_rate=2.5e-4,
    ),
    PairwiseOnlineVariant(
        "ft_reset_cumulative_e20",
        initialization="base",
    ),
    PairwiseOnlineVariant(
        "ft_reset_cumulative_e10",
        initialization="base",
        epochs=10,
    ),
    PairwiseOnlineVariant("ft_replay0", replay_weight=0.0),
    PairwiseOnlineVariant("ft_replay1", replay_weight=1.0),
    PairwiseOnlineVariant("ft_replay2", replay_weight=2.0),
    PairwiseOnlineVariant("ft_replay10cases", replay_cases=10),
    PairwiseOnlineVariant("ft_replay30cases", replay_cases=30),
    PairwiseOnlineVariant("ft_replay40cases", replay_cases=40),
    PairwiseOnlineVariant("ft_replay50cases", replay_cases=50),
    PairwiseOnlineVariant("ft_replay60cases", replay_cases=60),
    PairwiseOnlineVariant("ft_replay90cases", replay_cases=90),
    PairwiseOnlineVariant(
        "ft_replay40_w0p25",
        replay_cases=40,
        replay_weight=0.25,
    ),
    PairwiseOnlineVariant(
        "ft_replay40_w0p75",
        replay_cases=40,
        replay_weight=0.75,
    ),
    PairwiseOnlineVariant(
        "ft_replay40_w1",
        replay_cases=40,
        replay_weight=1.0,
    ),
    PairwiseOnlineVariant(
        "ft_replay40_e10",
        replay_cases=40,
        epochs=10,
    ),
    PairwiseOnlineVariant(
        "ft_replay40_lr1e3_e10",
        replay_cases=40,
        epochs=10,
        learning_rate=1e-3,
    ),
    PairwiseOnlineVariant(
        "ft_replay40_lr2p5e4_e20",
        replay_cases=40,
        learning_rate=2.5e-4,
    ),
)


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


def run_pairwise_online_sweep(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    split_seeds: list[int],
    variants: tuple[PairwiseOnlineVariant, ...] = VARIANTS,
    split_seed_offset: int = 2000,
    adapt_cases: int = 15,
    heldout_cases: int = 10,
    learn_steps: list[int] | None = None,
    base_epochs: int = 5,
    seed: int = 17,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate online pairwise update schedules on identical case splits."""
    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if not learn_steps or learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    if max(learn_steps) > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")
    names = [variant.name for variant in variants]
    if len(names) != len(set(names)):
        raise ValueError("variant names must be unique")
    for variant in variants:
        if variant.history_mode not in {"cumulative", "latest"}:
            raise ValueError(f"unsupported history_mode: {variant.history_mode}")
        if variant.initialization not in {"continue", "base"}:
            raise ValueError(
                f"unsupported initialization: {variant.initialization}"
            )

    shifted_keys = shifted_frame["case_key"].astype(str).drop_duplicates().tolist()
    if adapt_cases + heldout_cases > len(shifted_keys):
        raise ValueError("adapt_cases + heldout_cases exceeds shifted cases")

    features = tuple(CURATED_RERANKER_FEATURE_COLUMNS)
    base_config = PairwiseRankerConfig(
        feature_columns=features,
        hidden_dim=32,
        epochs=base_epochs,
        seed=seed,
    )
    base_result = train_pairwise_reranker(
        original_frame.reset_index(drop=True),
        config=base_config,
    )
    base_model = base_result["model"]

    run_rows: list[dict[str, Any]] = []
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

        for variant in variants:
            current_model = base_model
            completed_step = 0
            for learned_cases in learn_steps:
                if learned_cases > completed_step:
                    selected_keys = (
                        adapt_keys[completed_step:learned_cases]
                        if variant.history_mode == "latest"
                        else adapt_keys[:learned_cases]
                    )
                    shifted_training_frame = _frame_for_case_keys(
                        shifted_frame,
                        selected_keys,
                    )
                    replay_frame = _sample_original_replay(
                        original_frame,
                        case_count=variant.replay_cases,
                        seed=split_seed_offset
                        + int(split_seed) * 1000
                        + int(learned_cases),
                    )
                    update_config = PairwiseRankerConfig(
                        feature_columns=features,
                        hidden_dim=32,
                        epochs=variant.epochs,
                        learning_rate=variant.learning_rate,
                        seed=seed,
                    )
                    update = fine_tune_pairwise_reranker(
                        (
                            current_model
                            if variant.initialization == "continue"
                            else base_model
                        ),
                        shifted_training_frame,
                        config=update_config,
                        original_replay_frame=replay_frame,
                        replay_weight=variant.replay_weight,
                    )
                    current_model = update["model"]
                    update_rows.append(
                        {
                            "method": variant.name,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **{
                                key: value
                                for key, value in update.items()
                                if key != "model"
                                and isinstance(
                                    value,
                                    (int, float, np.integer, np.floating),
                                )
                            },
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
                for evaluation_split, evaluation_frame in evaluations.items():
                    records = _case_records_for_model(
                        evaluation_frame,
                        current_model,
                        evaluation_split=evaluation_split,
                        heldout_group=f"seed_{split_seed}",
                    )
                    run_rows.append(
                        {
                            "method": variant.name,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            "evaluation_split": evaluation_split,
                            **_summarize_case_records(records),
                        }
                    )

    runs = pd.DataFrame(run_rows)
    aggregate = _aggregate(runs)
    summary = {
        "protocol": "pairwise_online_update_sweep",
        "split_seeds": [int(value) for value in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(value) for value in learn_steps],
        "base_config": asdict(base_config),
        "variants": [asdict(variant) for variant in variants],
        "splits": split_rows,
        "base_train": {
            key: value for key, value in base_result.items() if key != "model"
        },
    }
    return summary, runs, aggregate, pd.DataFrame(update_rows)


def _parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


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
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--variant-names",
        default="",
        help="Comma-separated subset of built-in variants; default runs all.",
    )
    args = parser.parse_args(argv)

    variants_by_name = {variant.name: variant for variant in VARIANTS}
    selected_names = [
        value.strip()
        for value in args.variant_names.split(",")
        if value.strip()
    ]
    unknown_names = sorted(set(selected_names) - set(variants_by_name))
    if unknown_names:
        parser.error(f"unknown variant names: {','.join(unknown_names)}")
    selected_variants = (
        tuple(variants_by_name[name] for name in selected_names)
        if selected_names
        else VARIANTS
    )
    summary, runs, aggregate, updates = run_pairwise_online_sweep(
        original_frame=pd.read_csv(args.original_frame),
        shifted_frame=pd.read_csv(args.shifted_frame),
        split_seeds=_parse_int_list(args.split_seeds),
        variants=selected_variants,
        adapt_cases=args.adapt_cases,
        heldout_cases=args.heldout_cases,
        learn_steps=_parse_int_list(args.learn_steps),
        base_epochs=args.base_epochs,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": args.output_dir / "pairwise_online_sweep_summary.json",
        "runs": args.output_dir / "pairwise_online_sweep_runs.csv",
        "aggregate": args.output_dir / "pairwise_online_sweep_aggregate.csv",
        "updates": args.output_dir / "pairwise_online_sweep_updates.csv",
    }
    runs.to_csv(paths["runs"], index=False)
    aggregate.to_csv(paths["aggregate"], index=False)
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
