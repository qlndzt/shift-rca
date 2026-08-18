"""Compare advanced online RCA adaptation methods on held-out shifted cases."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.adaptation.advanced import (
    HardNegativeConfig,
    ScoreFusionModel,
    fine_tune_hard_negative_ranker,
    select_score_fusion,
)
from shift_rca.data.shifts import ScoreColumnModel
from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.adaptation.residual import (
    ResidualAdapterConfig,
    _case_records_for_model,
    _frame_for_case_keys,
    _sample_original_replay,
    _summarize_case_records,
    alpha_for_labeled_cases,
    initialize_residual_adapter,
    train_residual_pairwise_adapter,
)
from shift_rca.models.pairwise import (
    PairwiseRankerConfig,
    fine_tune_pairwise_reranker,
    train_pairwise_reranker,
)


HARD_NEGATIVE_VARIANTS = {
    "hard_ranknet_k8": {"loss_type": "ranknet", "hard_negatives_per_case": 8, "learning_rate": 5e-4},
    "hard_ranknet_k24": {"loss_type": "ranknet", "hard_negatives_per_case": 24, "learning_rate": 5e-4},
    "hard_ranknet_k48": {"loss_type": "ranknet", "hard_negatives_per_case": 48, "learning_rate": 5e-4},
    "hard_ranknet_k24_lr1e3": {
        "loss_type": "ranknet",
        "hard_negatives_per_case": 24,
        "learning_rate": 1e-3,
    },
    "hard_hinge_k24": {"loss_type": "hinge", "hard_negatives_per_case": 24, "learning_rate": 5e-4},
}
FUSION_MODES = ("rank", "zscore", "rrf")
FUSION_FT_WEIGHTS = (0.5, 0.65, 0.8)
ADAPTIVE_FUSION_OPTIONS = (
    ("rank", "top135"),
    ("zscore", "top135"),
    ("zscore", "pairwise"),
)
SNAPSHOT_CURRENT_WEIGHTS = (0.5, 0.7)
PREQUENTIAL_SCORE_COLUMNS = (
    "_prequential_ft_score",
    "_prequential_residual_score",
    "_prequential_previous_ft_score",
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


def _hard_configs(
    *,
    feature_columns: tuple[str, ...],
    epochs: int,
    seed: int,
) -> dict[str, HardNegativeConfig]:
    return {
        name: HardNegativeConfig(
            feature_columns=feature_columns,
            epochs=epochs,
            seed=seed,
            **options,
        )
        for name, options in HARD_NEGATIVE_VARIANTS.items()
    }


def run_advanced_online_experiment(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    split_seeds: list[int],
    split_seed_offset: int = 2000,
    adapt_cases: int = 15,
    heldout_cases: int = 10,
    learn_steps: list[int] | None = None,
    base_epochs: int = 5,
    update_epochs: int = 20,
    original_replay_cases: int = 20,
    replay_weight: float = 0.5,
    seed: int = 17,
) -> tuple[
    dict[str, Any],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Evaluate hard-negative learning and FT/residual score fusion."""
    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if not learn_steps or learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    if max(learn_steps) > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")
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
    fine_tune_config = PairwiseRankerConfig(
        feature_columns=features,
        hidden_dim=32,
        epochs=update_epochs,
        learning_rate=5e-4,
        seed=seed,
    )
    residual_config = ResidualAdapterConfig(
        feature_columns=features,
        adapter_arch="mlp",
        hidden_dim=16,
        epochs_per_update=update_epochs,
        learning_rate=5e-3,
        original_consistency_weight=0.05,
        seed=seed,
    )
    hard_configs = _hard_configs(
        feature_columns=features,
        epochs=update_epochs,
        seed=seed,
    )
    base_result = train_pairwise_reranker(
        original_frame.reset_index(drop=True),
        config=base_config,
    )
    base_model = base_result["model"]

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
        fine_tuned = base_model
        previous_fine_tuned = base_model
        residual = initialize_residual_adapter(
            base_model=base_model,
            normalization_frame=original_frame,
            config=residual_config,
            alpha=0.0,
        )
        hard_models = {name: base_model for name in hard_configs}
        completed_step = 0
        cumulative_frame = shifted_frame.iloc[0:0].copy()
        fusion_evidence_frames: list[pd.DataFrame] = []

        for learned_cases in learn_steps:
            if learned_cases > completed_step:
                new_frame = _frame_for_case_keys(
                    shifted_frame,
                    adapt_keys[completed_step:learned_cases],
                ).copy()
                new_frame[PREQUENTIAL_SCORE_COLUMNS[0]] = fine_tuned.score_frame(
                    new_frame
                )
                new_frame[PREQUENTIAL_SCORE_COLUMNS[1]] = residual.score_frame(
                    new_frame
                )
                new_frame[
                    PREQUENTIAL_SCORE_COLUMNS[2]
                ] = previous_fine_tuned.score_frame(new_frame)
                fusion_evidence_frames.append(new_frame)
                cumulative_keys = adapt_keys[:learned_cases]
                cumulative_frame = _frame_for_case_keys(
                    shifted_frame,
                    cumulative_keys,
                )
                replay_frame = _sample_original_replay(
                    original_frame,
                    case_count=original_replay_cases,
                    seed=split_seed_offset
                    + int(split_seed) * 1000
                    + int(learned_cases),
                )
                previous_fine_tuned = fine_tuned
                fine_update = fine_tune_pairwise_reranker(
                    fine_tuned,
                    cumulative_frame,
                    config=fine_tune_config,
                    original_replay_frame=replay_frame,
                    replay_weight=replay_weight,
                )
                fine_tuned = fine_update["model"]
                residual_update = train_residual_pairwise_adapter(
                    base_model=base_model,
                    shifted_labeled_frame=cumulative_frame,
                    config=residual_config,
                    original_replay_frame=replay_frame,
                    initial_adapter=residual,
                    normalization_frame=original_frame,
                    alpha=alpha_for_labeled_cases(
                        learned_cases,
                        residual_config,
                    ),
                )
                residual = residual_update["model"]
                for name, hard_config in hard_configs.items():
                    hard_update = fine_tune_hard_negative_ranker(
                        hard_models[name],
                        cumulative_frame,
                        config=hard_config,
                        original_replay_frame=replay_frame,
                        replay_weight=replay_weight,
                    )
                    hard_models[name] = hard_update["model"]
                    update_rows.append(
                        {
                            "method": name,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **{
                                key: value
                                for key, value in hard_update.items()
                                if key != "model"
                                and isinstance(
                                    value,
                                    (int, float, np.integer, np.floating),
                                )
                            },
                        }
                    )
                for name, update in (
                    ("pairwise_finetune_replay", fine_update),
                    ("mlp_residual", residual_update),
                ):
                    update_rows.append(
                        {
                            "method": name,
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

            models: dict[str, Any] = {
                "pairwise_finetune_replay": fine_tuned,
                "mlp_residual": residual,
                **hard_models,
            }
            for current_weight in SNAPSHOT_CURRENT_WEIGHTS:
                weight_label = int(round(100 * current_weight))
                models[
                    f"ft_snapshot_zscore_current{weight_label}"
                ] = ScoreFusionModel(
                    models=(fine_tuned, previous_fine_tuned),
                    weights=(current_weight, 1.0 - current_weight),
                    mode="zscore",
                )
            for mode in FUSION_MODES:
                for ft_weight in FUSION_FT_WEIGHTS:
                    weight_label = int(round(100 * ft_weight))
                    models[f"fusion_{mode}_ft{weight_label}"] = ScoreFusionModel(
                        models=(fine_tuned, residual),
                        weights=(ft_weight, 1.0 - ft_weight),
                        mode=mode,
                    )
            fusion_evidence = (
                pd.concat(fusion_evidence_frames, ignore_index=True)
                if fusion_evidence_frames
                else shifted_frame.iloc[0:0].copy()
            )
            for mode, objective in ADAPTIVE_FUSION_OPTIONS:
                method = f"prequential_fusion_{mode}_{objective}"
                selection = select_score_fusion(
                    models=(fine_tuned, residual),
                    selection_models=(
                        ScoreColumnModel(PREQUENTIAL_SCORE_COLUMNS[0]),
                        ScoreColumnModel(PREQUENTIAL_SCORE_COLUMNS[1]),
                    ),
                    labeled_frame=fusion_evidence,
                    mode=mode,
                    objective=objective,
                )
                models[method] = selection["model"]
                update_rows.append(
                    {
                        "method": method,
                        "split_seed": int(split_seed),
                        "learned_shift_cases": int(learned_cases),
                        **{
                            key: value
                            for key, value in selection.items()
                            if key != "model"
                        },
                    }
                )
            snapshot_selection = select_score_fusion(
                models=(fine_tuned, previous_fine_tuned),
                selection_models=(
                    ScoreColumnModel(PREQUENTIAL_SCORE_COLUMNS[0]),
                    ScoreColumnModel(PREQUENTIAL_SCORE_COLUMNS[2]),
                ),
                labeled_frame=fusion_evidence,
                mode="zscore",
                objective="top135",
                candidate_first_weights=(0.5, 0.7, 0.85, 1.0),
                default_first_weight=0.85,
            )
            snapshot_method = "prequential_snapshot_zscore_top135"
            models[snapshot_method] = snapshot_selection["model"]
            update_rows.append(
                {
                    "method": snapshot_method,
                    "split_seed": int(split_seed),
                    "learned_shift_cases": int(learned_cases),
                    **{
                        key: value
                        for key, value in snapshot_selection.items()
                        if key != "model"
                    },
                }
            )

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
            for method, model in models.items():
                for evaluation_split, evaluation_frame in evaluations.items():
                    records = _case_records_for_model(
                        evaluation_frame,
                        model,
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
    case_records = pd.DataFrame(case_rows)
    summary = {
        "protocol": "advanced_online_adaptation_comparison",
        "split_seeds": [int(value) for value in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(value) for value in learn_steps],
        "base_config": asdict(base_config),
        "fine_tune_config": asdict(fine_tune_config),
        "residual_config": asdict(residual_config),
        "hard_negative_configs": {
            name: asdict(config) for name, config in hard_configs.items()
        },
        "fusion_modes": list(FUSION_MODES),
        "fusion_ft_weights": list(FUSION_FT_WEIGHTS),
        "adaptive_fusion_options": [
            {"mode": mode, "objective": objective}
            for mode, objective in ADAPTIVE_FUSION_OPTIONS
        ],
        "snapshot_current_weights": list(SNAPSHOT_CURRENT_WEIGHTS),
        "splits": split_rows,
        "base_train": {
            key: value for key, value in base_result.items() if key != "model"
        },
    }
    return summary, runs, aggregate, case_records, pd.DataFrame(update_rows)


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
    parser.add_argument("--update-epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    summary, runs, aggregate, cases, updates = run_advanced_online_experiment(
        original_frame=pd.read_csv(args.original_frame),
        shifted_frame=pd.read_csv(args.shifted_frame),
        split_seeds=_parse_int_list(args.split_seeds),
        adapt_cases=args.adapt_cases,
        heldout_cases=args.heldout_cases,
        learn_steps=_parse_int_list(args.learn_steps),
        base_epochs=args.base_epochs,
        update_epochs=args.update_epochs,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": args.output_dir / "advanced_online_summary.json",
        "runs": args.output_dir / "advanced_online_runs.csv",
        "aggregate": args.output_dir / "advanced_online_aggregate.csv",
        "case_records": args.output_dir / "advanced_online_case_records.csv",
        "updates": args.output_dir / "advanced_online_updates.csv",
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
