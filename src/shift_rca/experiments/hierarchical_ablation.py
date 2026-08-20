"""Ablate the hierarchical RCA ranker under a fixed online protocol."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.experiments.encoder_structures import _aggregate, _numeric_metadata
from shift_rca.models.hierarchical import (
    GraphRankerConfig,
    fine_tune_graph_ranker,
    graph_parameter_count,
    train_graph_ranker,
)
from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.adaptation.residual import (
    _case_records_for_model,
    _frame_for_case_keys,
    _sample_original_replay,
    _summarize_case_records,
)
from shift_rca.features.graph_inputs import TOPOLOGY_GRAPH_COLUMN
from shift_rca.features.graph_inputs import append_topology_graph_inputs


@dataclass(frozen=True)
class AblationVariant:
    """One controlled change relative to the complete hierarchical model."""

    removed_component: str
    config_overrides: dict[str, Any]
    replay_cases: int = 60


UNIFORM_PAIR_WEIGHTS = {
    "same_service": 1.0,
    "propagated_latency": 1.0,
    "other": 1.0,
}

DEFAULT_ABLATION_NAMES = (
    "full",
    "minus_mean_pool",
    "minus_max_pool",
    "minus_service_encoder",
    "minus_service_context",
    "minus_global_context",
    "minus_candidate_context",
    "minus_presence",
    "candidate_only",
    "uniform_pair_weights",
    "listwise_loss",
    "no_replay",
)


ABLATION_VARIANTS: dict[str, AblationVariant] = {
    "full": AblationVariant("none", {}),
    "minus_mean_pool": AblationVariant(
        "service mean pooling",
        {"service_pooling": "max"},
    ),
    "minus_max_pool": AblationVariant(
        "service max pooling",
        {"service_pooling": "mean"},
    ),
    "minus_service_encoder": AblationVariant(
        "two service residual layers",
        {"graph_layers": 0},
    ),
    "minus_service_context": AblationVariant(
        "candidate-local service context",
        {"include_service_context": False},
    ),
    "minus_global_context": AblationVariant(
        "case-level global context",
        {"include_global_context": False},
    ),
    "minus_candidate_context": AblationVariant(
        "candidate embedding shortcut",
        {"include_candidate_context": False},
    ),
    "minus_presence": AblationVariant(
        "service presence indicator",
        {"include_presence_feature": False},
    ),
    "candidate_only": AblationVariant(
        "complete service hierarchy",
        {
            "graph_layers": 0,
            "include_service_context": False,
            "include_global_context": False,
        },
    ),
    "uniform_pair_weights": AblationVariant(
        "hard-pair category weights",
        {"pair_weights": UNIFORM_PAIR_WEIGHTS},
    ),
    "listwise_loss": AblationVariant(
        "pairwise margin objective",
        {"training_loss": "listwise"},
    ),
    "no_replay": AblationVariant(
        "original-environment replay",
        {},
        replay_cases=0,
    ),
    "topology_branch": AblationVariant(
        "none; adds label-free topology branch",
        {
            "include_topology_branch": True,
            "topology_hidden_dim": 8,
        },
    ),
}


def _strict_candidate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared[TOPOLOGY_GRAPH_COLUMN] = "{}"
    return prepared


def _config(
    variant: AblationVariant,
    *,
    epochs: int,
    learning_rate: float,
    seed: int,
) -> GraphRankerConfig:
    values: dict[str, Any] = {
        "graph_mode": "no_edges",
        "feature_columns": CURATED_RERANKER_FEATURE_COLUMNS,
        "hidden_dim": 16,
        "graph_layers": 2,
        "service_pooling": "mean_max",
        "include_presence_feature": True,
        "include_candidate_context": True,
        "include_service_context": True,
        "include_global_context": True,
        "include_trace_nodes": False,
        "training_loss": "pairwise",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
    }
    values.update(variant.config_overrides)
    return GraphRankerConfig(**values)


def _paired_deltas(
    runs: pd.DataFrame,
    *,
    final_step: int,
) -> pd.DataFrame:
    final = runs[runs["learned_shift_cases"] == final_step].copy()
    final["metric_avg135"] = final[
        ["metric_top1", "metric_top3", "metric_top5"]
    ].mean(axis=1)
    baseline = final[final["method"] == "full"].copy()
    baseline = baseline.rename(
        columns={
            column: f"full_{column}"
            for column in (
                "metric_top1",
                "metric_top3",
                "metric_top5",
                "metric_avg5",
                "metric_avg135",
            )
        }
    )
    merged = final.merge(
        baseline[
            [
                "split_seed",
                "evaluation_split",
                "full_metric_top1",
                "full_metric_top3",
                "full_metric_top5",
                "full_metric_avg5",
                "full_metric_avg135",
            ]
        ],
        on=["split_seed", "evaluation_split"],
        how="left",
        validate="many_to_one",
    )
    for metric in ("top1", "top3", "top5", "avg5", "avg135"):
        merged[f"delta_{metric}"] = (
            merged[f"metric_{metric}"] - merged[f"full_metric_{metric}"]
        )

    rows = []
    for (method, evaluation_split), group in merged.groupby(
        ["method", "evaluation_split"],
        sort=True,
    ):
        delta = group["delta_avg5"].to_numpy(dtype=float)
        rows.append(
            {
                "method": method,
                "removed_component": ABLATION_VARIANTS[
                    str(method)
                ].removed_component,
                "evaluation_split": evaluation_split,
                "learned_shift_cases": int(final_step),
                "seeds": int(group["split_seed"].nunique()),
                "metric_top1_mean": float(group["metric_top1"].mean()),
                "metric_top3_mean": float(group["metric_top3"].mean()),
                "metric_top5_mean": float(group["metric_top5"].mean()),
                "metric_avg5_mean": float(group["metric_avg5"].mean()),
                "metric_avg135_mean": float(group["metric_avg135"].mean()),
                "delta_top1_vs_full": float(group["delta_top1"].mean()),
                "delta_top3_vs_full": float(group["delta_top3"].mean()),
                "delta_top5_vs_full": float(group["delta_top5"].mean()),
                "delta_avg5_vs_full": float(delta.mean()),
                "delta_avg135_vs_full": float(
                    group["delta_avg135"].mean()
                ),
                "wins_vs_full": int((delta > 1e-12).sum()),
                "ties_vs_full": int((np.abs(delta) <= 1e-12).sum()),
                "losses_vs_full": int((delta < -1e-12).sum()),
            }
        )
    return pd.DataFrame(rows)


def run_hierarchical_ablation_experiment(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    dataset: str,
    split_seeds: list[int],
    ablation_names: tuple[str, ...] = DEFAULT_ABLATION_NAMES,
    original_graph_root: Path | None = None,
    shifted_graph_root: Path | None = None,
    split_seed_offset: int = 2000,
    adapt_cases: int = 15,
    heldout_cases: int = 10,
    learn_steps: list[int] | None = None,
    base_epochs: int = 5,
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
    pd.DataFrame,
]:
    """Run all component controls on identical stream and holdout cases."""
    unknown = sorted(set(ablation_names) - set(ABLATION_VARIANTS))
    if unknown:
        raise ValueError(f"unknown ablation variants: {unknown}")
    if "full" not in ablation_names:
        raise ValueError("ablation_names must include full")
    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if not learn_steps or learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    if max(learn_steps) > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")

    uses_topology_branch = "topology_branch" in ablation_names
    graph_stats = None
    shifted_graph_stats = None
    if uses_topology_branch:
        if original_graph_root is None:
            raise ValueError(
                "original_graph_root is required for topology_branch"
            )
        original, graph_stats = append_topology_graph_inputs(
            original_frame,
            graph_root=Path(original_graph_root),
        )
        shifted, shifted_graph_stats = append_topology_graph_inputs(
            shifted_frame,
            graph_root=Path(shifted_graph_root or original_graph_root),
        )
    else:
        original = _strict_candidate_frame(original_frame)
        shifted = _strict_candidate_frame(shifted_frame)
    original_keys = set(original["case_key"].astype(str))
    shifted_keys = shifted["case_key"].astype(str).drop_duplicates().tolist()
    if set(shifted_keys) != original_keys:
        raise ValueError("original and shifted frames must contain the same cases")
    if adapt_cases + heldout_cases > len(shifted_keys):
        raise ValueError("adapt_cases + heldout_cases exceeds shifted cases")

    variants = {
        name: ABLATION_VARIANTS[name]
        for name in ablation_names
    }
    base_configs = {
        name: _config(
            variant,
            epochs=base_epochs,
            learning_rate=1e-3,
            seed=seed,
        )
        for name, variant in variants.items()
    }
    update_configs = {
        name: _config(
            variant,
            epochs=update_epochs,
            learning_rate=5e-4,
            seed=seed,
        )
        for name, variant in variants.items()
    }

    base_models = {}
    base_train = {}
    parameter_counts = {}
    for name, config in base_configs.items():
        trained = train_graph_ranker(original.reset_index(drop=True), config)
        base_models[name] = trained["model"]
        base_train[name] = _numeric_metadata(trained)
        parameter_counts[name] = graph_parameter_count(config)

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
                cumulative = _frame_for_case_keys(
                    shifted,
                    adapt_keys[:learned_cases],
                )
                sampled_replay = _sample_original_replay(
                    original,
                    case_count=replay_cases,
                    seed=(
                        split_seed_offset
                        + int(split_seed) * 1000
                        + int(learned_cases)
                    ),
                )
                for name, variant in variants.items():
                    variant_replay = min(variant.replay_cases, replay_cases)
                    replay = (
                        sampled_replay
                        if variant_replay > 0
                        else original.iloc[0:0].copy()
                    )
                    updated = fine_tune_graph_ranker(
                        current_models[name],
                        cumulative,
                        config=update_configs[name],
                        original_replay_frame=replay,
                        replay_weight=replay_weight,
                    )
                    current_models[name] = updated["model"]
                    update_rows.append(
                        {
                            "dataset": dataset,
                            "method": name,
                            "removed_component": variant.removed_component,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **_numeric_metadata(updated),
                        }
                    )
                completed_step = learned_cases

            evaluations = {
                "shifted_holdout": _frame_for_case_keys(
                    shifted,
                    holdout_keys,
                ),
                "original_counterpart": _frame_for_case_keys(
                    original,
                    holdout_keys,
                ),
            }
            for name, model in current_models.items():
                for evaluation_split, evaluation_frame in evaluations.items():
                    records = _case_records_for_model(
                        evaluation_frame,
                        model,
                        evaluation_split=evaluation_split,
                        heldout_group=f"seed_{split_seed}",
                    )
                    run_rows.append(
                        {
                            "dataset": dataset,
                            "method": name,
                            "removed_component": variants[
                                name
                            ].removed_component,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            "evaluation_split": evaluation_split,
                            **_summarize_case_records(records),
                        }
                    )
                    case_rows.extend(
                        {
                            "dataset": dataset,
                            "method": name,
                            "removed_component": variants[
                                name
                            ].removed_component,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **record,
                        }
                        for record in records
                    )

    runs = pd.DataFrame(run_rows)
    cases = pd.DataFrame(case_rows)
    updates = pd.DataFrame(update_rows)
    aggregate = _aggregate(runs)
    avg5 = (
        runs.groupby(
            ["method", "evaluation_split", "learned_shift_cases"],
            sort=True,
        )["metric_avg5"]
        .agg(metric_avg5_mean="mean", metric_avg5_std="std")
        .reset_index()
    )
    avg5["metric_avg5_std"] = avg5["metric_avg5_std"].fillna(0.0)
    aggregate = aggregate.merge(
        avg5,
        on=["method", "evaluation_split", "learned_shift_cases"],
        how="left",
        validate="one_to_one",
    )
    aggregate.insert(0, "dataset", dataset)
    deltas = _paired_deltas(runs, final_step=max(learn_steps))
    deltas.insert(0, "dataset", dataset)
    summary = {
        "protocol": "hierarchical_component_ablation",
        "dataset": dataset,
        "strict_trace_free": not uses_topology_branch,
        "topology_branch_enabled": uses_topology_branch,
        "graph_stats": graph_stats,
        "shifted_graph_stats": shifted_graph_stats,
        "split_seeds": [int(value) for value in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(value) for value in learn_steps],
        "replay_cases": int(replay_cases),
        "replay_weight": float(replay_weight),
        "parameter_counts": parameter_counts,
        "variants": {
            name: asdict(variant) for name, variant in variants.items()
        },
        "base_configs": {
            name: asdict(config) for name, config in base_configs.items()
        },
        "update_configs": {
            name: asdict(config) for name, config in update_configs.items()
        },
        "base_train": base_train,
        "splits": split_rows,
    }
    return summary, runs, aggregate, cases, updates, deltas


def _parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def _parse_names(raw: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in raw.split(",") if value.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-frame", type=Path, required=True)
    parser.add_argument("--shifted-frame", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--original-graph-root", type=Path, default=None)
    parser.add_argument("--shifted-graph-root", type=Path, default=None)
    parser.add_argument("--split-seeds", default="40,41,42,43,44")
    parser.add_argument("--learn-steps", default="0,5,10,15")
    parser.add_argument("--adapt-cases", type=int, default=15)
    parser.add_argument("--heldout-cases", type=int, default=10)
    parser.add_argument("--base-epochs", type=int, default=5)
    parser.add_argument("--update-epochs", type=int, default=20)
    parser.add_argument("--replay-cases", type=int, default=60)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--variants", default=",".join(DEFAULT_ABLATION_NAMES))
    args = parser.parse_args(argv)

    summary, runs, aggregate, cases, updates, deltas = (
        run_hierarchical_ablation_experiment(
            original_frame=pd.read_csv(args.original_frame),
            shifted_frame=pd.read_csv(args.shifted_frame),
            dataset=args.dataset,
            original_graph_root=args.original_graph_root,
            shifted_graph_root=args.shifted_graph_root,
            split_seeds=_parse_int_list(args.split_seeds),
            ablation_names=_parse_names(args.variants),
            adapt_cases=args.adapt_cases,
            heldout_cases=args.heldout_cases,
            learn_steps=_parse_int_list(args.learn_steps),
            base_epochs=args.base_epochs,
            update_epochs=args.update_epochs,
            replay_cases=args.replay_cases,
            replay_weight=args.replay_weight,
            seed=args.seed,
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": args.output_dir / "ablation_summary.json",
        "runs": args.output_dir / "ablation_runs.csv",
        "aggregate": args.output_dir / "ablation_aggregate.csv",
        "case_records": args.output_dir / "ablation_case_records.csv",
        "updates": args.output_dir / "ablation_updates.csv",
        "deltas": args.output_dir / "ablation_deltas.csv",
    }
    runs.to_csv(paths["runs"], index=False)
    aggregate.to_csv(paths["aggregate"], index=False)
    cases.to_csv(paths["case_records"], index=False)
    updates.to_csv(paths["updates"], index=False)
    deltas.to_csv(paths["deltas"], index=False)
    summary["outputs"] = {
        key: str(value) for key, value in paths.items() if key != "summary"
    }
    paths["summary"].write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    shifted = deltas[deltas["evaluation_split"] == "shifted_holdout"]
    print(
        shifted.sort_values("metric_avg5_mean", ascending=False)[
            [
                "method",
                "metric_top1_mean",
                "metric_top3_mean",
                "metric_top5_mean",
                "metric_avg5_mean",
                "metric_avg135_mean",
                "delta_avg5_vs_full",
                "delta_avg135_vs_full",
                "wins_vs_full",
                "ties_vs_full",
                "losses_vs_full",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
