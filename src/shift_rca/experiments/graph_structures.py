"""Compare hierarchical and directed-graph rankers under online adaptation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from shift_rca.experiments.encoder_structures import (
    _aggregate,
    _numeric_metadata,
    run_encoder_structure_experiment,
)
from shift_rca.models.hierarchical import (
    GRAPH_MODES,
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
from shift_rca.features.graph_inputs import append_topology_graph_inputs


def _graph_method(mode: str) -> str:
    return f"directed_graphsage_{mode}_replay60"


def run_graph_structure_experiment(
    *,
    original_frame: pd.DataFrame,
    shifted_frame: pd.DataFrame,
    graph_root: Path,
    split_seeds: list[int],
    graph_modes: tuple[str, ...] = GRAPH_MODES,
    include_baselines: bool = True,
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
]:
    """Run topology-aware and control models under one online protocol."""
    unknown = sorted(set(graph_modes) - set(GRAPH_MODES))
    if unknown:
        raise ValueError(f"unknown graph modes: {unknown}")
    if not graph_modes:
        raise ValueError("graph_modes cannot be empty")
    learn_steps = sorted(set(learn_steps or [0, 5, 10, 15]))
    if not learn_steps or learn_steps[0] != 0:
        learn_steps = [0] + learn_steps
    if max(learn_steps) > adapt_cases:
        raise ValueError("learn_steps cannot exceed adapt_cases")

    original_graph, graph_stats = append_topology_graph_inputs(
        original_frame,
        graph_root=graph_root,
    )
    shifted_graph, shifted_graph_stats = append_topology_graph_inputs(
        shifted_frame,
        graph_root=graph_root,
    )
    run_frames: list[pd.DataFrame] = []
    case_frames: list[pd.DataFrame] = []
    update_frames: list[pd.DataFrame] = []
    baseline_summary: dict[str, Any] | None = None
    if include_baselines:
        (
            baseline_summary,
            baseline_runs,
            _,
            baseline_cases,
            baseline_updates,
        ) = run_encoder_structure_experiment(
            original_frame=original_graph,
            shifted_frame=shifted_graph,
            split_seeds=split_seeds,
            encoder_architectures=("set_transformer",),
            include_mlp=True,
            split_seed_offset=split_seed_offset,
            adapt_cases=adapt_cases,
            heldout_cases=heldout_cases,
            learn_steps=learn_steps,
            base_epochs=base_epochs,
            set_encoder_base_epochs=base_epochs,
            update_epochs=update_epochs,
            replay_cases=replay_cases,
            replay_weight=replay_weight,
            seed=seed,
        )
        run_frames.append(baseline_runs)
        case_frames.append(baseline_cases)
        update_frames.append(baseline_updates)

    base_configs = {
        mode: GraphRankerConfig(
            graph_mode=mode,
            feature_columns=CURATED_RERANKER_FEATURE_COLUMNS,
            hidden_dim=16,
            graph_layers=2,
            epochs=base_epochs,
            learning_rate=1e-3,
            seed=seed,
        )
        for mode in graph_modes
    }
    update_configs = {
        mode: GraphRankerConfig(
            graph_mode=mode,
            feature_columns=CURATED_RERANKER_FEATURE_COLUMNS,
            hidden_dim=16,
            graph_layers=2,
            epochs=update_epochs,
            learning_rate=5e-4,
            seed=seed,
        )
        for mode in graph_modes
    }
    base_models: dict[str, Any] = {}
    base_train: dict[str, Any] = {}
    parameter_counts: dict[str, int] = {}
    for mode, config in base_configs.items():
        method = _graph_method(mode)
        trained = train_graph_ranker(
            original_graph.reset_index(drop=True),
            config,
        )
        base_models[method] = trained["model"]
        base_train[method] = _numeric_metadata(trained)
        parameter_counts[method] = graph_parameter_count(config)

    graph_run_rows: list[dict[str, Any]] = []
    graph_case_rows: list[dict[str, Any]] = []
    graph_update_rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    shifted_keys = (
        shifted_graph["case_key"].astype(str).drop_duplicates().tolist()
    )
    if adapt_cases + heldout_cases > len(shifted_keys):
        raise ValueError("adapt_cases + heldout_cases exceeds shifted cases")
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
                    shifted_graph,
                    adapt_keys[:learned_cases],
                )
                replay = _sample_original_replay(
                    original_graph,
                    case_count=replay_cases,
                    seed=(
                        split_seed_offset
                        + int(split_seed) * 1000
                        + int(learned_cases)
                    ),
                )
                for method, current_model in list(current_models.items()):
                    mode = method.removeprefix(
                        "directed_graphsage_"
                    ).removesuffix("_replay60")
                    updated = fine_tune_graph_ranker(
                        current_model,
                        cumulative,
                        config=update_configs[mode],
                        original_replay_frame=replay,
                        replay_weight=replay_weight,
                    )
                    current_models[method] = updated["model"]
                    graph_update_rows.append(
                        {
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **_numeric_metadata(updated),
                        }
                    )
                completed_step = learned_cases

            evaluations = {
                "shifted_holdout": _frame_for_case_keys(
                    shifted_graph,
                    holdout_keys,
                ),
                "original_counterpart": _frame_for_case_keys(
                    original_graph,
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
                    graph_run_rows.append(
                        {
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            "evaluation_split": evaluation_split,
                            **_summarize_case_records(records),
                        }
                    )
                    graph_case_rows.extend(
                        {
                            "method": method,
                            "split_seed": int(split_seed),
                            "learned_shift_cases": int(learned_cases),
                            **record,
                        }
                        for record in records
                    )
    run_frames.append(pd.DataFrame(graph_run_rows))
    case_frames.append(pd.DataFrame(graph_case_rows))
    update_frames.append(pd.DataFrame(graph_update_rows))
    runs = pd.concat(run_frames, ignore_index=True)
    cases = pd.concat(case_frames, ignore_index=True)
    updates = pd.concat(update_frames, ignore_index=True)
    aggregate = _aggregate(runs)
    summary = {
        "protocol": "directed_graphsage_replay60_comparison",
        "split_seeds": [int(value) for value in split_seeds],
        "split_seed_offset": int(split_seed_offset),
        "adapt_cases": int(adapt_cases),
        "heldout_cases": int(heldout_cases),
        "learn_steps": [int(value) for value in learn_steps],
        "replay_cases": int(replay_cases),
        "replay_weight": float(replay_weight),
        "graph_stats": graph_stats,
        "shifted_graph_stats": shifted_graph_stats,
        "parameter_counts": parameter_counts,
        "graph_base_configs": {
            mode: asdict(config) for mode, config in base_configs.items()
        },
        "graph_update_configs": {
            mode: asdict(config) for mode, config in update_configs.items()
        },
        "graph_base_train": base_train,
        "baseline_summary": baseline_summary,
        "splits": split_rows,
    }
    return summary, runs, aggregate, cases, updates


def _parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def _parse_modes(raw: str) -> tuple[str, ...]:
    return tuple(value.strip() for value in raw.split(",") if value.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-frame", type=Path, required=True)
    parser.add_argument("--shifted-frame", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seeds", default="0,1,2,3,4")
    parser.add_argument("--learn-steps", default="0,5,10,15")
    parser.add_argument("--adapt-cases", type=int, default=15)
    parser.add_argument("--heldout-cases", type=int, default=10)
    parser.add_argument("--base-epochs", type=int, default=5)
    parser.add_argument("--update-epochs", type=int, default=20)
    parser.add_argument("--replay-cases", type=int, default=60)
    parser.add_argument("--replay-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--graph-modes", default=",".join(GRAPH_MODES))
    parser.add_argument("--exclude-baselines", action="store_true")
    args = parser.parse_args(argv)

    summary, runs, aggregate, cases, updates = (
        run_graph_structure_experiment(
            original_frame=pd.read_csv(args.original_frame),
            shifted_frame=pd.read_csv(args.shifted_frame),
            graph_root=args.graph_root,
            split_seeds=_parse_int_list(args.split_seeds),
            graph_modes=_parse_modes(args.graph_modes),
            include_baselines=not args.exclude_baselines,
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
        "summary": args.output_dir / "graph_structure_summary.json",
        "runs": args.output_dir / "graph_structure_runs.csv",
        "aggregate": args.output_dir / "graph_structure_aggregate.csv",
        "case_records": args.output_dir / "graph_structure_case_records.csv",
        "updates": args.output_dir / "graph_structure_updates.csv",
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
