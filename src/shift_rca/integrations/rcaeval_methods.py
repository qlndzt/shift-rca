"""Evaluate learned context-selector ranks through RCAEval's `main.py` path.

The learned selector needs dataset-level training, while RCAEval methods are
called one case at a time. This module bridges that mismatch by:

1. training the selector and writing a `case_key -> ranked metric names` cache;
2. replaying that cache with `main.py --method cached_context_selector`;
3. reading `main.py` result files and scoring them with RCAEval evaluators.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from RCAEval.benchmark.evaluation import Evaluator, ExactMatchEvaluator
from RCAEval.classes.graph import Node
from shift_rca.data.cases import export_exact_metric_training_dataset
from shift_rca.features.schema import CURATED_RERANKER_FEATURE_COLUMNS
from shift_rca.models.pairwise import PairwiseRankerConfig, train_pairwise_reranker
from RCAEval.utility import load_json


DATASET_ROOTS = {
    "re2-ob": "data/RE2/RE2-OB",
    "re2-ss": "data/RE2/RE2-SS",
    "re2-tt": "data/RE2/RE2-TT",
}
VARIANTS = ("base",)


def _root_metric_name(service: str, fault: str) -> str:
    metric_suffix = {"delay": "latency", "loss": "latency", "disk": "diskio"}.get(fault, fault)
    return f"{service}_{metric_suffix}"


def _root_metric_node(service: str, fault: str) -> Node:
    return Node(service, _root_metric_name(service, fault).split("_", 1)[1])


def _load_or_export_frame(
    *,
    dataset: str,
    dataset_root: Path,
    frame_dir: Path,
    skip_export: bool,
) -> pd.DataFrame:
    frame_path = frame_dir / f"{dataset}_exact_training_frame.csv"
    if skip_export and frame_path.exists():
        frame = pd.read_csv(frame_path)
    else:
        frame = export_exact_metric_training_dataset(
            dataset_root=dataset_root,
            output_path=frame_path,
            dataset=dataset,
        )
    if frame.empty:
        raise ValueError(f"no exact metric rows discovered for {dataset} under {dataset_root}")
    frame = frame.copy()
    frame["dataset_id"] = dataset
    frame["eval_case_key"] = frame["case_key"].astype(str)
    frame["case_key"] = dataset + "::" + frame["case_key"].astype(str)
    return frame


def _train_pairwise(frame: pd.DataFrame, *, epochs: int, seed: int) -> Any:
    config = PairwiseRankerConfig(
        feature_columns=CURATED_RERANKER_FEATURE_COLUMNS,
        epochs=epochs,
        seed=seed,
    )
    return train_pairwise_reranker(frame.reset_index(drop=True), config=config)["model"]


def _rank_case(case_rows: pd.DataFrame, model: Any) -> list[str]:
    scored = case_rows.copy()
    scored["learned_score"] = model.score_frame(scored)
    scored = scored.sort_values(
        by=["learned_score", "metric_final_score_heuristic", "metric"],
        ascending=[False, False, True],
    )
    return scored["metric"].astype(str).tolist()


def _rank_frame_by_case(frame: pd.DataFrame, model: Any) -> dict[str, list[str]]:
    ranks_by_case: dict[str, list[str]] = {}
    key_column = "eval_case_key" if "eval_case_key" in frame.columns else "case_key"
    for eval_case_key, case_rows in frame.groupby(key_column, sort=False):
        ranks_by_case[str(eval_case_key)] = _rank_case(case_rows.reset_index(drop=True), model)
    return ranks_by_case


def _write_rank_cache(
    *,
    output_path: Path,
    protocol: str,
    variant: str,
    dataset: str,
    ranks_by_case: dict[str, list[str]],
    metadata: dict[str, Any],
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": protocol,
        "variant": variant,
        "dataset": dataset,
        "case_count": len(ranks_by_case),
        "ranks_by_case": ranks_by_case,
        "metadata": metadata,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _build_frozen_transfer_caches(
    *,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    output_dir: Path,
    test_dataset: str,
    epochs: int,
    seed: int,
) -> dict[str, Path]:
    model = _train_pairwise(
        train_frame,
        epochs=epochs,
        seed=seed,
    )
    return {
        "base": _write_rank_cache(
            output_path=output_dir / "frozen_transfer_base_ranks.json",
            protocol="frozen_transfer",
            variant="base",
            dataset=test_dataset,
            ranks_by_case=_rank_frame_by_case(test_frame, model),
            metadata={"train_datasets": sorted(train_frame["dataset_id"].astype(str).unique().tolist())},
        )
    }


def _merge_rank_dicts(target: dict[str, list[str]], update: dict[str, list[str]]) -> None:
    overlap = set(target) & set(update)
    if overlap:
        raise ValueError(f"duplicate eval case keys in rank cache: {sorted(overlap)[:5]}")
    target.update(update)


def _build_leave_root_service_cv_caches(
    *,
    frame: pd.DataFrame,
    output_dir: Path,
    test_dataset: str,
    epochs: int,
    seed: int,
) -> dict[str, Path]:
    groups = frame["root_service"].astype(str)
    ranks_by_case: dict[str, list[str]] = {}

    for group_value in groups.drop_duplicates().tolist():
        train_metric = frame[groups != group_value].reset_index(drop=True)
        test_metric = frame[groups == group_value].reset_index(drop=True)
        model = _train_pairwise(train_metric, epochs=epochs, seed=seed)
        _merge_rank_dicts(ranks_by_case, _rank_frame_by_case(test_metric, model))

    return {
        "base": _write_rank_cache(
            output_path=output_dir / "leave_root_service_cv_base_ranks.json",
            protocol="leave_root_service_cv",
            variant="base",
            dataset=test_dataset,
            ranks_by_case=ranks_by_case,
            metadata={"cv_group": "root_service"},
        )
    }


def _dedupe_service_nodes(ranks: list[str]) -> list[Node]:
    old_s_ranks = [Node(item.split("_")[0].replace("-db", ""), "unknown") for item in ranks if "_" in item]
    if not old_s_ranks:
        return []
    return [old_s_ranks[0]] + [
        old_s_ranks[index]
        for index in range(1, len(old_s_ranks))
        if old_s_ranks[index] not in old_s_ranks[:index]
    ]


def _new_eval_bucket() -> dict[str, Evaluator | ExactMatchEvaluator]:
    return {"service": Evaluator(), "fault_node": Evaluator(), "metric": ExactMatchEvaluator()}


def _add_case_to_bucket(bucket: dict[str, Evaluator | ExactMatchEvaluator], service: str, fault: str, ranks: list[str]) -> None:
    s_ranks = _dedupe_service_nodes(ranks)
    f_ranks = [Node(item.split("_")[0], item.split("_")[1]) for item in ranks if "_" in item]
    metric_answer = _root_metric_name(service, fault)
    metric_node_answer = _root_metric_node(service, fault)
    bucket["service"].add_case(ranks=s_ranks, answer=Node(service, "unknown"))
    bucket["fault_node"].add_case(ranks=f_ranks, answer=metric_node_answer)
    bucket["metric"].add_case(ranks=ranks, answer=metric_answer)


def _summarize_bucket(bucket: dict[str, Evaluator | ExactMatchEvaluator]) -> dict[str, float | int | None]:
    service_eval = bucket["service"]
    metric_eval = bucket["metric"]
    return {
        "cases": metric_eval.num,
        "service_top1": service_eval.accuracy(1),
        "service_top3": service_eval.accuracy(3),
        "service_top5": service_eval.accuracy(5),
        "service_avg5": service_eval.average(5),
        "metric_top1": metric_eval.accuracy(1),
        "metric_top3": metric_eval.accuracy(3),
        "metric_top5": metric_eval.accuracy(5),
        "metric_avg5": metric_eval.average(5),
    }


def _evaluate_main_results(result_dir: Path) -> dict[str, Any]:
    result_paths = sorted(result_dir.glob("*.json"))
    if not result_paths:
        raise ValueError(f"no main.py result files found under {result_dir}")
    overall = _new_eval_bucket()
    per_fault: dict[str, dict[str, Evaluator | ExactMatchEvaluator]] = {}
    per_service_fault: dict[str, dict[str, Evaluator | ExactMatchEvaluator]] = {}
    failed_files: list[str] = []

    for result_path in result_paths:
        data = load_json(str(result_path))
        if "error" in data:
            failed_files.append(result_path.name)
            continue
        service, fault = result_path.stem.split("_")[:2]
        for ranks in data.values():
            ranks = [str(item) for item in ranks]
            _add_case_to_bucket(overall, service, fault, ranks)
            fault_bucket = per_fault.setdefault(fault, _new_eval_bucket())
            _add_case_to_bucket(fault_bucket, service, fault, ranks)
            service_fault_bucket = per_service_fault.setdefault(f"{service}_{fault}", _new_eval_bucket())
            _add_case_to_bucket(service_fault_bucket, service, fault, ranks)

    return {
        "overall": _summarize_bucket(overall),
        "per_fault": {fault: _summarize_bucket(bucket) for fault, bucket in sorted(per_fault.items())},
        "per_service_fault": {
            key: _summarize_bucket(bucket) for key, bucket in sorted(per_service_fault.items())
        },
        "failed_files": failed_files,
        "result_files": len(result_paths),
    }


def _run_main_replay(
    *,
    repo_root: Path,
    dataset: str,
    rank_cache_path: Path,
    output_root: Path,
    length: int,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CONTEXT_SELECTOR_RANKS_PATH"] = str(rank_cache_path)
    env["RCAEVAL_OUTPUT_ROOT"] = str(output_root)
    command = [
        sys.executable,
        str(repo_root / "main.py"),
        "--method",
        "cached_context_selector",
        "--dataset",
        dataset,
        "--length",
        str(length),
    ]
    completed = subprocess.run(command, cwd=repo_root, env=env, text=True, capture_output=True, check=False)
    stdout_path = output_root / "main_stdout.txt"
    stderr_path = output_root / "main_stderr.txt"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"main.py replay failed for {rank_cache_path.name}; see {stdout_path} and {stderr_path}"
        )
    evaluation = _evaluate_main_results(output_root / "results")
    return {
        "command": command,
        "rank_cache_path": str(rank_cache_path),
        "main_output_root": str(output_root),
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "evaluation": evaluation,
    }


def _format_table(payload: dict[str, Any]) -> str:
    lines = [
        f"{'protocol':<24} {'variant':<12} {'cases':>5} {'m_top1':>8} {'m_top3':>8} "
        f"{'m_top5':>8} {'m_avg5':>8} {'s_top1':>8} {'s_avg5':>8}",
        "-" * 98,
    ]
    for protocol, variants in payload["runs"].items():
        for variant, result in variants.items():
            overall = result["evaluation"]["overall"]
            lines.append(
                f"{protocol:<24} {variant:<12} {overall['cases']:>5} "
                f"{overall['metric_top1']:>8.4f} {overall['metric_top3']:>8.4f} "
                f"{overall['metric_top5']:>8.4f} {overall['metric_avg5']:>8.4f} "
                f"{overall['service_top1']:>8.4f} {overall['service_avg5']:>8.4f}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="re2-ob", choices=sorted(DATASET_ROOTS))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--rcaeval-root", type=Path, default=Path.cwd())
    parser.add_argument("--train-dataset", action="append", choices=sorted(DATASET_ROOTS), default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("output/context_selector_learning/rcaeval_method_eval"))
    parser.add_argument("--protocol", choices=("frozen_transfer", "leave_root_service_cv", "both"), default="both")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--length", type=int, default=20)
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args(argv)

    repo_root = args.rcaeval_root.resolve()
    work_dir = args.work_dir
    frame_dir = work_dir / "frames"
    cache_dir = work_dir / "rank_caches"
    main_dir = work_dir / "main_replay"
    variants = VARIANTS
    test_root = args.dataset_root or Path(DATASET_ROOTS[args.dataset])
    train_datasets = tuple(args.train_dataset or ["re2-ss", "re2-tt"])

    test_frame = _load_or_export_frame(
        dataset=args.dataset,
        dataset_root=test_root,
        frame_dir=frame_dir,
        skip_export=args.skip_export,
    )
    train_frames = [
        _load_or_export_frame(
            dataset=dataset,
            dataset_root=Path(DATASET_ROOTS[dataset]),
            frame_dir=frame_dir,
            skip_export=args.skip_export,
        )
        for dataset in train_datasets
    ]
    train_frame = pd.concat(train_frames, ignore_index=True) if train_frames else pd.DataFrame()

    cache_groups: dict[str, dict[str, Path]] = {}
    if args.protocol in ("frozen_transfer", "both"):
        cache_groups["frozen_transfer"] = _build_frozen_transfer_caches(
            train_frame=train_frame,
            test_frame=test_frame,
            output_dir=cache_dir,
            test_dataset=args.dataset,
            epochs=args.epochs,
            seed=args.seed,
        )
    if args.protocol in ("leave_root_service_cv", "both"):
        cache_groups["leave_root_service_cv"] = _build_leave_root_service_cv_caches(
            frame=test_frame,
            output_dir=cache_dir,
            test_dataset=args.dataset,
            epochs=args.epochs,
            seed=args.seed,
        )

    runs: dict[str, dict[str, Any]] = {}
    for protocol, caches in cache_groups.items():
        runs[protocol] = {}
        for variant, cache_path in caches.items():
            runs[protocol][variant] = _run_main_replay(
                repo_root=repo_root,
                dataset=args.dataset,
                rank_cache_path=cache_path,
                output_root=main_dir / protocol / variant,
                length=args.length,
            )

    payload = {
        "dataset": args.dataset,
        "dataset_root": str(test_root),
        "train_datasets": list(train_datasets),
        "variants": list(variants),
        "epochs": args.epochs,
        "seed": args.seed,
        "protocol_note": (
            "Ranks are replayed through main.py --method cached_context_selector; "
            "metrics are computed from main.py result files using RCAEval Evaluator "
            "and ExactMatchEvaluator."
        ),
        "test_cases": int(test_frame["eval_case_key"].nunique()),
        "test_rows": int(len(test_frame)),
        "train_cases": int(train_frame["eval_case_key"].nunique()) if not train_frame.empty else 0,
        "train_rows": int(len(train_frame)),
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(_format_table(payload))
    print()
    print(f"summary written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
