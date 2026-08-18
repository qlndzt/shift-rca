"""Run RCAEval baseline methods on original-vs-shifted case roots."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from RCAEval.benchmark.evaluation import Evaluator, ExactMatchEvaluator
from RCAEval.classes.graph import Node
from shift_rca.data.cases import discover_case_dirs
from RCAEval.e2e import baro, circa, microcause, microrank, nsigma, pc_pagerank, pc_randomwalk, tracerca


METRIC_METHODS: dict[str, Callable[..., dict]] = {
    "baro": baro,
    "nsigma": nsigma,
    "pc_pagerank": pc_pagerank,
    "pc_randomwalk": pc_randomwalk,
    "circa": circa,
    "microcause": microcause,
}

TRACE_METHODS: dict[str, Callable[..., dict]] = {
    "microrank": microrank,
    "tracerca": tracerca,
}


def _root_metric_name(service: str, fault: str) -> str:
    metric_suffix = {
        "delay": "latency",
        "loss": "latency",
        "disk": "diskio",
    }.get(fault, fault)
    return f"{service}_{metric_suffix}"


def _root_metric_node(service: str, fault: str) -> Node:
    return Node(service, _root_metric_name(service, fault).split("_", 1)[1])


def _case_parts(case_dir: Path) -> tuple[str, str, str, str]:
    service, fault = case_dir.parent.name.rsplit("_", 1)
    case_id = case_dir.name
    return service, fault, case_id, f"{case_dir.parent.name}/{case_id}"


def _metric_path(case_dir: Path) -> Path:
    for name in ("data.csv", "simple_metrics.csv"):
        path = case_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"no metric CSV under {case_dir}")


def _load_metric_window(case_dir: Path, *, length_minutes: int, tdelta: int = 0) -> tuple[pd.DataFrame, int, str]:
    metric_path = _metric_path(case_dir)
    data = pd.read_csv(metric_path)
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    inject_time = int((case_dir / "inject_time.txt").read_text(encoding="utf-8").strip()) + int(tdelta)
    half_len = int(length_minutes) * 60 // 2
    normal_df = data[data["time"] < inject_time].tail(half_len)
    anomal_df = data[data["time"] >= inject_time].head(half_len)
    window = pd.concat([normal_df, anomal_df], ignore_index=True)
    window = window.rename(
        columns={
            column: column.replace("_latency-90", "_latency")
            for column in window.columns
            if column.endswith("_latency-90")
        }
    )
    service, _, _, _ = _case_parts(case_dir)
    sli = f"{service}_latency" if f"{service}_latency" in window else "frontend_latency"
    return window, inject_time, sli


def _load_trace_frame(
    case_dir: Path,
    *,
    original_root: Path,
    shifted_root: Path,
    trace_fallback_original: bool,
) -> tuple[pd.DataFrame, int, str]:
    trace_path = case_dir / "traces.csv"
    source = "case_trace"
    if not trace_path.exists() and trace_fallback_original:
        relative = case_dir.relative_to(shifted_root)
        trace_path = original_root / relative / "traces.csv"
        source = "original_trace_fallback"
    if not trace_path.exists():
        raise FileNotFoundError(f"no traces.csv under {case_dir}")
    inject_time = int((case_dir / "inject_time.txt").read_text(encoding="utf-8").strip()) * 1_000_000
    return pd.read_csv(trace_path), inject_time, source


class _Timeout:
    def __init__(self, seconds: int):
        self.seconds = int(seconds)
        self.previous = None

    def _handle(self, _signum, _frame):
        raise TimeoutError(f"method timed out after {self.seconds}s")

    def __enter__(self):
        if self.seconds > 0:
            self.previous = signal.signal(signal.SIGALRM, self._handle)
            signal.alarm(self.seconds)

    def __exit__(self, exc_type, exc, tb):
        if self.seconds > 0:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self.previous)
        return False


@dataclass
class CaseResult:
    method: str
    evaluation_split: str
    case_key: str
    root_service: str
    fault_type: str
    target_metric: str
    status: str
    elapsed_sec: float
    top1_metric: str = ""
    error_type: str = ""
    error: str = ""
    input_source: str = "metric"
    metric_hit_at_1: int | None = None
    metric_hit_at_2: int | None = None
    metric_hit_at_3: int | None = None
    metric_hit_at_4: int | None = None
    metric_hit_at_5: int | None = None
    service_hit_at_1: int | None = None
    service_hit_at_2: int | None = None
    service_hit_at_3: int | None = None
    service_hit_at_4: int | None = None
    service_hit_at_5: int | None = None


def _evaluate_ranks(ranks: list[str], service: str, fault: str) -> dict[str, int]:
    target_metric = _root_metric_name(service, fault)
    metric_eval = ExactMatchEvaluator()
    metric_eval.add_case(ranks=ranks, answer=target_metric)
    service_ranks = [Node(str(item).split("_")[0].replace("-db", ""), "unknown") for item in ranks]
    deduped: list[Node] = []
    for node in service_ranks:
        if node not in deduped:
            deduped.append(node)
    service_eval = Evaluator()
    service_eval.add_case(ranks=deduped, answer=Node(service, "unknown"))
    result: dict[str, int] = {}
    for k in range(1, 6):
        result[f"metric_hit_at_{k}"] = int(metric_eval.accuracy(k))
        result[f"service_hit_at_{k}"] = int(service_eval.accuracy(k))
    return result


def _run_one_case(
    *,
    method: str,
    case_dir: Path,
    evaluation_split: str,
    dataset: str,
    original_root: Path,
    shifted_root: Path,
    length_minutes: int,
    timeout_sec: int,
    trace_fallback_original: bool,
) -> CaseResult:
    service, fault, _, case_key = _case_parts(case_dir)
    target_metric = _root_metric_name(service, fault)
    start = time.monotonic()
    try:
        if method in METRIC_METHODS:
            data, inject_time, sli = _load_metric_window(case_dir, length_minutes=length_minutes)
            func = METRIC_METHODS[method]
            input_source = "metric"
            kwargs = {
                "dataset": dataset,
                "sli": sli,
                "dk_select_useful": False,
                "verbose": False,
                "n_iter": max(len(data.columns) - 1, 1),
            }
        elif method in TRACE_METHODS:
            data, inject_time, input_source = _load_trace_frame(
                case_dir,
                original_root=original_root,
                shifted_root=shifted_root,
                trace_fallback_original=trace_fallback_original,
            )
            func = TRACE_METHODS[method]
            kwargs = {"dataset": dataset}
        else:
            raise ValueError(f"unknown method: {method}")

        with _Timeout(timeout_sec):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                output = func(data.copy(), inject_time, **kwargs)
        elapsed_sec = float(time.monotonic() - start)
        if timeout_sec > 0 and elapsed_sec >= timeout_sec:
            raise TimeoutError(
                f"method exceeded the {timeout_sec}s budget and returned after {elapsed_sec:.3f}s"
            )
        ranks = [str(item) for item in (output.get("ranks") or [])]
        hits = _evaluate_ranks(ranks, service, fault)
        return CaseResult(
            method=method,
            evaluation_split=evaluation_split,
            case_key=case_key,
            root_service=service,
            fault_type=fault,
            target_metric=target_metric,
            status="ok",
            elapsed_sec=elapsed_sec,
            top1_metric=ranks[0] if ranks else "",
            input_source=input_source,
            **hits,
        )
    except Exception as exc:
        return CaseResult(
            method=method,
            evaluation_split=evaluation_split,
            case_key=case_key,
            root_service=service,
            fault_type=fault,
            target_metric=target_metric,
            status="failed",
            elapsed_sec=float(time.monotonic() - start),
            error_type=type(exc).__name__,
            error=str(exc)[:500],
        )


def _summarize(records: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (method, split), group in records.groupby(["method", "evaluation_split"], sort=True):
        ok = group[group["status"] == "ok"]
        row: dict[str, Any] = {
            "method": method,
            "evaluation_split": split,
            "cases_total": int(len(group)),
            "cases_ok": int(len(ok)),
            "cases_failed": int((group["status"] != "ok").sum()),
            "failure_rate": float((group["status"] != "ok").mean()) if len(group) else 0.0,
            "mean_elapsed_sec": float(group["elapsed_sec"].mean()) if len(group) else 0.0,
        }
        if ok.empty:
            for name in ("metric_top1", "metric_top3", "metric_top5", "metric_avg5", "service_top5"):
                row[name] = None
        else:
            row["metric_top1"] = float(ok["metric_hit_at_1"].mean())
            row["metric_top3"] = float(ok["metric_hit_at_3"].mean())
            row["metric_top5"] = float(ok["metric_hit_at_5"].mean())
            row["metric_avg5"] = float(sum(ok[f"metric_hit_at_{k}"].mean() for k in range(1, 6)) / 5.0)
            row["service_top5"] = float(ok["service_hit_at_5"].mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    delta_rows: list[dict[str, Any]] = []
    for method, group in summary.groupby("method", sort=True):
        original = group[group["evaluation_split"] == "original"]
        shifted = group[group["evaluation_split"] == "shifted"]
        if original.empty or shifted.empty:
            continue
        original_row = original.iloc[0]
        shifted_row = shifted.iloc[0]
        delta = {
            "method": method,
            "evaluation_split": "delta_shifted_minus_original",
            "cases_total": int(shifted_row["cases_total"]),
            "cases_ok": int(shifted_row["cases_ok"]),
            "cases_failed": int(shifted_row["cases_failed"]),
            "failure_rate": float(shifted_row["failure_rate"]),
            "mean_elapsed_sec": float(shifted_row["mean_elapsed_sec"]),
        }
        for metric in ("metric_top1", "metric_top3", "metric_top5", "metric_avg5", "service_top5"):
            if pd.isna(original_row[metric]) or pd.isna(shifted_row[metric]):
                delta[metric] = None
            else:
                delta[metric] = float(shifted_row[metric] - original_row[metric])
        delta_rows.append(delta)
    if delta_rows:
        summary = pd.concat([summary, pd.DataFrame(delta_rows)], ignore_index=True)
    return summary


def run_benchmark_shift_baselines(
    *,
    original_root: Path,
    shifted_root: Path,
    methods: list[str],
    output_dir: Path,
    dataset: str = "re2-ob",
    length_minutes: int = 20,
    timeout_sec: int = 30,
    case_limit: int | None = None,
    trace_fallback_original: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    original_cases = discover_case_dirs(original_root)
    shifted_cases = discover_case_dirs(shifted_root)
    original_by_key = {str(case.relative_to(original_root)): case for case in original_cases}
    shifted_by_key = {str(case.relative_to(shifted_root)): case for case in shifted_cases}
    keys = sorted(set(original_by_key).intersection(shifted_by_key))
    if case_limit is not None:
        keys = keys[: max(0, int(case_limit))]

    records: list[CaseResult] = []
    for method in methods:
        for split, root_by_key in [("original", original_by_key), ("shifted", shifted_by_key)]:
            for key in keys:
                records.append(
                    _run_one_case(
                        method=method,
                        case_dir=root_by_key[key],
                        evaluation_split=split,
                        dataset=dataset,
                        original_root=original_root,
                        shifted_root=shifted_root,
                        length_minutes=length_minutes,
                        timeout_sec=timeout_sec,
                        trace_fallback_original=trace_fallback_original,
                    )
                )

    records_frame = pd.DataFrame([record.__dict__ for record in records])
    summary_frame = _summarize(records_frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "benchmark_shift_baseline_case_records.csv"
    summary_path = output_dir / "benchmark_shift_baseline_summary.csv"
    payload_path = output_dir / "benchmark_shift_baseline_run.json"
    records_frame.to_csv(records_path, index=False)
    summary_frame.to_csv(summary_path, index=False)
    payload = {
        "protocol": "benchmark_shift_baselines_original_vs_shifted",
        "original_root": str(original_root),
        "shifted_root": str(shifted_root),
        "methods": methods,
        "dataset": dataset,
        "length_minutes": int(length_minutes),
        "timeout_sec": int(timeout_sec),
        "case_limit": case_limit,
        "trace_fallback_original": bool(trace_fallback_original),
        "paired_cases": len(keys),
        "case_records_csv": str(records_path),
        "summary_csv": str(summary_path),
    }
    payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload, records_frame, summary_frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--shifted-root", type=Path, required=True)
    parser.add_argument("--methods", required=True, help="comma-separated method names")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="re2-ob")
    parser.add_argument("--length-minutes", type=int, default=20)
    parser.add_argument("--timeout-sec", type=int, default=30)
    parser.add_argument("--case-limit", type=int, default=None)
    parser.add_argument("--trace-fallback-original", action="store_true")
    args = parser.parse_args(argv)

    methods = [part.strip() for part in args.methods.split(",") if part.strip()]
    _, _, summary = run_benchmark_shift_baselines(
        original_root=args.original_root,
        shifted_root=args.shifted_root,
        methods=methods,
        output_dir=args.output_dir,
        dataset=args.dataset,
        length_minutes=args.length_minutes,
        timeout_sec=args.timeout_sec,
        case_limit=args.case_limit,
        trace_fallback_original=args.trace_fallback_original,
    )
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
