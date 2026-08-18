"""Evaluate the statistical RCA method on the RCAEval RE2-OB benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import networkx as nx
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from RCAEval.benchmark.evaluation import Evaluator
from RCAEval.classes.graph import Node
from shift_rca.service_ranking import stat_rca


DEFAULT_DATASET_ROOT = "data/RE2/RE2-OB"
DEFAULT_OUTPUT_DIR = "output/rca_stat_re2ob"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate statistical RCA on RCAEval RE2-OB.")
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--case-limit", type=int, default=None)
    parser.add_argument(
        "--graph-source",
        choices=["trace", "none"],
        default="trace",
        help="Use a per-case service graph built from traces.csv, or disable topology.",
    )
    return parser.parse_args()


def iter_case_dirs(dataset_root: Path):
    case_dirs = []
    for group_dir in sorted(dataset_root.iterdir()):
        if not group_dir.is_dir():
            continue
        for case_dir in sorted(group_dir.iterdir()):
            if case_dir.is_dir() and (case_dir / "simple_metrics.csv").exists():
                case_dirs.append(case_dir)
    return case_dirs


def preprocess_metrics(case_dir: Path) -> tuple[pd.DataFrame, int]:
    data_path = case_dir / "simple_metrics.csv"
    data = pd.read_csv(data_path)

    if "time.1" in data.columns:
        data = data.drop(columns=["time.1"])

    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
    data = data.rename(
        columns={
            column: column.replace("_latency-90", "_latency")
            for column in data.columns
            if column.endswith("_latency-90")
        }
    )

    data = data.replace([float("inf"), float("-inf")], pd.NA)
    data = data.ffill().fillna(0)

    inject_time = int((case_dir / "inject_time.txt").read_text().strip())
    return data, inject_time


def build_trace_graph(case_dir: Path) -> nx.DiGraph | None:
    trace_path = case_dir / "traces.csv"
    if not trace_path.exists():
        return None

    traces = pd.read_csv(trace_path)
    required = {"traceID", "spanID", "parentSpanID", "serviceName"}
    if not required.issubset(traces.columns):
        return None

    graph = nx.DiGraph()
    spans = traces[["traceID", "spanID", "parentSpanID", "serviceName"]].copy()
    spans["parentSpanID"] = spans["parentSpanID"].fillna("")

    service_alias = {
        "frontendservice": "frontend",
    }

    def normalize_service(service: str) -> str:
        if not isinstance(service, str):
            return service
        return service_alias.get(service, service)

    for service in spans["serviceName"].dropna().unique():
        graph.add_node(normalize_service(service))

    parent_lookup = spans[["traceID", "spanID", "serviceName"]].rename(
        columns={
            "spanID": "parentSpanID",
            "serviceName": "parentServiceName",
        }
    )

    merged = spans.merge(parent_lookup, on=["traceID", "parentSpanID"], how="left")
    merged = merged.dropna(subset=["parentServiceName"])

    for row in merged.itertuples(index=False):
        src = normalize_service(row.parentServiceName)
        dst = normalize_service(row.serviceName)
        if src and dst and src != dst:
            graph.add_edge(src, dst)

    return graph


def metric_answer_label(fault: str) -> str:
    if fault == "delay":
        return "latency"
    if fault == "loss":
        return "latency"
    if fault == "disk":
        return "diskio"
    return fault


def evaluate_case(case_dir: Path, graph_source: str) -> dict:
    service, fault = case_dir.parent.name.split("_", 1)
    data, inject_time = preprocess_metrics(case_dir)
    graph = build_trace_graph(case_dir) if graph_source == "trace" else None
    result = stat_rca(
        data=data,
        inject_time=inject_time,
        anomaly_end_time=None,
        service_graph=graph,
    )
    return {
        "service": service,
        "fault": fault,
        "case_id": case_dir.name,
        "ranks": result["ranked_metrics"],
        "service_ranks": result["ranks"],
        "service_details": result["service_details"][:5],
    }


def summarize_evaluator(evaluator: Evaluator) -> dict:
    return {
        "top_1": round(evaluator.accuracy(1), 4) if evaluator.accuracy(1) is not None else None,
        "top_3": round(evaluator.accuracy(3), 4) if evaluator.accuracy(3) is not None else None,
        "top_5": round(evaluator.accuracy(5), 4) if evaluator.accuracy(5) is not None else None,
        "avg@5": round(evaluator.average(5), 4) if evaluator.average(5) is not None else None,
        "num_cases": evaluator.num,
    }


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = iter_case_dirs(dataset_root)
    if args.case_limit is not None:
        case_dirs = case_dirs[: args.case_limit]

    service_eval = Evaluator()
    metric_eval = Evaluator()
    by_fault = {}
    case_records = []

    for case_dir in case_dirs:
        record = evaluate_case(case_dir, graph_source=args.graph_source)
        case_records.append(record)

        service = record["service"]
        fault = record["fault"]
        fault_key = metric_answer_label(fault)

        service_nodes = [Node(metric.split("_", 1)[0].replace("-db", ""), "unknown") for metric in record["ranks"]]
        dedup_service_nodes = (
            [service_nodes[0]]
            + [service_nodes[i] for i in range(1, len(service_nodes)) if service_nodes[i] not in service_nodes[:i]]
            if service_nodes
            else []
        )
        metric_nodes = [Node(metric.split("_", 1)[0], metric.split("_", 1)[1]) for metric in record["ranks"]]

        service_answer = Node(service, "unknown")
        metric_answer = Node(service, fault_key)

        service_eval.add_case(dedup_service_nodes, service_answer)
        metric_eval.add_case(metric_nodes, metric_answer)

        fault_bucket = by_fault.setdefault(
            fault,
            {"service": Evaluator(), "metric": Evaluator()},
        )
        fault_bucket["service"].add_case(dedup_service_nodes, service_answer)
        fault_bucket["metric"].add_case(metric_nodes, metric_answer)

    summary = {
        "dataset_root": str(dataset_root.resolve()),
        "graph_source": args.graph_source,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "num_cases": len(case_records),
        "service": summarize_evaluator(service_eval),
        "metric": summarize_evaluator(metric_eval),
        "by_fault": {
            fault: {
                "service": summarize_evaluator(bucket["service"]),
                "metric": summarize_evaluator(bucket["metric"]),
            }
            for fault, bucket in sorted(by_fault.items())
        },
    }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "case_results.jsonl").open("w", encoding="utf-8") as handle:
        for record in case_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
