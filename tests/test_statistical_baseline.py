import sys
from pathlib import Path

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shift_rca.service_ranking import stat_rca


def test_stat_rca_prefers_early_root_with_propagation():
    data = pd.DataFrame(
        {
            "time": list(range(12)),
            "svcA_cpu": [1, 1, 1, 1, 1, 1, 8, 8, 8, 8, 8, 8],
            "svcA_mem": [2, 2, 2, 2, 2, 2, 6, 6, 6, 6, 6, 6],
            "svcB_latency": [1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4, 4],
            "svcC_errors": [0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3],
        }
    )
    graph = nx.DiGraph()
    graph.add_edges_from([("svcA", "svcB"), ("svcB", "svcC")])

    result = stat_rca(data, inject_time=6, anomaly_end_time=11, service_graph=graph)

    assert result["rankings"]["full"][0] == "svcA"
    assert result["rankings"]["topology_only"][0] == "svcA"
    assert result["service_details"][0]["covered_anomalous_services"][:2] == ["svcA", "svcB"]


def test_stat_rca_differences_counter_like_metrics():
    data = pd.DataFrame(
        {
            "time": list(range(12)),
            "svcA_requests": [100, 110, 120, 130, 140, 150, 190, 230, 270, 310, 350, 390],
            "svcB_requests": [1000, 1010, 1020, 1030, 1040, 1050, 1060, 1070, 1080, 1090, 1100, 1110],
            "svcB_cpu": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        }
    )

    result = stat_rca(data, inject_time=6, anomaly_end_time=11)

    assert result["rankings"]["anomaly_only"][0] == "svcA"
    top_metric = result["service_details"][0]["top_metrics"][0]
    assert top_metric["transform_mode"] == "diff"
