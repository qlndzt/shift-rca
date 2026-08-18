"""Tests for original-vs-shifted benchmark method evaluation."""

from pathlib import Path

import pandas as pd

from shift_rca.integrations import rcaeval_baselines as module


def _write_case(root: Path) -> Path:
    case_dir = root / "svc_cpu" / "1"
    case_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "time": [0, 1, 2, 3],
            "svc_cpu": [1.0, 1.0, 4.0, 4.0],
            "other_cpu": [1.0, 1.0, 1.0, 1.0],
        }
    ).to_csv(case_dir / "simple_metrics.csv", index=False)
    (case_dir / "inject_time.txt").write_text("2\n", encoding="utf-8")
    return case_dir


def test_run_one_case_rejects_result_returned_after_timeout(monkeypatch, tmp_path: Path):
    case_dir = _write_case(tmp_path / "original")
    shifted_root = tmp_path / "shifted"
    times = iter([0.0, 31.0, 31.0])

    monkeypatch.setitem(
        module.METRIC_METHODS,
        "baro",
        lambda *_args, **_kwargs: {"ranks": ["svc_cpu"]},
    )
    monkeypatch.setattr(module.time, "monotonic", lambda: next(times))

    result = module._run_one_case(
        method="baro",
        case_dir=case_dir,
        evaluation_split="original",
        dataset="re2-tt",
        original_root=tmp_path / "original",
        shifted_root=shifted_root,
        length_minutes=20,
        timeout_sec=30,
        trace_fallback_original=False,
    )

    assert result.status == "failed"
    assert result.error_type == "TimeoutError"
    assert "exceeded the 30s budget" in result.error
