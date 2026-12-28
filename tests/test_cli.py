"""Smoke tests for the ContextParity CLI."""

from __future__ import annotations

import json
from pathlib import Path

from contextparity.cli import main

DATA_PATH = str(
    Path(__file__).resolve().parent.parent / "data" / "examples" / "aligned_en_hi_mr.jsonl"
)


def test_cli_validate(capsys: object) -> None:
    rc = main(["validate", DATA_PATH, "--languages", "en,hi,mr"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out["valid"] is True
    assert out["num_examples"] == 4


def test_cli_simulate(capsys: object) -> None:
    rc = main(["simulate", DATA_PATH, "--budget", "900", "--strategy", "right"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out["summary"]["num_examples"] == 4
    assert out["summary"]["mean_retention_gap"] > 0.0


def test_cli_match(capsys: object) -> None:
    rc = main(["match", DATA_PATH, "--budget", "900", "--strategy", "shared_prefix"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert len(out["results"]) == 4
    assert all(r["budget_violations"] == {} for r in out["results"])


def test_cli_audit_export(tmp_path: Path, capsys: object) -> None:
    out_dir = tmp_path / "cli_audit"
    rc = main(["audit", DATA_PATH, "--budget", "1200", "--output-dir", str(out_dir)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert Path(out["audit_report"]).exists()
    assert Path(out["matched_dataset"]).exists()
