"""Exercise the documented source-only synthesis workflow without services."""
from pathlib import Path
import json
import sqlite3
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_documented_synthesis_replay_runs_through_controller(tmp_path):
    output = tmp_path / "synthesis"
    database = tmp_path / "synthesis.sqlite"
    result = subprocess.run(
        [sys.executable, str(ROOT / "literature_agent_pipeline.py"), "synthesis",
         "--source-manifest", str(ROOT / "examples/synthesis/source_manifest.json"),
         "--responses-json", str(ROOT / "examples/synthesis/responses.json"),
         "--out-dir", str(output), "--sqlite", str(database)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(result.stdout)
    assert summary["status"] == "complete_for_review"
    assert summary["samples_for_review"] == 1
    assert summary["rejected_samples"] == summary["model_calls"] == 0
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT review_status FROM synthesis_samples").fetchall() == [("needs_review",)]
