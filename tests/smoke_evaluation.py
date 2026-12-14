"""Run with the semantic extra and a prefetched local multilingual encoder."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as work:
    sample = Path(__file__).resolve().parents[1] / "examples/cache-evaluation/faq.jsonl"
    output = Path(work) / "report.json"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "llm_cache_router.cli",
            "evaluate",
            "--input",
            str(sample),
            "--output",
            str(output),
            "--thresholds",
            "0.85,0.90,0.92,0.95",
            *sys.argv[1:],
        ],
        cwd=work,
        check=True,
        timeout=180,
    )
    report = json.loads(output.read_text())
    assert report["samples"] == 30 and report["unlabeled"] == 1
    assert report["engine"].startswith("sentence-transformers ")
    for name in ("calibration", "validation"):
        exact, *semantic = report["runs"][name]
        assert exact["correct_hits"] == 2 and exact["false_hits"] == 0
        assert semantic[-1]["threshold"] == 0.95
        assert semantic[-1]["correct_hits"] > exact["correct_hits"]
        assert semantic[-1]["false_hits"] == 0
        print(name, [(r["threshold"], r["correct_hits"], r["false_hits"]) for r in semantic])
    assert report["recommended_threshold"] == 0.95
