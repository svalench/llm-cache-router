import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from llm_cache_router import evaluation
from llm_cache_router.cli import main
from llm_cache_router.evaluation import evaluate_file


def row(name, group="group-private", text="private question", **options):
    return {
        "id": name,
        "group": group,
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": text}],
        "input_tokens": 10,
        "output_tokens": 5,
        **options,
    }


def write(tmp_path, rows):
    file = tmp_path / "test.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return file


async def test_exact_precision_cost_and_redaction(tmp_path):
    file = write(
        tmp_path,
        [row("a"), row("b"), row("c", "wrong"), row("d", None), row("e", tenant_id="secret")],
    )
    result = await evaluate_file(file, [])
    exact = result["runs"]["calibration"][0]
    assert (result["samples"], result["unlabeled"]) == (5, 1)
    assert (exact["hits"], exact["correct_hits"], exact["precision"]) == (2, 1, 0.5)
    assert exact["false_hit_ids"] == ["c"] and exact["provider_calls"] == 2
    assert exact["estimated_correct_savings_usd"] == pytest.approx(0.0000045)
    assert exact["lookup_p95_ms"] >= exact["lookup_p50_ms"] >= 0
    assert "private" not in json.dumps(result) and "secret" not in json.dumps(result)


@pytest.mark.parametrize(
    "difference",
    [
        {"user_id": "x"},
        {"temperature": 1},
        {"model": "custom"},
        {"tenant_id": "other"},
        {"max_tokens": 60},
        {
            "messages": [
                {"role": "system", "content": "new instructions"},
                {"role": "user", "content": "private question"},
            ]
        },
    ],
)
async def test_replay_preserves_scope(tmp_path, difference):
    result = await evaluate_file(
        write(tmp_path, [row("1"), row("2", **difference)]), [0.1, 0.9], "hash"
    )
    for run in result["runs"]["calibration"]:
        assert run["hits"] == 0 and run["precision"] is None
        assert run["missed_opportunities"] == 0


@pytest.mark.parametrize(
    "options", [{"model": "unpriced"}, {"input_tokens": None}, {"output_tokens": None}]
)
async def test_unknown_savings(tmp_path, options):
    data = write(tmp_path, [row("1", **options), row("2", **options)])
    result = await evaluate_file(data, [])
    assert result["runs"]["calibration"][0]["estimated_correct_savings_usd"] is None


@pytest.mark.parametrize("thresholds", [[1.1], [-0.2], [float("nan")], [0.5, 0.5]])
async def test_invalid_thresholds(tmp_path, thresholds):
    with pytest.raises(ValueError):
        await evaluate_file(write(tmp_path, [row("test")]), thresholds)


@pytest.mark.parametrize(
    "rows", [[], [row("x", None)], [row("x"), row("x")], [row("x", unknown=123)]]
)
async def test_invalid_examples(tmp_path, rows):
    with pytest.raises(ValueError) as exc:
        await evaluate_file(write(tmp_path, rows), [])
    assert "private" not in str(exc.value)


async def test_missing_encoder_never_silently_substituted(tmp_path, monkeypatch):
    ctor = Mock(side_effect=OSError("no model"))
    monkeypatch.setattr(evaluation, "SentenceEncoder", ctor)
    with pytest.raises(RuntimeError, match="local encoder"):
        await evaluate_file(write(tmp_path, [row("x")]), [0.95], "missing")
    ctor.assert_called_once_with("missing", local_only=True)


@pytest.mark.parametrize("unsafe", [False, True])
async def test_recommendation_uses_holdout(monkeypatch, tmp_path, unsafe):
    class Fixed:
        def encode(self, text):
            return np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(evaluation, "SentenceEncoder", lambda name, local_only: Fixed())
    monkeypatch.setattr(evaluation, "version", lambda _: "fixture")
    rows = [
        row("a"),
        row("b", text="paraphrase"),
        row("c", split="validation"),
        row(
            "d",
            "different" if unsafe else "group-private",
            text="other paraphrase",
            split="validation",
        ),
    ]
    result = await evaluate_file(write(tmp_path, rows), [0.8, 0.95], "local")
    assert result["recommended_threshold"] == (None if unsafe else 0.95)
    assert result["runs"]["calibration"][0]["missed_opportunities"] == 1
    assert result["runs"]["validation"][1]["false_hits"] == int(unsafe)
    assert all(r["provider_calls"] == 1 for r in result["runs"]["validation"][1:])


def test_cli_output_and_no_overwrite(monkeypatch, tmp_path):
    data = write(tmp_path, [row("x")])
    original = data.read_text()
    out = tmp_path / "report.json"
    for key in [
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "TOKENIZERS_PARALLELISM",
        "OMP_NUM_THREADS",
    ]:
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-cache-router",
            "evaluate",
            "--exact-only",
            "--input",
            str(data),
            "--output",
            str(out),
        ],
    )
    main()
    assert json.loads(out.read_text())["samples"] == 1
    sys.argv[-1] = str(data)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code != 0 and data.read_text() == original


async def test_bilingual_fixture_with_offline_hash():
    result = await evaluate_file(
        Path(__file__).parents[1] / "examples/cache-evaluation/faq.jsonl", [0.9], "hash"
    )
    assert result["samples"] == 30 and result["recommended_threshold"] is None
    for part in result["runs"].values():
        assert part[0]["correct_hits"] == 2 and part[0]["false_hits"] == 0
        assert part[1]["provider_calls"] + part[1]["hits"] == part[1]["samples"]
