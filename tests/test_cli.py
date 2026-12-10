"""The command line, run as a user runs it: ``python -m shoplearn ...`` in a subprocess."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, timeout=300)


def assert_clean_failure(result: subprocess.CompletedProcess, *words: str) -> None:
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert result.stdout == ""
    assert 0 < len(result.stderr.strip().splitlines()) <= 2
    for word in words:
        assert word in result.stderr


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ck") / "ck.json"
    assert run("train", "--fee", 200, "--days", 400, "--seed", 0, "--out", path).returncode == 0
    return path


def evaluate(path: Path) -> dict:
    result = run("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_evaluate_prints_the_contract_keys(trained):
    out = evaluate(trained)
    assert out["days_trained"] == 400 and out["fee"] == 200 and out["seed"] == 0
    assert len(out["policy"]) == 11
    assert all(0 <= a <= 10 - s for s, a in enumerate(out["policy"]))
    assert out["regret"] == pytest.approx(out["optimum"] - out["score"])
    assert out["regret"] >= -1e-6
    assert len(out["q_sha256"]) == 64


def test_resume_through_the_cli_matches_one_run(trained, tmp_path):
    part = tmp_path / "part.json"
    assert run("train", "--fee", 200, "--days", 150, "--seed", 0, "--out", part).returncode == 0
    result = run("train", "--fee", 200, "--days", 250, "--seed", 0, "--resume", part,
                 "--out", part)
    assert result.returncode == 0, result.stderr
    assert evaluate(part) == evaluate(trained)


def test_same_command_same_output(trained, tmp_path):
    again = tmp_path / "again.json"
    run("train", "--fee", 200, "--days", 400, "--seed", 0, "--out", again)
    assert again.read_bytes() == trained.read_bytes()


@pytest.mark.parametrize("bad", [
    ["--fee", "-1"], ["--fee", "abc"], ["--days", "0"], ["--seed", "-3"],
    ["--alpha", "0"], ["--alpha", "1.5"], ["--alpha", "nan"], ["--half-life", "0"],
    ["--half-life", "-inf"], ["--epsilon", "1.01"], ["--epsilon", "-0.1"],
])
def test_out_of_range_arguments(bad, tmp_path):
    args = {"--fee": "200", "--days": "10", "--seed": "0"}
    args[bad[0]] = bad[1]
    out = tmp_path / "x.json"
    result = run("train", *[x for kv in args.items() for x in kv], "--out", out)
    assert_clean_failure(result, bad[0])
    assert result.returncode == 2
    assert not out.exists()


def test_half_life_inf_is_allowed(tmp_path):
    out = tmp_path / "x.json"
    assert run("train", "--fee", 0, "--days", 5, "--seed", 0, "--half-life", "inf",
               "--out", out).returncode == 0
    assert evaluate(out)["half_life"] == "inf"


@pytest.mark.parametrize("missing", ["--fee", "--days", "--seed", "--out"])
def test_missing_argument(missing, tmp_path):
    args = {"--fee": "1", "--days": "1", "--seed": "1", "--out": str(tmp_path / "x.json")}
    del args[missing]
    assert_clean_failure(run("train", *[x for kv in args.items() for x in kv]), missing)


def test_no_command():
    assert_clean_failure(run())


@pytest.mark.parametrize("flag,value", [("--fee", "100"), ("--seed", "1"), ("--alpha", "0.4"),
                                        ("--half-life", "inf"), ("--epsilon", "0.1")])
def test_resume_mismatch(trained, tmp_path, flag, value):
    args = {"--fee": "200", "--seed": "0", flag: value}
    out = tmp_path / "x.json"
    result = run("train", *[x for kv in args.items() for x in kv], "--days", 5,
                 "--resume", trained, "--out", out)
    assert_clean_failure(result, "match", flag)
    assert not out.exists()


def test_resume_with_matching_optional_settings(trained, tmp_path):
    out = tmp_path / "x.json"
    result = run("train", "--fee", 200, "--seed", 0, "--alpha", "0.5", "--half-life", "50",
                 "--epsilon", "0.2", "--days", 5, "--resume", trained, "--out", out)
    assert result.returncode == 0, result.stderr


def damaged_files(good: str) -> dict[str, str]:
    doc = json.loads(good)
    edited = json.loads(good)
    edited["body"]["q"][0][0] += 1.0
    future = dict(doc, version=99)
    no_hash = json.loads(good)
    no_hash["body"]["visits"][0][0] += 1
    body = no_hash["body"]
    no_hash["sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "truncated": good[: len(good) // 2],
        "empty": "",
        "not json": "hello",
        "a list": "[1, 2]",
        "edited value": json.dumps(edited),
        "future version": json.dumps(future),
        "inconsistent but rehashed": json.dumps(no_hash),
        "binary": "\x00\xff\x00",
    }


@pytest.mark.parametrize("kind", list(damaged_files('{"body": {"q": [[0]], "visits": [[0]]}}')))
def test_damaged_checkpoint(trained, tmp_path, kind):
    bad = tmp_path / "bad.json"
    bad.write_text(damaged_files(trained.read_text())[kind], encoding="latin-1")
    assert_clean_failure(run("evaluate", bad), "checkpoint")
    out = tmp_path / "out.json"
    result = run("train", "--fee", 200, "--seed", 0, "--days", 5, "--resume", bad, "--out", out)
    assert_clean_failure(result, "checkpoint")
    assert not out.exists()


def test_missing_checkpoint(tmp_path):
    assert_clean_failure(run("evaluate", tmp_path / "nope.json"), "not found")


def test_failed_resume_leaves_existing_out_untouched(trained, tmp_path):
    out = tmp_path / "out.json"
    out.write_text("keep me")
    run("train", "--fee", 1, "--seed", 0, "--days", 5, "--resume", trained, "--out", out)
    assert out.read_text() == "keep me"


def test_unwritable_out(tmp_path):
    result = run("train", "--fee", 0, "--seed", 0, "--days", 5,
                 "--out", tmp_path / "no" / "such" / "dir.json")
    assert_clean_failure(result)


def test_compare(tmp_path):
    result = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["fee"] == 200 and out["days"] == 300 and out["n_seeds"] == 2
    assert [r["route"] for r in out["routes"]] == ["order-up-to sweep", "value iteration",
                                                    "Q-learning"]
    for route in out["routes"]:
        assert {"runs", "regret_mean", "score_sd"} <= route.keys()


def test_compare_needs_two_seeds():
    assert_clean_failure(run("compare", "--fee", 0, "--days", 10, "--n-seeds", 1), "--n-seeds")
