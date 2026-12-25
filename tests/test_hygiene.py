"""Direct tests for scripts/check_repo_hygiene.py."""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def load_hygiene():
    path = REPO / "scripts" / "check_repo_hygiene.py"
    spec = importlib.util.spec_from_file_location("check_repo_hygiene", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hygiene = load_hygiene()


def test_check_file_skips_binary_and_script_checks_itself(tmp_path):
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\x00\x01")
    assert hygiene.check_file(binary, tmp_path) == []
    script = REPO / "scripts" / "check_repo_hygiene.py"
    assert hygiene.check_file(script, REPO) == []


def test_check_file_scans_files_that_used_to_be_skipped(tmp_path):
    target = tmp_path / "scripts" / "check_repo_hygiene.py"
    target.parent.mkdir()
    target.write_text("AIza" + "A" * 30, encoding="utf-8")
    assert "possible Google API key" in hygiene.check_file(target, tmp_path)[0]


def test_check_file_flags_secret_path_marker_and_runtime(tmp_path):
    secret = tmp_path / "leak.txt"
    secret.write_text(
        "key=AIza" + "A" * 30 + "\n"
        "path=/home/" + "dev/file\n"
        "draft=currently " + "private\n",
        encoding="utf-8",
    )
    problems = hygiene.check_file(secret, tmp_path)
    assert any("possible Google API key" in p for p in problems)
    assert any("POSIX home path" in p for p in problems)
    assert any("internal draft prose" in p for p in problems)

    env_file = tmp_path / ".env"
    env_file.write_text("x=1", encoding="utf-8")
    assert "runtime secret file" in hygiene.check_file(env_file, tmp_path)[0]

    runtime = tmp_path / "output" / "x.txt"
    runtime.parent.mkdir()
    runtime.write_text("ok", encoding="utf-8")
    assert "runtime folder" in hygiene.check_file(runtime, tmp_path)[0]


def test_check_file_handles_non_utf8_and_outside_root(tmp_path):
    bad = tmp_path / "latin.txt"
    bad.write_bytes(b"caf\xe9 APT\r\n")
    assert hygiene.check_file(bad, tmp_path) == []
    outside = tmp_path.parent / "outside-hygiene.txt"
    outside.write_text("ok", encoding="utf-8")
    assert hygiene.check_file(outside, tmp_path) == []
    outside.unlink()


def test_tracked_files_and_walk_fallback(tmp_path):
    files = hygiene.tracked_files(REPO)
    assert any(path.name == "check_repo_hygiene.py" for path in files)

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.txt").write_text("ok", encoding="utf-8")
    (plain / "__pycache__").mkdir()
    (plain / "__pycache__" / "x.pyc").write_bytes(b"\x00")
    walked = hygiene.tracked_files(plain)
    assert [p.name for p in walked] == ["a.txt"]


def test_main_clean_and_problem_branches(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check_repo_hygiene.py", "--root", str(tmp_path)])
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: [])
    assert hygiene.main() == 0
    assert "Repository hygiene: clean" in capsys.readouterr().out

    bad = tmp_path / ".env"
    bad.write_text("x=1", encoding="utf-8")
    monkeypatch.setattr(hygiene, "tracked_files", lambda root: [bad])
    assert hygiene.main() == 1
    captured = capsys.readouterr()
    assert "runtime secret file must not be tracked" in captured.err
