"""Secret environment files stay unreadable through the file tools, with real files and real reads.

No file-operation fakes: ``read_file`` and ``search_files`` are called through the registry the way the agent
calls them (``model_tools.handle_function_call``) and run their normal backend against files written under
``tmp_path``. A ``.env.<suffix>`` secret is refused, a documented template is readable, and a
symlink is refused when either its own name or its target's name is a secret environment file. Directory
searches skip dotfiles by default, so the search cases name each file as the search root.
"""

from __future__ import annotations

import json

import pytest

from tools.calls import handle_function_call

SECRET = "LOGIN_X_PASSWORD=synthetic-secret-123"


def read_file(path, task_id):
    return handle_function_call("read_file", {"path": str(path)}, task_id=task_id)


def search_files(path, task_id):
    return handle_function_call("search_files", {"pattern": "LOGIN_X_PASSWORD", "path": str(path)}, task_id=task_id)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / ".env.passwords").write_text(SECRET + "\n", encoding="utf-8")
    (root / ".env.example").write_text("LOGIN_X_PASSWORD=<your password>\n", encoding="utf-8")
    (root / "creds.txt").write_text(SECRET + "\n", encoding="utf-8")
    (root / ".env.creds").symlink_to(root / "creds.txt")  # secret name -> ordinary target
    (root / "notes.txt").symlink_to(root / ".env.passwords")  # ordinary name -> secret target
    return root


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name", [".env.passwords", ".env.creds", "notes.txt"])
def test_read_file_refuses_a_secret_env_file_or_a_symlink_to_or_named_like_one(project, name):
    out = read_file(project / name, task_id=f"secret-read-{name}")

    assert "secret-bearing environment file" in json.loads(out)["error"]
    assert "synthetic-secret-123" not in out


@pytest.mark.platforms("posix")
def test_read_file_returns_an_env_template(project):
    out = json.loads(read_file(project / ".env.example", task_id="template-read"))

    assert "LOGIN_X_PASSWORD=<your password>" in out["content"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("name", [".env.passwords", ".env.creds", "notes.txt"])
def test_search_refuses_a_secret_env_file_or_a_symlink_to_or_named_like_one(project, name):
    out = search_files(project / name, task_id=f"secret-search-{name}")

    assert "secret-bearing environment file" in json.loads(out)["error"]
    assert "synthetic-secret-123" not in out


@pytest.mark.platforms("posix")
def test_search_returns_an_env_template_hit(project):
    out = json.loads(search_files(project / ".env.example", task_id="template-search"))

    assert [m["content"] for m in out["matches"]] == ["LOGIN_X_PASSWORD=<your password>"]


@pytest.mark.platforms("posix")
def test_directory_search_omits_secret_env_matches(project):
    (project / ".env.creds").unlink()
    (project / "creds.txt").unlink()
    (project / "notes.md").write_text("LOGIN_X_PASSWORD is documented here", encoding="utf-8")
    out = search_files(project, task_id="directory-search")
    assert "is documented here" in out
    assert "synthetic-secret-123" not in out
