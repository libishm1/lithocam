# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""diagnostics.records.versions() reads the commit from the .git files: no git subprocess. Under an MCP stdio server on
Windows a `git rev-parse` run from a worker thread blocked (inherited pipes); the records of a plan must come back from
any thread, in bounded time."""
import shutil
import subprocess
import threading

import pytest

pytest.importorskip("numpy")

from lithocam.diagnostics import codes as C, records as R  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"
SHA2 = "fedcba9876543210fedcba9876543210fedcba98"


def test_versions_from_a_worker_thread_returns_in_bounded_time_and_spawns_nothing(monkeypatch):
    spawned = []
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append(a) or real(*a, **k))
    out = {}

    def work():
        out["v"] = R.versions(refresh=True)

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(20)
    assert not t.is_alive(), "versions() did not return from a worker thread within 20 s"
    assert spawned == []                                   # no git process
    v = out["v"]
    assert set(v) == {"lithocam", "commit", "python", "numpy", "platform"}


def test_commit_matches_git_when_git_is_there():
    git = shutil.which("git")
    if not git:
        pytest.skip("git is not installed")
    r = subprocess.run([git, "rev-parse", "HEAD"], cwd=str(C.PKG), capture_output=True, text=True, timeout=20,
                       stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    assert R.git_commit(C.PKG) == r.stdout.strip()


def test_git_commit_reads_every_layout(tmp_path):
    # a normal checkout: HEAD -> loose ref
    a = tmp_path / "a"
    (a / ".git" / "refs" / "heads").mkdir(parents=True)
    (a / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (a / ".git" / "refs" / "heads" / "main").write_text(SHA + "\n")
    (a / "src" / "pkg").mkdir(parents=True)
    assert R.git_commit(a / "src" / "pkg") == SHA
    # packed refs
    b = tmp_path / "b"
    (b / ".git").mkdir(parents=True)
    (b / ".git" / "HEAD").write_text("ref: refs/heads/dev\n")
    (b / ".git" / "packed-refs").write_text("# pack-refs\n{} refs/heads/dev\n^{}\n".format(SHA2, SHA))
    assert R.git_commit(b) == SHA2
    # a detached head
    c = tmp_path / "c"
    (c / ".git").mkdir(parents=True)
    (c / ".git" / "HEAD").write_text(SHA + "\n")
    assert R.git_commit(c) == SHA
    # a worktree: .git is a file, HEAD in the worktree's git dir, refs in the common dir
    main = tmp_path / "main" / ".git"
    (main / "refs" / "heads").mkdir(parents=True)
    (main / "refs" / "heads" / "topic").write_text(SHA2 + "\n")
    wt = main / "worktrees" / "wt"
    wt.mkdir(parents=True)
    (wt / "HEAD").write_text("ref: refs/heads/topic\n")
    (wt / "commondir").write_text("../..\n")
    w = tmp_path / "wt_checkout"
    w.mkdir()
    (w / ".git").write_text("gitdir: {}\n".format(wt))
    assert R.git_commit(w) == SHA2
    # outside any checkout, or unreadable: None, never an exception
    d = tmp_path / "nogit"
    d.mkdir()
    (d / ".git").mkdir()
    (d / ".git" / "HEAD").write_text("ref: refs/heads/gone\n")
    assert R.git_commit(d) is None
