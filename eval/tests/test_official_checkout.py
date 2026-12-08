"""The official repo is at its pinned commit, with a clean tracked tree and submodules at their pinned commits."""

import subprocess

import pytest

from d3eval.fetch import checkout_pinned, checkout_problems, submodule_problems

IDENTITY = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture()
def two_commit_repo(tmp_path):
    repo = tmp_path / "official"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, *IDENTITY, "commit", "-q", "-m", "one")
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, *IDENTITY, "commit", "-q", "-m", "two")
    second = _git(repo, "rev-parse", "HEAD")
    return repo, first, second


def test_no_problems_at_the_pinned_commit_with_a_clean_tree(two_commit_repo):
    repo, first, _second = two_commit_repo
    checkout_pinned(repo, first)
    assert checkout_problems(repo, first) == []


def test_a_head_other_than_the_pin_is_reported_with_both_commits(two_commit_repo):
    repo, first, second = two_commit_repo
    problems = checkout_problems(repo, first)
    assert len(problems) == 1
    assert second in problems[0] and first in problems[0]


def test_a_modified_tracked_file_is_reported(two_commit_repo):
    repo, first, _second = two_commit_repo
    checkout_pinned(repo, first)
    (repo / "a.txt").write_text("edited\n", encoding="utf-8")
    assert any("a.txt" in problem for problem in checkout_problems(repo, first))


def test_checkout_pinned_moves_head_to_the_pin(two_commit_repo):
    repo, first, second = two_commit_repo
    assert _git(repo, "rev-parse", "HEAD") == second
    checkout_pinned(repo, first)
    assert _git(repo, "rev-parse", "HEAD") == first


def test_every_submodule_line_must_sit_at_its_pinned_commit():
    assert submodule_problems(" 1111111111111111111111111111111111111111 vendor/x (heads/main)\n") == []
    assert submodule_problems("+2222222222222222222222222222222222222222 vendor/x (heads/other)\n")
    assert submodule_problems("-3333333333333333333333333333333333333333 vendor/x\n")
    assert submodule_problems("U4444444444444444444444444444444444444444 vendor/x\n")
