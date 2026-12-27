"""Tests for `halyard.commands.passes` — a command that need not run again.

Seen on a close that came round again for a line in a report: the end-to-end
suite ran once more, on code nobody had touched. In a real repository here,
because the point is what git says changed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from halyard import commands, transitions
from halyard.commands import Command, Result, passes
from halyard.core.config_file import Transition


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def a_project(tmp_path: Path) -> Path:
    repo = tmp_path / "project"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "Tester")
    (repo / "docs").mkdir()
    (repo / "docs" / "report.md").write_text("# report\n")
    (repo / "loader.py").write_text("rows = []\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "the base")
    git(repo, "switch", "-qc", "501-delivery")
    return repo


class Running:
    """A `Runner` that says how each command ends, and keeps which ones ran."""

    def __init__(
        self, repo: Path, *, exits: dict[str, int] | None = None, writes: str = ""
    ) -> None:
        self.repo, self.exits, self.writes = repo, exits or {}, writes
        self.ran: list[str] = []

    async def run(self, command: Command) -> Result:
        self.ran.append(command.name)
        if self.writes:
            (self.repo / self.writes).write_text("written by the command\n")
        code = self.exits.get(command.name, 0)
        return Result(ok=code == 0, output="12 passed", seconds=1.0, exit_code=code)


class Delivered:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def to_seat(self, label: str, text: str) -> None:
        self.sent.append(text)


CLOSE = Transition(name="close", commands=("e2e", "unit"))
LINES = {"e2e": "make e2e", "unit": "make test"}
DOCS = {"e2e": ("docs/**",)}


async def close(repo: Path, kept: Path, runner: Running, **more) -> str:
    delivery = Delivered()
    await transitions.take(
        CLOSE,
        project=repo,
        context=[],
        note="",
        reply="Delivered.",
        arrived="15:47",
        sender="drv (driver)",
        recipient_label="nav",
        recipient="nav (navigator)",
        project_inspections={},
        project_commands=more.pop("lines", LINES),
        runner=runner,
        asker=None,
        model="sonnet",
        timeout=5,
        delivery=delivery,
        passed=kept,
        unaffected=more.pop("unaffected", DOCS),
        **more,
    )
    [sent] = delivery.sent
    return sent


async def test_a_command_that_passed_is_not_run_again_for_files_that_cannot_affect_it(
    tmp_path: Path,
) -> None:
    """The one that names nothing runs every time. The line says it was not
    run, when it passed and on what — never in the words of one that ran."""
    repo = a_project(tmp_path)
    kept = tmp_path / "passes.json"
    await close(repo, kept, Running(repo))
    (repo / "docs" / "report.md").write_text("# report\n\nA line more.\n")
    runner = Running(repo)

    sent = await close(repo, kept, runner)

    assert runner.ran == ["unit"]
    [line] = [each for each in sent.splitlines() if "make e2e" in each]
    assert "Not run again e2e: make e2e · passed " in line
    assert " · 1 file changed since, all under docs/**" in line
    assert "Ran e2e" not in sent and "exit 0" not in line
    assert "Ran unit: make test · exit 0 (passed)" in sent


async def test_any_other_file_changed_runs_it(tmp_path: Path) -> None:
    repo = a_project(tmp_path)
    kept = tmp_path / "passes.json"
    await close(repo, kept, Running(repo))
    (repo / "docs" / "report.md").write_text("# more\n")
    (repo / "loader.py").write_text("rows = [1]\n")
    runner = Running(repo)

    await close(repo, kept, runner)

    assert runner.ran == ["e2e", "unit"]


async def test_a_command_that_did_not_pass_runs_again(tmp_path: Path) -> None:
    repo = a_project(tmp_path)
    kept = tmp_path / "passes.json"
    await close(repo, kept, Running(repo, exits={"e2e": 1}))
    runner = Running(repo)

    await close(repo, kept, runner)

    assert runner.ran == ["e2e", "unit"]
    assert passes.last(kept, "501-delivery", "e2e") is not None


async def test_a_command_whose_line_changed_runs_again(tmp_path: Path) -> None:
    repo = a_project(tmp_path)
    kept = tmp_path / "passes.json"
    await close(repo, kept, Running(repo))
    runner = Running(repo)

    await close(repo, kept, runner, lines={**LINES, "e2e": "make e2e SCOPE=all"})

    assert runner.ran == ["e2e", "unit"]


async def test_no_pass_is_kept_when_the_files_changed_while_the_commands_ran(
    tmp_path: Path,
) -> None:
    """What it passed on is then not what is there, and nobody ran it on that."""
    repo = a_project(tmp_path)
    kept = tmp_path / "passes.json"

    await close(repo, kept, Running(repo, writes="generated.py"))

    assert passes.last(kept, "501-delivery", "e2e") is None


async def test_a_pass_is_the_branch_s_own(tmp_path: Path) -> None:
    repo = a_project(tmp_path)
    kept = tmp_path / "passes.json"
    await close(repo, kept, Running(repo))
    git(repo, "switch", "-qc", "502-other")
    runner = Running(repo)

    await close(repo, kept, runner)

    assert runner.ran == ["e2e", "unit"]


async def test_a_project_that_names_nothing_keeps_nothing(tmp_path: Path) -> None:
    repo = a_project(tmp_path)
    kept = tmp_path / "passes.json"

    await close(repo, kept, Running(repo), unaffected={})

    assert not kept.exists()


def test_not_run_again_is_a_word_of_its_own() -> None:
    """Neither a pass on these files, nor the absence of a result that stops a
    transition."""
    result = Result(ok=True, output="passed Dec 27 10:00", seconds=0.0, passed_before="passed x")

    assert commands.outcome(result) == commands.PASSED_BEFORE
    assert commands.PASSED_BEFORE not in (commands.PASSED, commands.NOT_RUN)
    assert commands.summary("e2e", "make e2e", result) == "Not run again e2e: make e2e · passed x"
