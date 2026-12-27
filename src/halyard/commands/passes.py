"""Where a command last passed, for one that need not run again.

A close that comes round a second time for a line in a report ran the whole
end-to-end suite again, seven minutes of it, on code nobody had touched. So a
command can say which files cannot change its result — `unaffected_by:
[docs/**]` — and a transition does not run it again while it last passed on
this branch and every file changed since is one of those.

Written the cautious way round, and only for a command that asks. A command
left out by mistake shows red as green, which an inspection left out never
does: so nothing is skipped by naming what a command reads, only by naming
what it does not, and anything else that changed runs it. A command that
names nothing runs every time.

Only a pass is kept, with the command line it was a pass of, and only when the
files stood the same after the commands as before them. Kept per machine,
beside Halyard's database: a machine that has not seen a command pass on a
branch runs it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from halyard import frame

logger = logging.getLogger(__name__)

#: How many passes are kept: one per command, per branch.
PASSES = 500


@dataclass(frozen=True)
class Pass:
    """A command's last pass on a branch: when, on which files, and as which line."""

    at: datetime
    head: str
    tree: str
    line: str


def _key(branch: str, command: str) -> str:
    return f"{branch}||{command}"


def _load(where: Path) -> dict:
    try:
        if not where.is_file():
            return {}
        loaded = json.loads(where.read_text(encoding="utf-8"))
    except (OSError, ValueError) as unreadable:
        logger.warning("Could not read %s: %s", where, unreadable)
        return {}
    return loaded if isinstance(loaded, dict) else {}


def last(where: Path, branch: str, command: str) -> Pass | None:
    """This command's last pass on this branch, or None."""
    entry = _load(where).get(_key(branch, command))
    if not isinstance(entry, dict):
        return None
    try:
        at = datetime.fromisoformat(str(entry.get("at")))
    except ValueError:
        return None
    tree, line = entry.get("tree"), entry.get("line")
    if not isinstance(tree, str) or not tree or not isinstance(line, str):
        return None
    return Pass(at=at, head=str(entry.get("head") or ""), tree=tree, line=line)


def keep(where: Path, branch: str, command: str, passed: Pass) -> None:
    """Note a pass. Best-effort: one that cannot be written means the command
    runs next time, and costs nothing else."""
    noted = _load(where)
    noted[_key(branch, command)] = {
        "at": passed.at.isoformat(),
        "head": passed.head,
        "tree": passed.tree,
        "line": passed.line,
    }
    if len(noted) > PASSES:
        newest = sorted(noted.items(), key=lambda item: str(item[1].get("at") or ""), reverse=True)
        noted = dict(newest[:PASSES])
    try:
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps(noted), encoding="utf-8")
    except OSError as unwritable:
        logger.warning("Could not keep where %s last passed on %s: %s", command, branch, unwritable)


def still_passed(
    project: Path,
    passed: Pass | None,
    line: str,
    unaffected_by: Sequence[str],
    now: frame.Tree,
) -> str:
    """Why a command need not run again — when it passed, on which files, and
    what has changed since — or empty when it has to run.

    It runs whenever that cannot be said for certain: it names nothing that
    leaves it unaffected, has no pass here, was a different line then, the
    files it passed on are gone, or git cannot compare the two.
    """
    if not unaffected_by or passed is None or passed.line != line:
        return ""
    if not frame.kept(project, passed.tree):
        return ""
    could_matter = frame.touched(project, passed.tree, now.content_id, outside=unaffected_by)
    changed = frame.touched(project, passed.tree, now.content_id)
    if could_matter is None or changed is None or could_matter:
        return ""
    local = passed.at.astimezone()
    when = f"{local:%b} {local.day} {local:%H:%M}"
    since = (
        f"{len(changed)} file{'' if len(changed) == 1 else 's'} changed since, all under "
        f"{', '.join(unaffected_by)}"
        if changed
        else "nothing changed since"
    )
    return f"passed {when} on content {passed.tree[: frame.SHOWN]} · {since}"
