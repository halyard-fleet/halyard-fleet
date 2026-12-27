"""What part of a branch each inspection is to read: what changed since it last read.

An inspection used to be told only what was uncommitted. Seen on a branch of
eleven commits: the delivery was committed before its close, and the close's
inspections had three lines to read — the delivery, 28 files, was in no
inspection's envelope. Told the whole branch instead, an inspection at a
branch's fifth close reads the four before it again, and a close runs seven.

So each inspection is told two ranges, as commands it can run as they are: the
branch since its base, which every transition's envelope carries, and its own
share — what changed since it last ran on this branch. Its mark moves only when
every read it asked for ran: one whose model did not answer, or whose reads did
not all run, leaves its mark where it was, and the next run's share is wider.

The mark belongs to the work and not to one transition. It was each
transition's own, and a delivery inspected on its way to the navigator was read
whole again at its close, by the same inspection, for the same files. Whichever
transition runs an inspection first pays for the reading, and `/inspect` by
hand reads and moves the same mark. So an inspection has to read the same
things wherever it runs: one that looks at less for some transition is another
inspection, under a name of its own.

An inspection that names its `paths:` does not run while nothing under them has
changed since its mark — nor one that names what it is `unaffected_by:`, while
nothing else has. Its last answer goes on in its place, said to be from then —
see `untouched`.

It is handed its own last answer too, with the range that answer was on. An
open finding, or a range it could not measure, is carried by the inspection
itself: what it says about either is the project's to say, and Halyard reads
none of it.

The mark is the tree the inspection was given, not a commit: work inspected
before it was committed is not inspected again for being committed after.

Kept per machine, beside Halyard's database. A machine that has not run an
inspection on a branch has no mark for it, and its share is the base's range.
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

#: Most characters kept of an inspection's last answer. It is handed back to
#: that inspection alone, and a whole answer is a page or two.
ANSWER_LIMIT = 8_000

#: How many marks are kept: one per inspection, per branch.
MARKS = 500

#: The envelope line each inspection's share is said on.
SINCE = "Since this inspection last ran here"


@dataclass(frozen=True)
class Mark:
    """Where an inspection last read a branch whole, and what it said."""

    at: datetime
    #: The commit and the tree it was given, in full.
    head: str
    tree: str
    #: The commit the branch then shared with its base, or empty.
    base: str
    #: The range it was given, as the command that shows it.
    given: str
    answer: str
    #: The transition it ran for then, or empty when it was run by hand.
    transition: str = ""


@dataclass(frozen=True)
class Share:
    """What one inspection is told of its share."""

    #: Its line in the envelope.
    line: str
    #: The range, as the command that shows it, or empty when there is none.
    given: str
    #: Its last answer here, introduced, or empty when it has none.
    earlier: str


def _key(branch: str, inspection: str) -> str:
    return f"{branch}||{inspection}"


def _entry(noted: dict, branch: str, inspection: str) -> dict | None:
    """This inspection's mark on this branch — or, from before marks were the
    work's, the newest of the ones its transitions each kept, so a branch
    under way when Halyard was updated is not read whole again."""
    entry = noted.get(_key(branch, inspection))
    if isinstance(entry, dict):
        return entry
    older = [
        dict(value, transition=key[len(branch) + 1 : -len(inspection) - 1])
        for key, value in noted.items()
        if isinstance(value, dict)
        and key.startswith(f"{branch}|")
        and key.endswith(f"|{inspection}")
        and len(key) > len(branch) + len(inspection) + 2
    ]
    return max(older, key=lambda value: str(value.get("at") or ""), default=None)


def _load(where: Path) -> dict:
    try:
        if not where.is_file():
            return {}
        loaded = json.loads(where.read_text(encoding="utf-8"))
    except (OSError, ValueError) as unreadable:
        logger.warning("Could not read %s: %s", where, unreadable)
        return {}
    return loaded if isinstance(loaded, dict) else {}


def last(where: Path, branch: str, inspection: str) -> Mark | None:
    """Where this inspection last read this branch, or None."""
    entry = _entry(_load(where), branch, inspection)
    if entry is None:
        return None
    try:
        at = datetime.fromisoformat(str(entry.get("at")))
    except ValueError:
        return None
    tree, head = entry.get("tree"), entry.get("head")
    if not isinstance(tree, str) or not isinstance(head, str) or not tree:
        return None
    return Mark(
        at=at,
        head=head,
        tree=tree,
        base=str(entry.get("base") or ""),
        given=str(entry.get("given") or ""),
        answer=str(entry.get("answer") or ""),
        transition=str(entry.get("transition") or ""),
    )


def keep(where: Path, branch: str, inspection: str, mark: Mark) -> None:
    """Move this inspection's mark. Best-effort: a mark that cannot be written
    leaves the next share wider, and costs nothing else."""
    noted = _load(where)
    noted[_key(branch, inspection)] = {
        "at": mark.at.isoformat(),
        "head": mark.head,
        "tree": mark.tree,
        "base": mark.base,
        "given": mark.given,
        "answer": mark.answer[:ANSWER_LIMIT],
        "transition": mark.transition,
    }
    if len(noted) > MARKS:
        # Oldest out, by the time written into each.
        newest = sorted(noted.items(), key=lambda item: str(item[1].get("at") or ""), reverse=True)
        noted = dict(newest[:MARKS])
    try:
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps(noted), encoding="utf-8")
    except OSError as unwritable:
        logger.warning("Could not keep where %s last read %s: %s", inspection, branch, unwritable)


def _when(at: datetime) -> str:
    local = at.astimezone()
    return f"{local:%b} {local.day} {local:%H:%M}"


def _short(ident: str) -> str:
    return ident[: frame.SHOWN]


def base_line(project: Path, found: frame.Base | None, now: frame.Tree) -> str:
    """The branch since its base, for every transition's envelope."""
    if found is None:
        return "Base: none found — no `base:` set, no origin/HEAD, and no main or master"
    commits = f"{found.commits} commit{'' if found.commits == 1 else 's'} since"
    since = frame.changed(project, found.commit, now.content_id)
    return (
        f"Base: {found.ref} at {_short(found.commit)} · {commits} · {since} — "
        f"git diff {_short(found.commit)} {now.content}"
    )


def share(project: Path, mark: Mark | None, *, base: frame.Base | None, now: frame.Tree) -> Share:
    """One inspection's share: what changed since its mark, or the base's range
    when it has none here — said, so a share as wide as the branch is not
    taken for a small one."""
    from_base = f"git diff {_short(base.commit)} {now.content}" if base is not None else ""
    if mark is None:
        whole = "its share is the base's range" if base else "no base was found either"
        return Share(
            f"{SINCE}: it has not, on this branch on this machine — {whole}", from_base, ""
        )
    when = _when(mark.at)
    earlier = (
        f"This inspection's last answer here, at {when}, {_ran_for(mark)}"
        + (f", on {mark.given}" if mark.given else "")
        + f":\n\n{mark.answer}"
        if mark.answer
        else ""
    )
    if frame.kept(project, mark.tree):
        start, how = mark.tree, ""
    elif frame.kept(project, mark.head):
        start, how = mark.head, ", whose files are gone, so from its HEAD then"
    else:
        whole = "its share is the base's range" if base else "no base was found either"
        return Share(f"{SINCE}: {when}, of which nothing is left — {whole}", from_base, earlier)
    merged = (
        " · the base was merged in since, so this includes the base's own changes"
        if base is not None and mark.base and mark.base != base.commit
        else ""
    )
    given = f"git diff {_short(start)} {now.content}"
    since = frame.changed(project, start, now.content_id)
    return Share(f"{SINCE}: {when}{how} · {since}{merged} — {given}", given, earlier)


def _ran_for(mark: Mark) -> str:
    return f"for transition {mark.transition}" if mark.transition else "run by hand"


def untouched(
    project: Path,
    mark: Mark | None,
    paths: Sequence[str],
    *,
    unaffected_by: Sequence[str] = (),
    base: frame.Base | None,
    now: frame.Tree,
) -> str:
    """Why an inspection that names its `paths` need not run again — when and
    on what its last answer was given, nothing under them having changed since
    — or empty when it has to run.

    One that names what it is `unaffected_by` instead is asked the other way
    round: whether anything changed that is not under those. That is the form
    for an inspection that reads most of a project, where a list of what it
    reads would leave out the directory added next month.

    It runs whenever that cannot be said for certain: it names neither, has
    no mark here or no answer in it, the files of its mark are gone, or git
    cannot compare the two. And when its answer was too long to keep whole:
    half an answer is not sent on as the answer.

    A base merged in since brings the base's own changes with it, and they are
    nobody's work on this branch. So then a file counts only if it also
    differs from the base as it is now: what came in with the merge and
    nothing else is the base's, and leaves the inspection where it was.
    """
    if not (paths or unaffected_by) or mark is None or not mark.answer:
        return ""
    if len(mark.answer) >= ANSWER_LIMIT or not frame.kept(project, mark.tree):
        return ""
    which = {"under": paths} if paths else {"outside": unaffected_by}
    since = frame.touched(project, mark.tree, now.content_id, **which)
    if since is None:
        return ""
    if since and base is not None and mark.base and mark.base != base.commit:
        ours = frame.touched(project, base.commit, now.content_id, **which)
        if ours is None:
            return ""
        since = tuple(name for name in since if name in set(ours))
    if since:
        return ""
    why = (
        "nothing under its paths changed"
        if paths
        else f"nothing changed but files under {', '.join(unaffected_by)}"
    )
    return f"{why} since {_when(mark.at)} · its answer then, {_ran_for(mark)}" + (
        f", on {mark.given}" if mark.given else ""
    )
