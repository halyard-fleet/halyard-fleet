"""The rounds of a transition somebody presses by hand.

A workflow counts its steps' rounds — see `rounds`. A transition pressed by
hand counted none, and a close sent back three times reached its navigator
three times as though it were the first: the whole prompt in front again,
nothing of what the navigator had answered, and inspections that carried a
finding the navigator had already decided on.

So a pressed transition is counted too, on its branch, for as long as it keeps
coming back: while the agent it went to answered `back` or `wait`. Its next
press is then the next round, sends the transition's `followup_prompt:` when
it has one, and carries that answer. Any other answer — or one that decides
nothing, which is every answer in a project whose prompts ask for no decision
— ends it, and the next press is a first one that says no round at all.

A round counts when its message is handed to the agent. One that was never
answered is the same round when it is pressed again.

The answer is the first thing that agent says after the round reached it, its
turn over, kept as it arrives: by the time the transition is pressed again its chat has heard
other things, and the last of them is rarely the answer.

Kept per machine, beside Halyard's database.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

#: How many transitions' rounds are kept, how many of each, and how much of an
#: answer: a page or two, the way it is handed back.
KEPT = 300
ROUNDS = 20
ANSWER_LIMIT = 20_000


@dataclass(frozen=True)
class Pressed:
    """One time a pressed transition was handed to its agent."""

    at: datetime
    #: The agent's label. Its answer is the first thing that agent says next.
    to: str
    answer: str = ""
    answered: datetime | None = None


def _key(branch: str, transition: str) -> str:
    return f"{branch}||{transition}"


def _load(where: Path) -> dict:
    try:
        if not where.is_file():
            return {}
        loaded = json.loads(where.read_text(encoding="utf-8"))
    except (OSError, ValueError) as unreadable:
        logger.warning("Could not read %s: %s", where, unreadable)
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write(where: Path, noted: dict) -> None:
    if len(noted) > KEPT:
        newest = sorted(
            noted.items(),
            key=lambda item: str(item[1][-1].get("at") if item[1] else ""),
            reverse=True,
        )
        noted = dict(newest[:KEPT])
    try:
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(json.dumps(noted), encoding="utf-8")
    except OSError as unwritable:
        logger.warning("Could not keep a pressed transition's rounds: %s", unwritable)


def _time(value: object) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _read(entries: object) -> tuple[Pressed, ...]:
    found = []
    for entry in entries if isinstance(entries, list) else []:
        at = _time(entry.get("at")) if isinstance(entry, dict) else None
        if at is None or not isinstance(entry.get("to"), str):
            continue
        found.append(
            Pressed(
                at=at,
                to=entry["to"],
                answer=str(entry.get("answer") or ""),
                answered=_time(entry.get("answered")) if entry.get("answered") else None,
            )
        )
    return tuple(found)


def _entry(one: Pressed) -> dict:
    return {
        "at": one.at.isoformat(),
        "to": one.to,
        "answer": one.answer[:ANSWER_LIMIT],
        "answered": one.answered.isoformat() if one.answered else "",
    }


def before(
    where: Path, branch: str, transition: str, came_back: Callable[[str], bool]
) -> tuple[Pressed, ...]:
    """The rounds this transition has had on this branch that the next press
    follows — none when it is a first one.

    `came_back` says whether an answer sent the work back or left it waiting.
    The last round is left out when nobody answered it: pressed again, it is
    that round again.
    """
    had = _read(_load(where).get(_key(branch, transition)))
    if had and not had[-1].answer:
        had = had[:-1]
    if not had or not came_back(had[-1].answer):
        return ()
    return had


def count(
    where: Path,
    branch: str,
    transition: str,
    to: str,
    *,
    after: tuple[Pressed, ...],
    now: datetime | None = None,
) -> None:
    """Note that the round after `after` was handed to `to`. Best-effort: a
    round that cannot be written is a first round next time."""
    noted = _load(where)
    kept = [*after, Pressed(at=now or datetime.now(UTC), to=to)][-ROUNDS:]
    noted[_key(branch, transition)] = [_entry(one) for one in kept]
    _write(where, noted)


def answer(where: Path, to: str, text: str, *, now: datetime | None = None) -> bool:
    """Keep what `to` just said as its answer to the newest round still
    waiting for one. Whether there was such a round."""
    if not where.is_file() or not (text or "").strip():
        return False
    noted = _load(where)
    at = now or datetime.now(UTC)
    waiting = [
        (rounds[-1]["at"], key)
        for key, rounds in noted.items()
        if isinstance(rounds, list)
        and rounds
        and isinstance(rounds[-1], dict)
        and rounds[-1].get("to") == to
        and not rounds[-1].get("answer")
        and (_time(rounds[-1].get("at")) or at) < at
    ]
    if not waiting:
        return False
    _, key = max(waiting)
    noted[key][-1]["answer"] = text[:ANSWER_LIMIT]
    noted[key][-1]["answered"] = at.isoformat()
    _write(where, noted)
    return True
