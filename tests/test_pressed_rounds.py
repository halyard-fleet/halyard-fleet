"""Tests for `halyard.transitions.pressed` — the rounds of a transition
somebody presses by hand."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from halyard.transitions import pressed

AT = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)


def came_back(said: str) -> bool:
    return said.strip().splitlines()[-1] == "back"


def test_a_first_press_follows_nothing(tmp_path: Path) -> None:
    assert pressed.before(tmp_path / "rounds.json", "501-delivery", "close", came_back) == ()


def test_a_round_sent_back_is_followed_by_the_next(tmp_path: Path) -> None:
    kept = tmp_path / "rounds.json"
    pressed.count(kept, "501-delivery", "close", "nav", after=(), now=AT)

    assert pressed.answer(kept, "nav", "A2 is open.\n\nback", now=AT + timedelta(minutes=9))

    [first] = pressed.before(kept, "501-delivery", "close", came_back)
    assert (first.to, first.answer) == ("nav", "A2 is open.\n\nback")
    assert first.answered == AT + timedelta(minutes=9)


def test_an_answer_is_the_first_thing_the_agent_says_after_the_round(tmp_path: Path) -> None:
    """What it says later, about something else, is not its answer."""
    kept = tmp_path / "rounds.json"
    pressed.count(kept, "501-delivery", "close", "nav", after=(), now=AT)
    pressed.answer(kept, "nav", "back", now=AT + timedelta(minutes=9))

    assert not pressed.answer(kept, "nav", "Unrelated.", now=AT + timedelta(minutes=20))
    assert pressed.before(kept, "501-delivery", "close", came_back)[-1].answer == "back"


def test_another_agent_s_words_answer_nothing(tmp_path: Path) -> None:
    kept = tmp_path / "rounds.json"
    pressed.count(kept, "501-delivery", "close", "nav", after=(), now=AT)

    assert not pressed.answer(kept, "drv", "back", now=AT + timedelta(minutes=1))


def test_a_round_nobody_answered_is_that_round_again(tmp_path: Path) -> None:
    kept = tmp_path / "rounds.json"
    pressed.count(kept, "501-delivery", "close", "nav", after=(), now=AT)
    pressed.answer(kept, "nav", "back", now=AT + timedelta(minutes=9))
    first = pressed.before(kept, "501-delivery", "close", came_back)
    pressed.count(kept, "501-delivery", "close", "nav", after=first, now=AT + timedelta(hours=1))

    assert pressed.before(kept, "501-delivery", "close", came_back) == first


def test_any_other_answer_ends_it(tmp_path: Path) -> None:
    """Forward, or no decision at all — which is every answer where the
    prompts ask for none: the next press is a first one."""
    kept = tmp_path / "rounds.json"
    pressed.count(kept, "501-delivery", "close", "nav", after=(), now=AT)
    pressed.answer(kept, "nav", "Closed.", now=AT + timedelta(minutes=9))

    assert pressed.before(kept, "501-delivery", "close", came_back) == ()


def test_rounds_are_a_branch_s_and_a_transition_s_own(tmp_path: Path) -> None:
    kept = tmp_path / "rounds.json"
    pressed.count(kept, "501-delivery", "close", "nav", after=(), now=AT)
    pressed.answer(kept, "nav", "back", now=AT + timedelta(minutes=9))

    assert pressed.before(kept, "502-other", "close", came_back) == ()
    assert pressed.before(kept, "501-delivery", "review", came_back) == ()


def test_a_long_answer_is_cut_and_old_transitions_are_dropped(tmp_path: Path, monkeypatch) -> None:
    kept = tmp_path / "rounds.json"
    monkeypatch.setattr(pressed, "KEPT", 2)
    for minute, branch in enumerate(("a", "b", "c")):
        pressed.count(kept, branch, "close", "nav", after=(), now=AT + timedelta(minutes=minute))
    pressed.answer(
        kept, "nav", "x" * (pressed.ANSWER_LIMIT + 5) + "\nback", now=AT + timedelta(hours=1)
    )

    assert pressed.before(kept, "a", "close", lambda said: True) == ()
    [last] = pressed.before(kept, "c", "close", lambda said: True)
    assert len(last.answer) == pressed.ANSWER_LIMIT
