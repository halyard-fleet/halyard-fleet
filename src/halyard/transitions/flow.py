"""Taking a transition: its commands, then its inspections, then the message, then the seat."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from halyard import frame, inspections
from halyard.commands import NOT_RUN, PASSED, Command, Result, outcome, passes, summary
from halyard.core.config_file import ModelChoice, Transition
from halyard.inspections import shares as sharing
from halyard.tasks.branches import current
from halyard.transitions import rounds
from halyard.transitions.message import compose
from halyard.transitions.spec import Delivery, Handed, Previous, Runner

logger = logging.getLogger(__name__)


async def take(
    transition: Transition,
    *,
    project: Path,
    context: list[str],
    note: str,
    reply: str | None,
    arrived: str,
    sender: str,
    recipient_label: str,
    recipient: str,
    project_inspections: Mapping[str, Path],
    asker: inspections.Asker | None,
    model: str,
    timeout: float,
    delivery: Delivery,
    effort: str | None = None,
    models: Mapping[str, ModelChoice] | None = None,
    project_commands: Mapping[str, str] | None = None,
    project_not_run: Mapping[str, Sequence[int]] | None = None,
    runner: Runner | None = None,
    round_number: int | None = None,
    expected: int | None = None,
    previous: Previous | None = None,
    keeper: inspections.Keeper | None = None,
    step: str = "",
    shares: Path | None = None,
    base: str = "",
    paths: Mapping[str, Sequence[str]] | None = None,
    inspections_unaffected: Mapping[str, Sequence[str]] | None = None,
    passed: Path | None = None,
    unaffected: Mapping[str, Sequence[str]] | None = None,
    carried: Callable[[], Awaitable[None]] | None = None,
    findings: Sequence[str] = (),
    labeller: inspections.Labeller | None = None,
) -> Handed:
    """Run a transition's commands, then its inspections, write the message, deliver it.

    The one place the parts of a transition meet, in this order, each handed what
    came before it. The commands run first, one after another, where the
    project is; what each did becomes a line of the envelope, so the inspections read
    Halyard's own run rather than setting out to make one. A command that fails
    is reported and the transition goes on — whoever receives it has to see that it
    failed.

    A command that did not run — no result at all, see `running.outcome` — stops
    the transition there: the commands after it, the inspections and the
    delivery are all skipped, and `Handed.stopped` says why. Inspections over
    a run that never happened would read green in nothing.

    The inspections run side by side, each a turn of its own, and all before
    the message is written: the seat receives the reply and what they made of
    it together. An inspection that could not run goes as unmeasured rather than
    being left out — the project's prompts say an unmeasured line is not a
    clean one, and the reader has to see it to know that.

    `round_number` is which round of a workflow's step this is, this one
    included, and None for a transition pressed by hand, which counts nothing —
    see `halyard.transitions.rounds`. From the second round on, a transition with a
    `followup_prompt:` sends that in place of its `prompt:`, and `previous`
    carries what the seat said back to the round before. `expected` is how many
    rounds the step allows. `keeper` keeps each inspection it runs — see
    `halyard.inspections.record`. `step` names the workflow's step this is, for
    the message's first line, and is empty for a transition pressed by hand.

    Each inspection runs on `model` at `effort`, unless `models` — the
    project's own, by inspection — names another for it.

    The envelope names the transition, and the branch since its `base` — the
    project's `base:`, or the remote's default branch. With `shares`, the file
    where each inspection's mark is kept, every inspection is also told its own
    share — what changed since it last ran on this branch — and given its own
    last answer; the mark of each whose reads all ran moves to the files it was
    given. See `halyard.inspections.shares`.

    `paths` are the inspections that say which files they read, by name: one
    of them does not run while nothing under its paths changed since its mark,
    and its last answer goes on in its place, headed as from then.
    `inspections_unaffected` are the ones that say it the other way round:
    which files cannot change their answer. `carried` is told of each, for
    whatever counts the inspections as they answer.

    `findings` are the project's own phrases for an answer that found
    something, and `labeller` puts the inspection's label on the task for one
    — see `halyard.inspections.run`. An inspection not run again labels
    nothing: it found nothing new.

    `unaffected` are the commands that say which files cannot change their
    result, by name, and `passed` the file where each one's last pass on this
    branch is kept: one of them is not run again while every file changed
    since is among those. See `halyard.commands.passes`.
    """
    lines = project_commands or {}
    branch = (
        await asyncio.to_thread(current, project)
        if shares is not None or passed is not None
        else None
    )
    # Where the files stand before anything runs: what a command's last pass
    # is compared with.
    before = (
        await asyncio.to_thread(frame.tree, project)
        if passed is not None
        and branch
        and any(n in (unaffected or {}) for n in transition.commands)
        else None
    )
    again: dict[str, str] = {}
    if before is not None and passed is not None and branch:
        for name in transition.commands:
            if why := await asyncio.to_thread(
                passes.still_passed,
                project,
                passes.last(passed, branch, name),
                lines.get(name, ""),
                (unaffected or {}).get(name, ()),
                before,
            ):
                again[name] = why
    ran, stopped = await run_commands(
        transition.commands,
        lines=lines,
        not_run=project_not_run or {},
        runner=runner,
        about=f"Transition {transition.name}",
        passed_before=again,
    )
    if stopped is not None:
        return Handed("", (), ran, stopped=stopped)
    # Where the files stand once the commands have run: what the inspections
    # are given, and what each one's mark moves to.
    now = await asyncio.to_thread(frame.tree, project)
    if before is not None and now is not None and passed is not None and branch:
        noted = [
            command
            for command, result in ran
            if command.name in (unaffected or {})
            and not result.passed_before
            and outcome(result, command.not_run) == PASSED
        ]
        if noted and before.content_id != now.content_id:
            # What they passed on is not what is here now: a pass kept for
            # either would be a pass on files nobody ran them on.
            logger.info(
                "Transition %s: %s passed and no pass is kept, since the files changed "
                "while the commands ran",
                transition.name,
                ", ".join(command.name for command in noted),
            )
            noted = []
        for command in noted:
            await asyncio.to_thread(
                passes.keep,
                passed,
                branch,
                command.name,
                passes.Pass(
                    at=datetime.now(UTC), head=now.head_id, tree=now.content_id, line=command.line
                ),
            )
    branched = await asyncio.to_thread(frame.base, project, base) if now is not None else None
    envelope = [
        *context,
        f"Transition: {transition.name}",
        *([sharing.base_line(project, branched, now)] if now is not None else []),
        *([f"Round: {rounds.shown(round_number, expected)}"] if round_number else []),
        *(summary(c.name, c.line, r, c.not_run) for c, r in ran),
    ]
    marked = shares if branch else None
    told: dict[str, sharing.Share] = {}
    kept_answers: dict[str, inspections.Answer] = {}
    if now is not None and transition.inspections:
        for name in transition.inspections:
            mark = (
                await asyncio.to_thread(sharing.last, marked, branch, name)
                if marked is not None and branch
                else None
            )
            told[name] = await asyncio.to_thread(
                partial(sharing.share, project, mark, base=branched, now=now)
            )
            why = await asyncio.to_thread(
                partial(
                    sharing.untouched,
                    project,
                    mark,
                    (paths or {}).get(name, ()),
                    unaffected_by=(inspections_unaffected or {}).get(name, ()),
                    base=branched,
                    now=now,
                )
            )
            if why and mark is not None and reply is not None and asker is not None:
                where = project_inspections[name]
                kept_answers[name] = inspections.Answer(
                    name,
                    where,
                    await asyncio.to_thread(frame.version, where, project),
                    text=mark.answer,
                    carried=why,
                )
                if carried is not None:
                    await carried()

    answered = (
        f"{previous.seat}'s answer to round {previous.number}, from {previous.at}:"
        f"\n\n{previous.text}"
        if previous is not None and previous.text is not None
        else ""
    )
    asked = await run_inspections(
        tuple(name for name in transition.inspections if name not in kept_answers),
        project_inspections=project_inspections,
        project=project,
        context=envelope,
        note=note,
        reply=reply,
        asker=asker,
        model=model,
        effort=effort,
        models=models,
        timeout=timeout,
        about=f"transition {transition.name}, {sender}'s reply from {arrived}",
        transition=transition.name,
        keeper=keeper,
        shares=told,
        answered=answered,
        findings=findings,
        labeller=labeller,
    )
    ran_now = {answer.name: answer for answer in asked}
    answers = tuple(
        ran_now[name] if name in ran_now else kept_answers[name] for name in transition.inspections
    )
    if marked is not None and branch and now is not None:
        for answer in asked:
            if answer.status is not inspections.Status.COMPLETE:
                # Not read whole: its share stays, and the next run's is wider.
                continue
            await asyncio.to_thread(
                sharing.keep,
                marked,
                branch,
                answer.name,
                sharing.Mark(
                    at=datetime.now(UTC),
                    head=now.head_id,
                    tree=now.content_id,
                    base=branched.commit if branched is not None else "",
                    given=told[answer.name].given if answer.name in told else "",
                    answer=answer.text or "",
                    transition=transition.name,
                ),
            )

    written = transition.prompt
    if round_number is not None and round_number > 1 and transition.followup_prompt:
        written = transition.followup_prompt
    prompt, prompt_ref = "", ""
    if written:
        prompt = frame.read(written, project)
        revision = await asyncio.to_thread(frame.version, written, project)
        prompt_ref = f"{written} @ {revision}" + ("" if prompt else " — could not be read")

    text = compose(
        transition.name,
        recipient=recipient,
        sender=sender,
        arrived=arrived,
        context=envelope,
        note=note,
        prompt=prompt,
        prompt_ref=prompt_ref,
        answers=answers,
        reply=reply,
        ran=ran,
        previous=previous,
        step=step,
        given={name: share.given for name, share in told.items()},
    )
    await delivery.to_seat(recipient_label, text)
    logger.info(
        "Transition %s: %s → %s, %d chars, inspections: %s · %s",
        transition.name,
        sender,
        recipient,
        len(text),
        ", ".join(f"{a.name} {_went(a)}" for a in answers) or "none",
        " · ".join(envelope),
    )
    return Handed(text, answers, tuple(ran))


def _went(answer: inspections.Answer) -> str:
    """How one inspection went, in the log's word for it."""
    if answer.carried:
        return "not run again"
    return "answered" if answer.measured else "unmeasured"


async def run_commands(
    names: Sequence[str],
    *,
    lines: Mapping[str, str],
    not_run: Mapping[str, Sequence[int]],
    runner: Runner | None,
    about: str,
    stop_at: Collection[str] = (NOT_RUN,),
    passed_before: Mapping[str, str] | None = None,
) -> tuple[tuple[tuple[Command, Result], ...], str | None]:
    """Run commands one after another, where the project is, through `runner`.

    What each did, and — when one ended in `stop_at` — the line saying what it
    did, after which nothing more runs; None when they all ran. A transition
    stops only at a command that did not run: one that failed is a result its
    seat has to see. A commit option stops at a failure too, since a failed
    check is a fact with nothing in it to weigh. `about` says whose commands
    these are, in the log. `passed_before` are the ones not run again, each
    with when it passed and why that still stands.
    """
    ran: list[tuple[Command, Result]] = []
    for name in names:
        command = Command(name=name, line=lines.get(name, ""), not_run=tuple(not_run.get(name, ())))
        if why := (passed_before or {}).get(name):
            logger.info("%s did not run %s again: %s", about, name, why)
            ran.append((command, Result(ok=True, output=why, seconds=0.0, passed_before=why)))
            continue
        if runner is None:
            result = Result(ok=False, output="nothing here can run a command", seconds=0.0)
        else:
            try:
                result = await runner.run(command)
            except Exception:
                logger.warning("%s could not run %s", about, name, exc_info=True)
                result = Result(ok=False, output="it could not be run", seconds=0.0)
        ran.append((command, result))
        ended = outcome(result, command.not_run)
        if ended in stop_at:
            last = result.output.splitlines()[-1] if result.output else ""
            logger.warning(
                "%s %s · exit %s · %.0fs · %s",
                ended.capitalize(),
                name,
                result.exit_code,
                result.seconds,
                last or "(nothing printed)",
            )
            return tuple(ran), summary(name, command.line, result, command.not_run)
    return tuple(ran), None


async def run_inspections(
    names: Sequence[str],
    *,
    project_inspections: Mapping[str, Path],
    project: Path,
    context: list[str],
    note: str,
    reply: str | None,
    asker: inspections.Asker | None,
    model: str,
    timeout: float,
    about: str,
    effort: str | None = None,
    models: Mapping[str, ModelChoice] | None = None,
    transition: str = "",
    keeper: inspections.Keeper | None = None,
    shares: Mapping[str, sharing.Share] | None = None,
    answered: str = "",
    findings: Sequence[str] = (),
    labeller: inspections.Labeller | None = None,
) -> tuple[inspections.Answer, ...]:
    """Run inspections side by side over `reply`, each a turn of its own.

    Each on `model` at `effort`, unless `models` — the project's own, by
    inspection — names another for it. With nothing to take a turn, or nothing
    to read, each comes back not run, saying why, rather than being left out:
    a missing answer reads exactly like a clean one. `shares` is each one's own
    share and last answer, when a transition keeps them, and `answered` what
    the round before was answered with.
    """
    if not names:
        return ()
    if asker is None or reply is None:
        why = "no runtime here can take a one-shot turn" if asker is None else "there was no reply"
        return tuple(
            inspections.Answer(name, project_inspections[name], "not run", why=why)
            for name in names
        )
    broader = ModelChoice(model, effort)
    chosen = {name: (models or {}).get(name, ModelChoice()).over(broader) for name in names}
    return tuple(
        await asyncio.gather(
            *(
                inspections.run(
                    name,
                    project_inspections[name],
                    project=project,
                    context=[*context, *([shares[name].line] if name in (shares or {}) else [])],
                    note=note,
                    reply=reply,
                    asker=asker,
                    model=chosen[name].model or model,
                    effort=chosen[name].effort,
                    timeout=timeout,
                    about=about,
                    transition=transition,
                    keeper=keeper,
                    earlier=shares[name].earlier if name in (shares or {}) else "",
                    answered=answered,
                    findings=findings,
                    labeller=labeller,
                )
                for name in names
            )
        )
    )
