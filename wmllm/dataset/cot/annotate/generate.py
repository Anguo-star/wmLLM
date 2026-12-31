"""One public observation per teacher decision, with bounded same-observation corrections."""

from __future__ import annotations

from dataclasses import replace

from wmllm.agent.backends.invoke import validate_request_messages_and_frames

from ..validation.generate import (
    LEGACY_DISTILL,
    LEGACY_SCHEMA,
    LEGACY_V1,
    SLOW,
    THINK_FIELDS,
    VERSION,
    build_rethink_request,
    correction_request,
    executed_prefix,
    natural_reply,
    parse_teacher_reply,
    public_request,
)

__all__ = ["SLOW", "THINK_FIELDS", "build_request", "build_rethink_request", "decide"]


def build_request(
    instruction,
    observation,
    turns,
    *,
    mode,
    limit,
    effort,
    include_subtask=True,
    legacy=False,
    version=VERSION,
    profile=None,
):
    feedback = turns[-1]["execution"]["feedback"] if turns else None
    request, prompt, fast = public_request(
        instruction,
        observation,
        executed_prefix(turns, profile=profile),
        feedback,
        profile=profile,
        mode=mode,
        limit=limit,
        effort=effort,
        include_subtask=include_subtask,
        version=LEGACY_DISTILL if legacy else version,
    )
    validate_request_messages_and_frames(request)
    return request, prompt, fast


def _legacy_reply_text(data):
    if not isinstance(data, dict) or not all(isinstance(value, str) for value in data.values()):
        raise ValueError("Expected a JSON object with string fields")
    if set(data) == {*THINK_FIELDS, "action_json"}:
        fields = THINK_FIELDS
    elif set(data) == {"think", "action_json"}:
        fields = ("think",)
    elif set(data) == {"reply"}:
        return data["reply"]
    else:
        raise ValueError("Unexpected teacher reply fields")

    paragraphs = []
    for key in fields:
        paragraph = data[key].strip().removeprefix("<think>").removesuffix("</think>").strip()
        if not paragraph:
            raise ValueError(f"Empty reasoning field {key}")
        paragraphs.append(paragraph)
    think = "\n".join(paragraphs)
    return f"<think>\n{think}\n</think>\n\n{data['action_json'].strip()}"


def decide(
    request, invoke, attempts, *, mode, limit, include_subtask=True, fixed_action_json=None, profile=None
):
    if request.schema != LEGACY_SCHEMA:
        return _natural_decision(
            request,
            invoke,
            attempts,
            mode=mode,
            limit=limit,
            include_subtask=include_subtask,
            fixed_action_json=fixed_action_json,
            profile=profile,
        )
    # Historical attempts and their correction bytes are part of the replay key.
    for retry in range(2):
        if retry:
            user = request.messages[1]
            correction = (
                "\nRetry once from this identical observation. Fill all four reasoning fields. "
                "Check the requested kind, step count, units, nonzero fields and exact compact syntax."
            )
            request = replace(
                request, messages=[request.messages[0], dict(user, content=user["content"] + correction)]
            )
        result = invoke(request)
        attempt = {"raw_text": result.text, "repair": bool(retry)}
        attempts.append(attempt)
        try:
            raw = _legacy_reply_text(result.data)
            attempt["raw_text"] = raw
            return parse_teacher_reply(
                raw,
                request_mode=mode,
                max_steps_per_turn=limit,
                include_subtask=include_subtask,
                version=LEGACY_DISTILL if request.schema_name == "distill_control" else LEGACY_V1,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            attempt["rejection"] = str(exc)
            if retry:
                raise ValueError("invalid_teacher_reply") from exc


def _natural_decision(request, invoke, attempts, **settings):
    user = next(msg["content"] for msg in request.messages if msg["role"] == "user")
    maximum = 3 if settings["fixed_action_json"] is not None else 2
    current = request
    for retry in range(maximum):
        result = invoke(current)
        attempt = {"raw_text": result.text, "repair": bool(retry)}
        attempts.append(attempt)
        try:
            teacher = natural_reply(
                result.data,
                has_history="\nExecuted prefix (oldest first)\n" in user,
                has_feedback="\nFeedback: " in user,
                **settings,
            )
            attempt["raw_text"] = teacher["raw_text"]
            return teacher
        except (ValueError, TypeError, OverflowError) as exc:
            attempt["rejection"] = str(exc)
            if retry + 1 == maximum:
                raise ValueError(f"invalid_teacher_reply: {exc}") from exc
            current = correction_request(request, str(exc), retry + 1)
