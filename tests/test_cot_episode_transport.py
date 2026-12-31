"""Offline compatibility checks for the Codex episode transport."""

from types import SimpleNamespace

import pytest
from test_cot_episode_m1_m2 import packet, plan, response, views

from wmllm.agent.backends import InvokeResult
from wmllm.agent.backends.invoke import validate_stdlib_schema
from wmllm.dataset.cot.annotate.units import plan_units
from wmllm.dataset.cot.core.schema import (
    build_edit_schema,
    build_episode_draft_schema,
    build_episode_plan_schema,
)
from wmllm.dataset.cot.ingest.requests import episode_request
from wmllm.dataset.cot.ingest.vision import full_panel


def check_strict(node):
    assert "uniqueItems" not in node
    if node.get("type") == "object":
        assert node["additionalProperties"] is False
        assert node["required"] == list(node["properties"])
        for child in node["properties"].values():
            check_strict(child)
    if "enum" in node:
        assert "type" in node
    if "items" in node:
        check_strict(node["items"])
    for child in node.get("anyOf", ()):
        check_strict(child)


def request(p, stage, schema, data, inv):
    def invoke(req):
        check_strict(req.schema)
        validate_stdlib_schema(data, req.schema, root=req.schema)
        return InvokeResult(text="", data=data)

    client = SimpleNamespace(backend="codex_app_server", invoke=invoke)
    return episode_request(
        p,
        client,
        "test",
        stage,
        "rules",
        {"inventory": inv},
        schema,
        [("overview", 0, full_panel(views(p), p.profile))],
    )


def test_strict_plan_still_checks_unique_ids_locally():
    p = packet()
    schema = build_episode_plan_schema(window=True)
    data = dict(plan((0, p.n)), seam={"frame": 0, "continuation": False, "aliases": []})
    out = request(p, "episode_plan", schema, data, [])
    assert out == data and out["spans"][0]["confirm"] is None
    data["spans"][0]["object_ids"] *= 2
    with pytest.raises(ValueError):
        request(p, "episode_plan", schema, data, [])


def test_nullable_inventory_and_edits_return_to_original_schema():
    p = packet()
    g = plan((0, p.n))
    units, _ = plan_units(p, g)
    (u,) = units
    inv = [*g["inventory"], {"id": "unseen"}]
    schema = build_episode_draft_schema(p.profile, u.required_states, 1)
    data = response(p.profile.effectors, u.required_states, 1)
    for state in data["states"].values():
        state["objects"]["unseen"] = None
    draft = request(p, "episode_unit", schema, data, inv)
    assert all("unseen" not in state["objects"] for state in draft["states"].values())
    edit = build_edit_schema(p.profile, u)
    changes = {
        key: None for key in schema["properties"]["actions"]["items"]["properties"]
    }
    changes["name"] = "Reach forward"
    patch = {
        "states": {str(t): None for t in u.required_states},
        "actions": {"0": changes},
    }
    restored = request(p, "episode_self_check", edit, patch, inv)
    assert restored == {"actions": {"0": {"name": "Reach forward"}}, "states": {}}
