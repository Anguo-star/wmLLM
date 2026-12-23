"""Read published cot-data actions only. The annotator owns its queue and releases."""

import json
import os
from pathlib import Path

from wmllm.real2sim import inspatio_runtime


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _catalog(root):
    for path in sorted(root.glob("*/*/index.jsonl")):
        if path.resolve() != path or not path.is_file():
            continue
        release = path.parent
        episodes = {}
        for row in _rows(path):
            episode = row["episode"]
            if type(episode) is not int or episode in episodes:
                raise ValueError("发布索引中的轨迹编号无效或重复")
            episodes[episode] = row
        if episodes:
            yield release.relative_to(root).as_posix(), episodes


def published(dataset=None, episode=None):
    """Expose only indexed releases. Never accept a file path from the browser."""
    default = inspatio_runtime() / "cot-data"
    root = (Path(os.environ.get("WM_COT_DATA") or default) / "datasets").resolve()
    try:
        releases = dict(_catalog(root))
        if dataset is None:
            return {
                key: [
                    {k: row[k] for k in ("episode", "task", "actions")}
                    for row in episodes.values()
                ]
                for key, episodes in releases.items()
            }

        entry = releases[dataset][int(episode)]
        folder = root / dataset
        path = folder / entry["path"]
        if (
            not path.is_relative_to(folder / "episodes")
            or path.resolve() != path
            or path.name != "cot_actions.jsonl"
            or not path.is_file()
        ):
            raise ValueError("请检查已发布的动作文件")
        actions = []
        for row in _rows(path):
            if row["source"]["episode_id"] != entry["episode"]:
                raise ValueError("轨迹编号与发布索引不一致")
            action, result = row["action"], row["result"]
            actions.append(
                {
                    "name": action["name"],
                    "motion": action["description"],
                    "start": action["start_frame"],
                    "end": result["action_end_frame"],
                    "confirmed": result["confirmed_frame"],
                    "reasoning": row.get("transition_reasoning"),
                    "outcome": result["outcome"],
                    "changes": result.get("related_object_changes", []),
                    "memory": row.get("memory_update", []),
                }
            )
        if len(actions) != entry["actions"] or not actions:
            raise ValueError("动作数与发布索引不一致")
        return actions
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise ValueError("无法读取该发布记录，请检查发布索引和动作文件") from exc
