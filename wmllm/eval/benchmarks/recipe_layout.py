"""Human-readable recipe views over the shared, run-ID based benchmark archive."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path

from . import execution, registry, results
from .types import BenchmarkError, ExecutionOptions, require

_RESERVED = {"benchmarks", "runs", "verification", "_comparisons"}
_RUN_ID = re.compile(r"[0-9a-f]{32}")


def _segment(value, field):
    require(
        isinstance(value, str)
        and re.fullmatch(r"[\w+-][\w.+-]{0,127}", value)
        and ".." not in value
        and value not in _RESERVED,
        f"{field} 必须是安全的单级目录名（最多 128 个字符），不能使用保留目录名：{value!r}",
    )
    return value


def _launch_name(folders):
    seen = set()
    for folder in folders:
        for parent in (folder, *folder.parents):
            if parent in seen:
                continue
            seen.add(parent)
            path = parent / "wm_launch.json"
            if not path.is_file():
                continue
            try:
                data = results.read(path)
            except ValueError as exc:
                raise BenchmarkError(f"无法解析训练记录 {path}") from exc
            require(isinstance(data, dict), f"训练记录格式无效：{path}")
            if data.get("run_name"):
                return data["run_name"]
            for key in ("save_dir", "recipe"):
                if value := data.get(key):
                    require(isinstance(value, str), f"{path} 中的 {key} 无效")
                    return Path(value).name if key == "save_dir" else Path(value).stem
            break


def _checkpoints(folders):
    for folder in folders:
        for parent in (folder, *folder.parents):
            if match := re.fullmatch(r"checkpoint-([0-9]+)", parent.name):
                run = parent.parent
                if re.fullmatch(r"v[0-9]+-[0-9-]+", run.name):
                    run = run.parent
                yield int(match[1]), run.name
                break


def resolve_labels(checkpoint, *, name=None, iteration=None, model_name=None, recipe_path=None):
    """Keep the lexical path first. An exported hf often resolves to a hidden directory."""
    folders = ()
    if checkpoint:
        path = Path(checkpoint).absolute()
        folders = tuple(dict.fromkeys((path, path.resolve())))
    checkpoints = list(_checkpoints(folders))
    if name in (None, "auto"):
        name = (
            _launch_name(folders)
            or (checkpoints[0][1] if checkpoints else None)
            or model_name
            or (Path(recipe_path).stem if recipe_path else None)
            or (folders[-1].name if folders else None)
        )
    if iteration in (None, "auto"):
        iteration = f"iter-{checkpoints[0][0]}" if checkpoints else "base"
    else:
        if type(iteration) is int:
            require(iteration >= 0, "iter 必须是非负步数或目录名")
            iteration = str(iteration)
        iteration = _segment(iteration, "iter")
        if numeric := re.fullmatch(r"(?:iter-)?([0-9]+)", iteration):
            step = int(numeric[1])
            for actual, _ in checkpoints:
                require(step == actual, f"iter-{step} 与 MODEL_DIR 中的 checkpoint-{actual} 不一致")
            iteration = f"iter-{step}"
    return _segment(name, "name"), _segment(iteration, "iter")


def namespace(options, base_key=None):
    """The default key and child namespace do not depend on rank or GPU topology."""
    fields = ("named-v1", options.name, options.iter, options.checkpoint_identity, base_key)
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()[:32]


def with_run_key(options):
    if options.layout == "named" and not options.run_id:
        # The launcher forwards even generated keys to the second YAML parse.
        default = namespace(options)
        if options.run_key in (None, default):
            return replace(options, run_key=default, auto_run_key=True)
    elif options.nnodes == 1 and options.run_key is None and not options.run_id:
        return replace(options, run_key=uuid.uuid4().hex)
    return options  # Legacy multi-node runs require an explicit shared key.


def named_dir(options, output=None):
    root = results.root().parent if output is None else Path(output)
    return root / _segment(options.name, "name") / _segment(options.iter, "iter")


def _mismatch(path, owner, actual):
    raise BenchmarkError(
        f"评测目录 {path} 已绑定权重 {owner}，当前权重为 {actual}。"
        "请更换 --ITER、--NAME 或 output_dir。",
        "CHECKPOINT_MISMATCH",
        409,
    )


def preflight_identity(path, options):
    """Check existing bindings without claiming a fresh output directory."""
    check_identity(path, options, allow_empty=True)


def check_identity(path, options, *, create=False, allow_empty=False):
    """Publish a complete binding before any log, report, or child run can write."""
    if options.layout == "legacy":
        return
    identity = options.checkpoint_identity
    require(identity, "缺少 checkpoint_identity")
    if options.checkpoint:
        current = str(Path(options.checkpoint).resolve())
        if current != identity:
            _mismatch(path, identity, current)
    marker = path / ".identity.json"
    for entry in (path.parent, path, marker, path / ".lock", path / "logs"):
        require(not entry.is_symlink(), f"评测目录中禁止使用符号链接：{entry}")
    if allow_empty:
        require(not path.parent.exists() or path.parent.is_dir(), f"实验输出路径不是目录 {path.parent}")
        if not path.exists() or (path.is_dir() and not any(path.iterdir())):
            return
    if create and not marker.exists():
        # Serialize competing first writers separately from the long-lived report
        # lock. SFS Turbo supports atomic file replacement but not directory rename.
        key = hashlib.sha256(f"{options.name}/{options.iter}".encode()).hexdigest()
        with execution.commit_lock(f"recipe-{key}", root=path.parents[1] / "benchmarks"):
            path.mkdir(parents=True, exist_ok=True)
            if not any(path.iterdir()):
                results.atomic(
                    marker,
                    {
                        "schema": 1,
                        "name": options.name,
                        "iter": options.iter,
                        "checkpoint": options.checkpoint,
                        "checkpoint_identity": identity,
                        "run_key": options.run_id or options.run_key,
                    },
                )
    if not marker.is_file():
        raise BenchmarkError(
            f"评测目录 {path} 缺少 .identity.json，无法确认权重，拒绝覆盖",
            "CHECKPOINT_MISMATCH",
            409,
        )
    try:
        binding = results.read(marker)
    except ValueError as exc:
        raise BenchmarkError(
            f"权重记录损坏，拒绝覆盖：{marker}", "CHECKPOINT_MISMATCH", 409
        ) from exc
    require(
        isinstance(binding, dict)
        and binding.get("schema") == 1
        and binding.get("name") == options.name
        and binding.get("iter") == options.iter,
        f"评测目录与身份记录不一致，拒绝覆盖：{marker}",
    )
    if binding.get("checkpoint_identity") != identity:
        _mismatch(path, binding.get("checkpoint_identity"), identity)


def _task_label(index, request):
    benchmark, protocol = request["benchmark"], request.get("protocol")
    parts = [benchmark]
    if benchmark == "libero" and protocol and protocol.startswith("libero_"):
        parts = [protocol]
    elif protocol and (
        benchmark in ("robotwin", "track-b") or protocol != registry.protocol(benchmark).id
    ):
        parts.append(protocol)
    for key in ("config", "manifest", "task", "case", "question_id", "question_type", "event"):
        if value := request.get(key):
            parts.append(str(value))
    label = re.sub(r"[^a-zA-Z0-9_-]+", "-", "-".join(parts)).strip("-")
    return f"{index + 1:02d}-{label[:120]}"


def _archive_path(row):
    benchmark, run_id = row["request"]["benchmark"], row["run_id"]
    require(
        benchmark in registry.INDEX and isinstance(run_id, str) and _RUN_ID.fullmatch(run_id),
        "评测归档路径无效",
    )
    return Path("benchmarks") / benchmark / run_id


def clear_task_links(path):
    """A new recipe can reorder or skip tasks. Only unlink generated archive links."""
    for link in path.iterdir():
        if link.is_symlink() and re.fullmatch(r"[0-9]{2,}-[a-zA-Z0-9_-]+", link.name):
            target = link.readlink()
            if (
                target.parent.parent == Path("../../benchmarks")
                and target.parent.name in registry.INDEX
                and _RUN_ID.fullmatch(target.name)
            ):
                link.unlink()


def link_task(path, index, row):
    label = _task_label(index, row["request"])
    link = path / label
    target = Path("../..") / _archive_path(row)
    require(link.is_symlink() or not link.exists(), f"评测链接与已有文件冲突：{link}")
    if not link.is_symlink() or link.readlink() != target:
        with tempfile.TemporaryDirectory(dir=path) as tmp:
            staged = Path(tmp) / label
            staged.symlink_to(target, target_is_directory=True)
            staged.replace(link)
    row["artifacts"] = label + "/"


def materialize_legacy_view(legacy_dir, name, iteration):
    """Copy a completed report and its logs, sharing only the canonical child runs."""
    from .recipe_summary import markdown

    source = Path(legacy_dir).resolve()
    archive = source.parent.parent
    require(
        source.parent.name == "recipes" and archive.name == "benchmarks",
        "请指定 benchmarks/recipes 下的评测目录",
    )
    snapshot = results.read(source / "summary.json")
    require(snapshot["status"] == "completed", "仅支持已完成的历史评测")
    checkpoint = snapshot.get("checkpoint") or ""
    name, iteration = resolve_labels(checkpoint, name=name, iteration=iteration)
    identity = snapshot.get("checkpoint_identity") or (
        str(Path(checkpoint).resolve()) if checkpoint else f"model:{snapshot['model_name']}"
    )
    options = ExecutionOptions(
        layout="named",
        name=name,
        iter=iteration,
        checkpoint=checkpoint,
        checkpoint_identity=identity,
        run_key=snapshot["run_key"],
    )
    path = named_dir(options, archive.parent)
    for row in snapshot["items"]:
        if row["status"] == "skipped":
            continue
        run = archive.parent / _archive_path(row)
        require(not run.is_symlink() and (run / "summary.json").is_file(), f"找不到归档：{run}")
    check_identity(path, options, create=True)
    with execution.file_lock(path / ".lock"):
        check_identity(path, options)
        target = path / "summary.json"
        if target.exists():
            require(
                results.read(target).get("legacy_dir") == source.name, f"目标已有其他评测：{path}"
            )
        snapshot.update(
            name=name, iter=iteration, checkpoint_identity=identity, legacy_dir=source.name
        )
        for index, row in enumerate(snapshot["items"]):
            if row.get("run_id"):
                link_task(path, index, row)
        if (source / "logs").is_dir() and not (path / "logs").exists():
            shutil.copytree(source / "logs", path / "logs")
        results.atomic(target, snapshot)
        results.atomic_text(path / "summary.md", markdown(snapshot))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    link = parser.add_subparsers(required=True).add_parser("link-legacy")
    link.add_argument("--legacy-dir", required=True)
    link.add_argument("--name", required=True)
    link.add_argument("--iter", required=True)
    args = parser.parse_args()
    try:
        print(materialize_legacy_view(args.legacy_dir, args.name, args.iter))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
