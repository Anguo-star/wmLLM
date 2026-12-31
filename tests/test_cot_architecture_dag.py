"""Check the CoT dependency graph, lightweight imports and process boundaries."""

import ast
import multiprocessing
import subprocess
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COT = ROOT / "wmllm/dataset/cot"
PACKAGE = "wmllm.dataset.cot"
EPISODE_MODULES = {
    "generate",
    "annotate.generate",
    "validation.generate",
    "validation.forward",
    "sft_assembly",
    "audit.generate",
    "episode",
    "pipeline",
    "lerobot_v21",
    "core.contracts",
    "core.codec",
    "core.budget",
    "ingest.discrete",
    "ingest.profiles",
    "ingest.media",
    "ingest.readers",
    "ingest.sources",
    "ingest.sampling",
    "ingest.vision",
    "annotate.units",
    "annotate.repair",
    "audit.facts",
    "audit.spatial",
    "audit.blind",
    "audit.release",
    "audit.projection",
    "validation.episode_records",
    "validation.episode_motion",
    "ingest.requests",
    "validation.episode_rules",
}
HEAVY = {"torch", "cv2", "av", "lance", "pyarrow", "mujoco", "PIL", "rclpy"}
LAYERS = {"core", "ingest", "validation", "annotate", "audit"}


def _imports(tree, package):
    # Walk nested scopes as well, so a local import cannot conceal a cycle.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, "", node.lineno
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield module, alias.name, node.lineno


def test_cot_import_graph():
    modules = {}
    for path in COT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        name = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        modules[name.removesuffix(".__init__")] = path

    assert {f"{PACKAGE}.{m}" for m in EPISODE_MODULES} <= modules.keys()
    graph = TopologicalSorter()
    edges = {module: set() for module in modules}
    for source, path in modules.items():
        init = path.name == "__init__.py"
        package = source if init else source.rpartition(".")[0]
        layer = path.relative_to(COT).parts[0]
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        if layer in LAYERS or path.stem in EPISODE_MODULES:
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for module, _, line in _imports(node, package):
                        assert module.split(".")[0] not in HEAVY, (path, line)
        if init:
            assert len(text.splitlines()) <= 10 and len(tree.body) == 1, path
            assert ast.get_docstring(tree), path
        for module, symbol, line in _imports(tree, package):
            location = f"{path.relative_to(ROOT)}:{line} imports {module} {symbol}"
            assert symbol != "*", location
            # Both 'from . import bridge' and 'from .bridge import main' visit bridge.
            child = f"{module}.{symbol}"
            target = child if child in modules else module
            if module.startswith("wmllm.") and module != package:
                assert not symbol.startswith("_"), location
                assert not any(part.startswith("_") for part in module.split(".")), (
                    location
                )
            if layer == "core":
                assert (
                    module.split(".")[0] in sys.stdlib_module_names
                    or target in {"wmllm.paths", PACKAGE + ".plan_checkpoint"}
                    or target.startswith(("wmllm.agent.backends", PACKAGE + ".core"))
                ), location
            if target not in modules:
                continue
            other = modules[target].relative_to(COT).parts[0]
            if layer in LAYERS:
                assert other not in {
                    "episode.py",
                    "generate.py",
                    "pipeline.py",
                    "motion.py",
                    "synthesis.py",
                    "planning.py",
                    "review.py",
                    "bridge.py",
                }, location
            assert {layer, other} != {"annotate", "audit"}, location
            if layer in {"ingest", "validation"}:
                assert other not in LAYERS - {layer, "core"}, location
            edges[source].add(target)
            graph.add(source, target)

    # Also reject indirect dependencies through top-level adapters.
    reachable = {}
    for module in graph.static_order():
        layers = {modules[module].relative_to(COT).parts[0]}
        for dependency in edges[module]:
            layers.update(reachable[dependency])
        reachable[module] = layers
        if modules[module].relative_to(COT).parts[0] in {"audit", "annotate"}:
            assert not {"audit", "annotate"} <= layers, module


def test_core_imports_without_media_or_simulation():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
blocked = ('torch', 'cv2', 'av', 'lance', 'pyarrow', 'mujoco', 'PIL', 'rclpy')
sys.modules.update(dict.fromkeys(blocked))
import wmllm.dataset.cot
import wmllm.dataset.cot.core.contracts
import wmllm.dataset.cot.core.codec
import wmllm.dataset.cot.core.schema
import wmllm.dataset.cot.core.budget
import wmllm.dataset.cot.episode
import wmllm.dataset.cot.generate
import wmllm.dataset.cot.annotate.generate
import wmllm.dataset.cot.validation.generate
import wmllm.dataset.cot.sft_assembly
import wmllm.dataset.cot.audit.generate
import wmllm.env.bimanual_code.generate_worker
import wmllm.dataset.cot.pipeline
import wmllm.dataset.cot.ingest.sources
import wmllm.dataset.cot.ingest.discrete
import wmllm.dataset.cot.ingest.sampling
import wmllm.dataset.cot.ingest.vision
import wmllm.dataset.cot.annotate.units
import wmllm.dataset.cot.annotate.repair
import wmllm.dataset.cot.audit.facts
import wmllm.dataset.cot.audit.spatial
import wmllm.dataset.cot.audit.blind
import wmllm.dataset.cot.audit.release
import wmllm.dataset.cot.audit.projection
import wmllm.dataset.cot.validation.episode_rules
""",
        ],
        cwd=ROOT,
        check=True,
    )


def test_motion_workers_import_in_spawned_process():
    from wmllm.dataset.cot.ingest import media, shards

    workers = (
        shards.init_worker_env,
        shards.process_parquet_shard_worker,
        shards.scan_lance_fragment_worker,
        shards.segment_hy_episode_batch_worker,
        media.verify_media_item_worker,
    )
    # Round-trip each actual callable through spawn without opening a dataset.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        for worker in workers:
            assert pool.apply(getattr, (worker, "__module__")) == worker.__module__


def test_console_uses_pipeline_for_episode_operations():
    path = ROOT / "apps/console/production.py"
    imports = list(
        _imports(ast.parse(path.read_text(encoding="utf-8")), "apps.console")
    )
    assert (PACKAGE + ".pipeline", "run") in {
        (module, symbol) for module, symbol, _ in imports
    }
    for module, symbol, line in imports:
        name = f"{module}.{symbol}".removeprefix(PACKAGE + ".").split(".")[0]
        assert name not in LAYERS | {"episode"}, (path, line)


def test_console_revision_tracks_nested_sources(monkeypatch, tmp_path):
    from apps.console import server

    monkeypatch.setattr(server, "PAGE", tmp_path / "apps/console/index.html")
    package = tmp_path / "wmllm/dataset/cot/core"
    package.mkdir(parents=True)
    source = package / "codec.py"
    source.write_text("value = 1\n")
    before = server.revision()
    source.write_text("value = 2\n")
    after = server.revision()
    assert after != before
    cache = package / "__pycache__"
    cache.mkdir()
    (cache / "ignored.py").write_text("value = 3\n")
    assert server.revision() == after
