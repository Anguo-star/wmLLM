"""Optional PiPER console layouts. Assets and the dev batch are built only at setup."""

import json
import warnings
from hashlib import sha256

from wmllm.api.types import TaskSpec
from wmllm.env.inspatio import SCENES, case_tasks, scene_config, task_dir
from wmllm.env.inspatio.layouts import batch_path, digest, encode

EXTRA_SCENE = SCENES / "piper_extra.yaml"


def _catalog(cfg, root):
    """Match the accepted physics and initial poses, keeping them out of train/test."""
    import yaml

    contract = (root / "task_contract.yaml").read_bytes()
    if sha256(contract).hexdigest() != cfg["contract_sha256"]:
        raise ValueError("Unexpected PiPER task contract")
    if sha256((root / "backend.py").read_bytes()).hexdigest() != cfg["backend_sha256"]:
        raise ValueError("Unexpected PiPER backend")
    assets = root / "assets"
    for name in ("public_objects.zip", "workcell.xml"):
        if not (assets / name).is_file():
            raise FileNotFoundError(name)
    raw = (assets / "cases_public_dev.json").read_bytes()
    expected = yaml.safe_load(contract)["evaluation"]["dev_case_sha256"]
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected PiPER layouts")
    catalog = json.loads(raw)
    for seed, case in enumerate(catalog["cases"], 42127):
        sign = -1 if case["side"] == "left" else 1
        case["item_xy_m"][0] = round(case["item_xy_m"][0] + sign * 0.012, 7)
        case.update(
            seed=seed,
            partition="dev",
            contact_time_ms=2.5,
            perturbation={"mass_scale": 1.0, "friction_scale": 1.0},
        )
    return dict(catalog, scene=digest(cfg), step_ms=1)


def extra_tasks() -> list[TaskSpec]:
    """Omit the optional pack on older or incomplete installations."""
    if not EXTRA_SCENE.is_file():
        return []
    try:
        cfg = scene_config(EXTRA_SCENE)
        root = task_dir(cfg)
        if not (root.parent / "public.sha256").is_file():
            return []
        catalog = _catalog(cfg, root)
        key = digest(catalog)
        if batch_path(key).read_bytes() != encode(catalog):
            raise ValueError("Unexpected PiPER batch")
    except (OSError, ValueError) as exc:
        warnings.warn(f"PiPER 扩展包不可用，请重新安装 --extra。{exc}", stacklevel=2)
        return []
    return case_tasks(cfg, catalog["cases"], batch=key, views=[])


def install():
    cfg = scene_config(EXTRA_SCENE)
    catalog = _catalog(cfg, task_dir(cfg))
    path = batch_path(digest(catalog))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(catalog))


if __name__ == "__main__":
    install()
