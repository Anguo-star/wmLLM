"""Group-relative policy updates of a four-action PiPER grasp policy. No backbone training."""

import argparse
import json
from pathlib import Path

from wmllm.api import TaskSpec

OPTIONS = {
    "grip": [(None, 75, "tilt"), (None, 75, "vertical"), (None, 10, "tilt"), (None, 10, "vertical")],
    "arm": [
        ("left", 75, "tilt"),
        ("right", 75, "tilt"),
        ("left", 75, "vertical"),
        ("right", 75, "vertical"),
    ],
}


def features(tasks, images, model_path, mode):
    """Last hidden state and native A-D logits. Only the pre-grasp frame enters the model."""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    letters = [processor.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
    if any(len(ids) != 1 for ids in letters):
        raise ValueError("Expected one token per option")
    w = model.get_output_embeddings().weight[[ids[0] for ids in letters]].float()
    vectors = []
    for task in tasks:
        path = images / task.init_kwargs["split"] / "images" / f"{task.seed}-before.png"
        prompt = (
            task.instruction + "现在手已对准商品，只做抓起并保持。选一种动作，只输出字母。"
            "A 收拢75毫米斜提，B 收拢75毫米直提，C 收拢10毫米斜提，D 收拢10毫米直提。"
        )
        if mode == "arm":
            prompt = (
                "看画面，选择能把商品抓起并保持的动作。两手都可选，各收拢75毫米。只输出字母。"
                "A 左手斜提，B 右手斜提，C 左手直提，D 右手直提。"
            )
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        text = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        with Image.open(path) as image:
            inputs = processor(text=[text], images=[image], return_tensors="pt").to(dtype=torch.bfloat16)
        h = model.model(**inputs, use_cache=False).last_hidden_state[0, -1].float()
        vectors.append(h)
        print("encoded", task.seed, flush=True)
    x = torch.stack(vectors)
    return torch.nn.functional.normalize(x), x @ w.T


def simulate(batch, images, requests, mode="grip"):
    """Process-local MuJoCo, isolated from the PyTorch runtime."""
    import base64
    from dataclasses import replace

    from wmllm.env.inspatio.audit import contacts
    from wmllm.env.inspatio.grasp import PROTO, payload, prefix
    from wmllm.env.inspatio.judges import lift_task
    from wmllm.env.inspatio.worker import PiperWorker
    from wmllm.reward import RewardComposer, create_verifier

    w = PiperWorker()
    verifier = create_verifier("terminal_binary")
    reward = RewardComposer()
    outcomes = {}
    try:
        for item, choices in requests:
            task = TaskSpec.from_dict(item)
            commands, arm = prefix(batch, task)
            start = lift_task(replace(task, init_kwargs={**task.init_kwargs, "views": []}))
            path = images / task.init_kwargs["split"] / "images" / f"{task.seed}-before.png"
            for choice in sorted(set(choices)):
                side, close, motion = OPTIONS[mode][choice]
                action = PROTO.parse_response(json.dumps(payload(side or arm, close, motion)))
                scores = []
                for scale in (1.0, 0.5):
                    w.reset(start)
                    w.views = ["front"]
                    obs = w.step(commands).observation
                    if base64.b64decode(obs.frames[0].image_base64) != path.read_bytes():
                        raise ValueError("Policy image does not match the live checkpoint")
                    w.views = []
                    w.env._bundle.model.opt.timestep *= scale
                    before = w.privileged_state()
                    verifier.reset(before)
                    with contacts(w.env) as (contact, phase):
                        phase[0] = "lift"
                        step = w.step(action)
                        end = w.rpc_finalize()
                    verdict = verifier.evaluate(before, end, step)
                    value = reward.score_turn(verdict, is_terminal=True)
                    if min(contact["contact_mm"].values()) < -2:
                        value = None
                    scores.append(value)
                outcomes[f"{task.seed}-{choice}"] = scores
    finally:
        w.close()
    return outcomes


def evaluate(args, tasks, name):
    import subprocess

    from wmllm.env.inspatio import runtime
    from wmllm.real2sim import mujoco_environment

    py = runtime() / "envs/inspatio-py312/bin/python"
    path = args.out / f"{name}.json"
    job = [[t.to_dict(), list(range(len(OPTIONS[args.mode])))] for t in tasks]
    subprocess.run(
        [
            str(py),
            "-m",
            "examples.real2sim.check_inspatio_rl",
            "--batch",
            str(args.batch),
            "--images",
            str(args.images),
            "--mode",
            args.mode,
            "--simulate",
            str(path),
        ],
        input=json.dumps(job),
        text=True,
        env={**mujoco_environment(str(py)), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        check=True,
    )
    data = json.loads(path.read_text())
    return [[data[f"{task['seed']}-{c}"] for c in row] for task, row in job]


def update(x, logits, choices, results):
    """One policy-gradient step. Unstable outcomes never enter the group baseline."""
    import torch

    weights = torch.zeros((x.shape[1], logits.shape[1]), requires_grad=True)
    probs = (logits + x @ weights).log_softmax(-1).gather(1, choices)
    losses = []
    for logp, row in zip(probs, results, strict=True):
        keep = [i for i, (a, b) in enumerate(row) if a is not None and a == b]
        values = x.new_tensor([row[i][0] for i in keep])
        if len(keep) < 2 or values.max() == values.min():
            continue
        losses.append(-(logp[keep] * (values - values.mean())).mean())
    if not losses:
        return weights.detach(), 0
    loss = torch.stack(losses).mean()
    loss.backward()
    if not torch.isfinite(weights.grad).all() or not weights.grad.norm():
        raise ValueError("No finite policy gradient")
    with torch.no_grad():
        weights.sub_(weights.grad, alpha=1.0)
    return weights.detach(), len(losses)


def train_head(x, logits, table):
    """Resample from the current policy. Use only rewards of sampled actions."""
    import torch

    rng = torch.Generator().manual_seed(42)
    history = []
    weights = torch.zeros(x.shape[1], logits.shape[1])
    first = None
    for _ in range(16):
        policy = logits + x @ weights
        choices = torch.multinomial(policy.softmax(-1), 4, replacement=True, generator=rng)
        rows = [[scores[i] for i in row] for row, scores in zip(choices.tolist(), table, strict=True)]
        delta, groups = update(x, policy, choices, rows)
        weights += delta
        if first is None:
            first = weights.clone()
        history.append(
            {"choices": choices.tolist(), "groups": groups, "delta_norm": delta.norm().item()}
        )
    if not weights.norm():
        raise ValueError("No informative training signal")
    return first, weights, history


def summarize(x, logits, weights, scores):
    probs = (logits + x @ weights).softmax(-1)
    picks = probs.argmax(-1).tolist()
    selected = [row[i] for row, i in zip(scores, picks, strict=True)]
    return {
        "choices": picks,
        "probabilities": probs.tolist(),
        "stable_success": selected.count([1, 1]),
        "uncertain": sum(a is None or a != b for a, b in selected),
    }


def main():
    import sys

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=Path, required=True)
    cli.add_argument("--images", type=Path, required=True)
    cli.add_argument("--mode", choices=OPTIONS, default="grip")
    cli.add_argument("--model", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--simulate", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.simulate:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        requests = json.load(sys.stdin)
        n = min(len(requests), 4)
        with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [
                pool.submit(simulate, args.batch, args.images, requests[i::n], args.mode)
                for i in range(n)
            ]
            rows = {k: v for job in jobs for k, v in job.result().items()}
        args.simulate.write_text(json.dumps(rows, indent=2))
        return
    if not args.model or not args.out:
        cli.error("Pass --model and a new --out directory")

    import torch

    def load(split):
        tasks = [
            TaskSpec.from_dict(json.loads(line))
            for line in (args.batch / f"{split}.jsonl").read_text().splitlines()
        ]
        if not tasks or any(t.init_kwargs["split"] != split for t in tasks):
            raise ValueError("Bad task split")
        return tasks

    train = load("train")[:4]
    valid = load("validation")
    if len({t.seed for t in train + valid}) != len(train + valid):
        raise ValueError("Duplicate or shared layout")
    args.out.mkdir(parents=True, exist_ok=False)
    x, logits = features(train + valid, args.images, args.model, args.mode)
    n = len(train)
    # The arm prompt is identical for every layout. Extract image differences
    # relative to the training mean only, never a validation statistic.
    center = x[:n].mean(0) if args.mode == "arm" else torch.zeros_like(x[0])
    if args.mode == "arm":
        x = torch.nn.functional.normalize(x - center)
    # Only four discrete actions per checkpoint. Simulate each once per step size.
    train_scores = evaluate(args, train, "train")
    first, weights, history = train_head(x[:n], logits[:n], train_scores)
    torch.save({"weights": weights, "center": center, "mode": args.mode}, args.out / "action_head.pt")
    valid_scores = evaluate(args, valid, "validation")
    report = {
        "train": [t.seed for t in train],
        "validation": [t.seed for t in valid],
        "options": OPTIONS[args.mode],
        "rounds": history,
        "updates": sum(row["groups"] > 0 for row in history),
        "weight_delta_norm": weights.norm().item(),
        "validation_results": {
            name: summarize(x[n:], logits[n:], w, valid_scores)
            for name, w in [("before", torch.zeros_like(weights)), ("first", first), ("final", weights)]
        },
        "constant_success": [list(row).count([1, 1]) for row in zip(*valid_scores, strict=True)],
    }
    if args.mode == "arm":
        # Same instructions. Reassign only the camera input, leaving task rewards in place.
        report["shifted_images"] = summarize(
            x[n:].roll(1, 0), logits[n:].roll(1, 0), weights, valid_scores
        )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(
        "Stable successes before, after one round and after 16 rounds:",
        [v["stable_success"] for v in report["validation_results"].values()],
    )
    print("Always picking A/B/C/D:", report["constant_success"])


if __name__ == "__main__":
    main()
