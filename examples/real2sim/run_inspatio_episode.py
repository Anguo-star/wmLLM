"""Train and verify a short-horizon PiPER skill policy from the initial camera observation."""

import argparse
import base64
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from wmllm.api import TaskSpec
from wmllm.env.inspatio.skills import SKILLS, skill
from wmllm.reward import RewardComposer, create_verifier, is_group_informative

PROMPT = """把桌上的商品放进篮子，松爪并归位。请根据当前画面和手的状态选择下一步，只输出一个字母。
A 左手接近商品，B 右手接近商品，C 夹紧，D 移入篮中，E 松开，F 双臂归位，G 仅轻夹，H 提前结束。"""


def tasks(batch, split):
    rows = [
        TaskSpec.from_dict(json.loads(line))
        for line in (batch / f"{split}.jsonl").read_text().splitlines()
    ]
    if not rows or any(
        t.init_kwargs["split"] != split or t.init_kwargs["views"] != ["front"] for t in rows
    ):
        raise ValueError("Expected a PiPER manifest with the designated split and front view")
    return rows


def observe(obs):
    arm = "，".join(f"{name} 开度 {state.carriage_mm:.0f} 毫米" for name, state in obs.arms.items())
    return base64.b64decode(obs.frames[0].image_base64), arm


def consistent(success, reward, safe, depth, fine):
    """Invalid physics or disagreeing outcomes never supply training signal."""
    return (
        safe
        and fine["safe"]
        and success == fine["success"]
        and reward == fine["reward"]
        and depth <= 2
        and fine["penetration_mm"] <= 2
    )


def record(backend, task, actions, folder=None, scale=1):
    """Re-execute a decided sequence, checking contact depth at every physics step."""
    from wmllm.env.inspatio.audit import contacts

    obs = backend.reset(task)
    backend.env._bundle.model.opt.timestep *= scale
    verifier = create_verifier("terminal_binary")
    verifier.reset(backend.privileged_state())
    composer = RewardComposer()
    steps = []
    total = 0
    with contacts(backend.env) as (contact, phase):
        for i, name in enumerate(actions):
            if folder:
                image, state = observe(obs)
                (folder / f"{task.seed}-{i}.png").write_bytes(image)
            phase[0] = name
            prev = backend.privileged_state()
            backend.views = ["front"] if folder else []
            tick = backend.step(skill(name))
            obs = tick.observation
            last = tick.terminated or tick.truncated or i == len(actions) - 1
            curr = backend.rpc_finalize() if last else backend.privileged_state()
            reward = composer.score_turn(
                verifier.evaluate(prev, curr, tick),
                execution_error=tick.execution_error,
                is_terminal=last,
            )
            total += reward
            turn = {
                "skill": name,
                "ticks": tick.executed_steps,
                "error": tick.execution_error,
                "reward": reward,
            }
            if folder:
                turn["state"] = state
            steps.append(turn)
            if last:
                break
    if folder:
        (folder / f"{task.seed}-end.png").write_bytes(observe(obs)[0])
    penetration = abs(min(contact["contact_mm"].values()))
    return {
        "steps": steps,
        "success": curr["task_success"],
        "safe": curr["safety_passed"],
        "violations": curr["violations"],
        "failure": curr["failure_reason"],
        "penetration_mm": penetration,
        "reward": total,
        "ticks": curr["steps"],
    }


def shortcut(png):
    """Fixed-camera baseline. Pick the darker side of the table, then play a script."""
    from io import BytesIO

    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(BytesIO(png)).convert("RGB"))
    height, width = rgb.shape[:2]
    dark = rgb[height // 2 :, :, 0] < 90
    third = width // 3
    side = "left" if dark[:, :third].sum() > dark[:, -third:].sum() else "right"
    return [side, "grasp", "carry", "release", "park"]


def check_group(jobs, folder):
    from wmllm.env.inspatio.worker import PiperWorker

    backend = PiperWorker()
    try:
        results = {}
        for key, task, actions in jobs:
            if actions is None:
                image, _ = observe(backend.reset(task))
                actions = shortcut(image)
            fine = record(backend, task, actions, scale=0.5)
            main = record(backend, task, actions, folder)
            ok = consistent(main["success"], main["reward"], main["safe"], main["penetration_mm"], fine)
            results[key] = {"nominal": main, "half_step": fine, "stable": ok}
            print(key, main["ticks"], main["reward"], fine["reward"], ok, flush=True)
        return results
    finally:
        backend.close()


def audits(batch, out, stage, workers):
    """Create demonstrations on train or run fixed policies on the held-out split."""
    demo = stage == "demo"
    cases = tasks(batch, "train" if demo else "validation")
    folder = out / stage
    folder.mkdir()
    jobs = []
    for task in cases:
        if stage == "shortcut":
            jobs.append((task.seed, task, None))
            continue
        side = task.init_kwargs["regime"].removeprefix("public_")
        pick = [side, "grasp", "carry", "release", "park"]
        if demo:
            jobs.append((task.seed, task, pick))
        else:
            for name, actions in {
                "left": ["left", *pick[1:]],
                "right": ["right", *pick[1:]],
                "loose": [side, "loose", *pick[2:]],
                "early": [*pick[:3], "stop"],
                "unparked": [*pick[:4], "stop"],
            }.items():
                jobs.append((f"{task.seed}-{name}", task, actions))
    n = min(workers, len(cases))
    with ProcessPoolExecutor(n) as pool:
        futures = [pool.submit(check_group, jobs[i::n], folder if demo else None) for i in range(n)]
        report = {key: row for job in futures for key, row in job.result().items()}
    (folder / "scores.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


class Agent:
    """Single token language actions, scored together. No action mask based on phase."""

    def __init__(self, model_path, adapter=None):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        base = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True, device_map={"": "cuda:0"}
        )
        layers = base.config.text_config.num_hidden_layers
        if adapter:
            self.net = PeftModel.from_pretrained(base, adapter, is_trainable=True)
        else:
            cfg = LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=[
                    f"language_model.layers.{i}.mlp.{name}_proj"
                    for i in range(layers - 2, layers)
                    for name in ("up", "down", "gate")
                ],
            )
            self.net = get_peft_model(base, cfg)
        self.net.eval()
        ids = [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in "ABCDEFGH"]
        if any(len(tokens) != 1 for tokens in ids) or len(SKILLS) != len(ids):
            raise ValueError("Expected one token per skill")
        self.tokens = [ids[0] for ids in ids]

    def logits(self, observations):
        import io

        import torch
        from PIL import Image

        images = []
        prompts = []
        for png, state in observations:
            images.append(Image.open(io.BytesIO(png)))
            content = [{"type": "image"}, {"type": "text", "text": PROMPT + "\n" + state}]
            prompts.append(
                self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        inputs = self.processor(text=prompts, images=images, padding=True, return_tensors="pt").to(
            "cuda", torch.bfloat16
        )
        return self.net(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, self.tokens].float()


def context(observation, actions):
    image, state = observation
    previous = actions[-1] if actions else "none"
    return image, f"{state}。上一动作 {previous}"


def demonstrations(folder, train):
    scores = json.loads((folder / "scores.json").read_text())
    rows = []
    if set(scores) != {str(t.seed) for t in train}:
        raise ValueError("Demonstrations must match the training split")
    for seed, pair in scores.items():
        if not pair["stable"] or not pair["nominal"]["success"]:
            continue
        history = []
        for i, step in enumerate(pair["nominal"]["steps"]):
            obs = ((folder / f"{seed}-{i}.png").read_bytes(), step["state"])
            rows.append((context(obs, history), SKILLS.index(step["skill"])))
            history.append(step["skill"])
    if not rows:
        raise ValueError("No verified demonstrations")
    return rows


def warmup(agent, batch, out):
    import torch

    data = demonstrations(out / "demo", tasks(batch, "train"))
    opt = torch.optim.AdamW([p for p in agent.net.parameters() if p.requires_grad], lr=1.5e-4)
    history = []
    for epoch in range(24):
        correct = 0
        for ids in torch.randperm(len(data)).split(10):
            x, y = zip(*(data[int(i)] for i in ids))
            scores = agent.logits(x)
            target = torch.tensor(y, device="cuda")
            correct += int((scores.argmax(-1) == target).sum())
            loss = torch.nn.functional.cross_entropy(scores, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        history.append(correct)
        print("SFT", epoch + 1, correct, len(data), round(float(loss.detach()), 4), flush=True)
        if len(history) >= 2 and min(history[-2:]) >= 0.96 * len(data):
            break
    agent.net.save_pretrained(out / "warmup", save_embedding_layers=False)
    (out / "warmup.json").write_text(json.dumps({"examples": len(data), "online_correct": history}))


def serve():
    """A second worker replays only the chosen skills at half step. No reference data."""
    from wmllm.env.inspatio.audit import contacts
    from wmllm.env.inspatio.worker import PiperWorker
    from wmllm.env.rpc import StdioJsonRpcServer

    class Checked(PiperWorker):
        def __init__(self):
            super().__init__()
            self.shadow = PiperWorker()

        def reset(self, task):
            self.task = task
            self.actions = []
            self.depth = 0
            return super().reset(task)

        def step(self, action):
            self.actions.append(action.metadata["skill"])
            with contacts(self.env) as (contact, phase):
                phase[0] = self.actions[-1]
                tick = super().step(action)
            self.depth = max(self.depth, abs(min(contact["contact_mm"].values())))
            if self.result is not None:
                check = record(self.shadow, self.task, self.actions, scale=0.5)
                self.result.update(half_step=check, penetration_mm=self.depth)
            return tick

        def close(self):
            self.shadow.close()
            super().close()

    StdioJsonRpcServer(Checked).serve_forever()


def client():
    from wmllm.env.inspatio import runtime
    from wmllm.env.rpc.client import SubprocessRpcEnvBackend
    from wmllm.real2sim import mujoco_environment

    py = runtime() / "envs/inspatio-py312/bin/python"
    env = mujoco_environment(str(py))
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="1")
    return SubprocessRpcEnvBackend(
        [str(py), str(Path(__file__).resolve()), "--serve"], timeout_s=180, env=env
    )


def exploration_logits(logits, grip_temperature):
    """Flatten the choice between two grasps without changing the chance of grasping."""
    policy = logits / 2.5
    if grip_temperature == 1:
        return policy
    idx = [SKILLS.index("grasp"), SKILLS.index("loose")]
    grip = policy[:, idx]
    joint = grip.logsumexp(-1, keepdim=True)
    policy[:, idx] = joint + (grip / grip_temperature).log_softmax(-1)
    return policy


def rollout(agent, clients, batch, pool, *, grip_temperature=None, camera="live", folder=None):
    """Each model query sees only RGB, encoder readings and the last action."""
    import torch

    envs = clients[: len(batch)]
    obs = list(pool.map(lambda pair: pair[0].reset(pair[1]), zip(envs, batch, strict=True)))
    runs = [{"seed": task.seed, "actions": []} for task in batch]
    inputs = [[] for _ in batch]
    active = list(range(len(batch)))
    initial = []
    for turn in range(5):
        frames = [context(observe(obs[i]), runs[i]["actions"]) for i in active]
        if camera == "frozen":
            if turn == 0:
                initial = [png for png, _ in frames]
            frames = [(initial[i], state) for i, (_, state) in zip(active, frames, strict=True)]
        if camera == "shifted" and turn == 0:
            images = [png for png, _ in frames]
            frames = [(images[i - 1], s) for i, (_, s) in enumerate(frames)]
        with torch.no_grad():
            logits = agent.logits(frames)
            picks = (
                torch.multinomial(exploration_logits(logits, grip_temperature).softmax(-1), 1).flatten()
                if grip_temperature is not None
                else logits.argmax(-1)
            )
        jobs = {}
        for i, frame, pick in zip(active, frames, picks.tolist(), strict=True):
            inputs[i].append((frame, pick))
            runs[i]["actions"].append(SKILLS[pick])
            if folder:
                (folder / f"{batch[i].seed}-{turn}.png").write_bytes(frame[0])
            jobs[i] = pool.submit(envs[i].step, skill(SKILLS[pick]))
        active = []
        for i, future in jobs.items():
            tick = future.result()
            obs[i] = tick.observation
            if not (tick.terminated or tick.truncated):
                active.append(i)
                continue
            state = envs[i].privileged_state()
            verifier = create_verifier("terminal_binary")
            verifier.reset({})
            reward = RewardComposer().score_turn(
                verifier.evaluate({}, state, tick),
                execution_error=tick.execution_error,
                is_terminal=True,
            )
            fine = state["half_step"]
            ok = consistent(
                state["task_success"], reward, state["safety_passed"], state["penetration_mm"], fine
            )
            runs[i].update(
                reward=reward,
                success=state["task_success"],
                verified=ok,
                ticks=state["steps"],
                penetration_mm=state["penetration_mm"],
                half_step=fine,
                failure=tick.execution_error or state["failure_reason"],
            )
            if folder:
                (folder / f"{batch[i].seed}-end.png").write_bytes(observe(obs[i])[0])
        if not active:
            break
    if active:
        raise RuntimeError("Unfinished skill rollout")
    return runs, inputs


def advantages(group):
    """A legal miss must not get positive credit for beating an invalid command."""
    valid = [r for r in group if r["verified"]]
    scores = [r["reward"] for r in valid]
    if not any(r["success"] for r in valid) or not is_group_informative(scores):
        return [0.0] * len(group)
    baseline = sum(scores) / len(scores)
    return [r["reward"] - baseline if r["verified"] else 0.0 for r in group]


def improve(agent, clients, train, pool, out, grip_temperature):
    import torch

    optimizer = torch.optim.AdamW([p for p in agent.net.parameters() if p.requires_grad], lr=2e-5)
    records = []
    group = 4
    for start in range(0, len(train), 3):
        batch = [t for t in train[start : start + 3] for _ in range(group)]
        runs, inputs = rollout(agent, clients, batch, pool, grip_temperature=grip_temperature)
        optimizer.zero_grad(set_to_none=True)
        weighted = []
        for i in range(0, len(batch), group):
            chunk = runs[i : i + group]
            for j, weight in enumerate(advantages(chunk), start=i):
                runs[j]["advantage"] = weight
                if weight:
                    weighted.extend((obs, idx, weight) for obs, idx in inputs[j])
        norm = 0
        for i in range(0, len(weighted), 10):
            frames, picks, weights = zip(*weighted[i : i + 10])
            policy = exploration_logits(agent.logits(frames), grip_temperature)
            score = (
                policy.log_softmax(-1).gather(1, torch.tensor(picks, device="cuda")[:, None]).flatten()
            )
            loss = -(score * torch.tensor(weights, device="cuda")).sum() / len(batch)
            loss.backward()
        if weighted:
            norm = float(
                torch.nn.utils.clip_grad_norm_(agent.net.parameters(), 1, error_if_nonfinite=True)
            )
            if norm:
                optimizer.step()
        records.append({"rollouts": runs, "gradient_norm": norm, "grip_temperature": grip_temperature})
        (out / "train.json").write_text(json.dumps(records, indent=2))
        print("RL", start, len(runs), sum(r["success"] for r in runs), len(weighted), norm, flush=True)
    if not any(x["gradient_norm"] for x in records):
        raise RuntimeError("No verified reward variation")
    agent.net.save_pretrained(out / "rl", save_embedding_layers=False)


def experiment(agent, batch, out, eval_only=False, grip_temperature=1, split="validation"):
    import torch

    train = [] if eval_only else tasks(batch, "train")
    valid = tasks(batch, split)
    if len({t.seed for t in train + valid}) != len(train + valid):
        raise ValueError("Repeated layout across splits")
    capacity = min(12, len(valid)) if eval_only else 12
    clients = [client() for _ in range(capacity)]
    with ThreadPoolExecutor(len(clients)) as pool:

        def test(name, camera="live"):
            target = out / name
            target.mkdir()
            runs = []
            for start in range(0, len(valid), capacity):
                rows, _ = rollout(
                    agent, clients, valid[start : start + capacity], pool, camera=camera, folder=target
                )
                runs.extend(rows)
            (target / "results.json").write_text(json.dumps(runs, indent=2))
            print(name, sum(r["success"] and r["verified"] for r in runs), len(runs), flush=True)

        try:
            if eval_only:
                if split == "validation":
                    test("reloaded")
                    test("frozen", "frozen")
                else:
                    test(split)
                return
            test("before")
            torch.manual_seed(42)
            improve(agent, clients, train, pool, out, grip_temperature)
            test("after")
            test("shifted", "shifted")
        finally:
            for env in clients:
                env.close()


def main():
    import sys

    if sys.argv[1:] == ["--serve"]:
        serve()
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--stage", choices=["demo", "sft", "rl", "controls", "shortcut", "eval"], required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--adapter", type=Path, help="LoRA directory for eval (default: OUT/rl)")
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument(
        "--grip-temperature", type=float, default=1, help="RL only. Use 5 to explore weak grasps."
    )
    cli.add_argument(
        "--split",
        choices=["validation", "test", "shift"],
        default="validation",
        help="Held-out splits are eval only",
    )
    args = cli.parse_args()
    if args.stage != "eval" and args.split != "validation":
        cli.error("Test and shift splits are reserved for eval")
    if args.grip_temperature != 1 and (
        args.stage != "rl" or not 1 < args.grip_temperature < float("inf")
    ):
        cli.error("Use a finite grip temperature above one only for RL")
    if args.workers < 1:
        cli.error("Positive worker count required")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.adapter and args.stage != "eval":
        cli.error("--adapter is only for eval")
    if args.stage in ("demo", "controls", "shortcut"):
        audits(args.batch, args.out, args.stage, args.workers)
        return
    if not args.model:
        cli.error("Pass a local Qwen3.5 model")
    import torch

    torch.manual_seed(42)
    if args.stage == "sft":
        warmup(Agent(args.model), args.batch, args.out)
    elif args.stage == "eval":
        experiment(
            Agent(args.model, args.adapter or args.out / "rl"),
            args.batch,
            args.out,
            eval_only=True,
            split=args.split,
        )
    else:
        experiment(
            Agent(args.model, args.out / "warmup"),
            args.batch,
            args.out,
            grip_temperature=args.grip_temperature,
        )


if __name__ == "__main__":
    main()
