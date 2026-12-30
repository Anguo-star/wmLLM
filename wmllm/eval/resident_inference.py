"""Keep a node's inference workers alive between training checkpoints."""

import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

from wmllm.eval.serving import Endpoint, node_replica


@contextmanager
def training_inference_service(active=None):
    """One service per node leader, owned by the enclosing training run."""
    reuse = os.environ.get("WM_EVAL_REUSE_SERVICE", "true").lower() in ("true", "force")
    if active is None:
        active = os.environ.get("EVALUATION_INTERVAL") != "0"
    if not reuse or not active:
        yield None
        return
    with ExitStack() as processes:
        yield ResidentInference(processes)


class ResidentInference:
    def __init__(self, processes):
        self.processes = processes
        self.backend = os.environ.get("EVAL_BACKEND", "sglang")
        flags = json.loads(os.environ.get("WM_EVAL_BACKEND_ARGS", "{}")).get(self.backend, [])
        auth = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        auth.add_argument("--api-key", nargs="+")
        auth.add_argument("--admin-api-key")
        keys, _ = auth.parse_known_args(flags)
        self.token = keys.admin_api_key or token_urlsafe(32)
        self.api_key = keys.api_key[0] if keys.api_key else (self.token if self.backend == "sglang" else "EMPTY")
        self.url = None

    def request(self, path, body=None, *, timeout=600):
        key = self.api_key if path == "/v1/models" else self.token
        request = Request(
            self.url.removesuffix("/v1") + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
                return json.loads(response.read() or b"null")
        except TimeoutError as exc:
            raise TimeoutError(f"{self.backend} {path} timed out after {timeout}s") from exc

    def reload(self, checkpoint):
        timeout = int(os.environ.get("WM_SGLANG_START_TIMEOUT", "600"))
        if self.backend == "sglang":
            self.request("/resume_memory_occupation", {}, timeout=timeout)
            reply = self.request("/update_weights_from_disk", {
                "model_path": checkpoint, "weight_version": checkpoint, "flush_cache": True,
            }, timeout=timeout)
            if not reply["success"]:
                raise RuntimeError(f"SGLang could not load {checkpoint}: {reply['message']}")
        else:
            self.request("/wm-eval/reload", {"checkpoint": checkpoint}, timeout=timeout)
        return self.request("/v1/models")["data"][0]["id"]

    @contextmanager
    def active(self, model_dir, out_dir, gpu, *, max_length, loopback=False, model_name=None):
        checkpoint = str(Path(model_dir).resolve())
        started = monotonic()
        cold = self.url is None
        try:
            if cold:
                self.url, model = self.processes.enter_context(node_replica(
                    checkpoint, out_dir, gpu, max_length=max_length, control_token=self.token,
                    loopback=loopback, model_name=model_name,
                ))
            else:
                model = self.reload(checkpoint)
            action = "started" if cold else "reloaded"
            print(f"[wm-eval] {self.backend} {action} {checkpoint} on {self.url} in {monotonic() - started:.1f}s", flush=True)
            # SGLang's /v1/models may report the new disk path after a hot reload.
            yield Endpoint(self.url, model_name or model, self.api_key)
            started = monotonic()
            self.request("/release_memory_occupation" if self.backend == "sglang" else "/wm-eval/sleep", {})
            print(f"[wm-eval] {self.backend} sleeping in {monotonic() - started:.1f}s", flush=True)
        except BaseException:
            self.processes.close()
            self.url = None
            raise


async def vllm_control(request, call_next):
    """Only the owning trainer may sleep the engine or load a new checkpoint."""
    from starlette.responses import Response

    path = request.url.path
    if path not in {"/wm-eval/sleep", "/wm-eval/reload"}:
        return await call_next(request)
    if request.method != "POST":
        return Response(status_code=405)
    if not compare_digest(request.headers.get("authorization", ""), "Bearer " + os.environ["WM_EVAL_CONTROL_TOKEN"]):
        return Response(status_code=403)
    engine = request.app.state.engine_client
    if path == "/wm-eval/sleep":
        await engine.sleep(level=2)
    else:
        checkpoint = (await request.json())["checkpoint"]
        await engine.wake_up(tags=["weights"])
        await engine.collective_rpc("reload_weights", kwargs={"weights_path": checkpoint})
        await engine.wake_up(tags=["kv_cache"])
    return Response(status_code=204)
