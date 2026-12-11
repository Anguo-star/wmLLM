"""Keep a node's inference workers alive between training checkpoints."""

from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from time import monotonic
from urllib.request import ProxyHandler, Request, build_opener

from wmllm.eval.serving import Endpoint, node_replica


@contextmanager
def training_inference_service():
    """One service per node leader, owned by the enclosing training run."""
    if os.environ.get("WM_EVAL_REUSE_SERVICE", "true").lower() == "false":
        yield None
        return
    with ExitStack() as processes:
        yield ResidentInference(processes)


class ResidentInference:
    def __init__(self, processes):
        self.processes = processes
        self.backend = os.environ.get("EVAL_BACKEND", "sglang")
        self.token = token_urlsafe(32)
        self.url = None

    def request(self, path, body=None):
        request = Request(
            self.url.removesuffix("/v1") + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
        )
        with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
            return json.loads(response.read() or b"null")

    @contextmanager
    def active(self, model_dir, out_dir, gpu, *, max_length):
        checkpoint = str(Path(model_dir).resolve())
        started = monotonic()
        cold = self.url is None
        try:
            if cold:
                self.url, model = self.processes.enter_context(node_replica(
                    checkpoint, out_dir, gpu, max_length=max_length, control_token=self.token,
                ))
            else:
                if self.backend == "sglang":
                    self.request("/resume_memory_occupation", {})
                    reply = self.request("/update_weights_from_disk", {
                        "model_path": checkpoint, "weight_version": checkpoint, "flush_cache": True,
                    })
                    if not reply["success"]:
                        raise RuntimeError(f"SGLang could not load {checkpoint}: {reply['message']}")
                else:
                    self.request("/wm-eval/reload", {"checkpoint": checkpoint})
                model = self.request("/v1/models")["data"][0]["id"]
            action = "started" if cold else "reloaded"
            print(f"[wm-eval] {self.backend} {action} {checkpoint} on {self.url} in {monotonic() - started:.1f}s", flush=True)
            yield Endpoint(self.url, model, self.token if self.backend == "sglang" else "EMPTY")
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
