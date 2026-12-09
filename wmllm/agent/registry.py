"""Registry and uniform factory for creating swappable embodied agents & policies."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from wmllm.agent.agent import EmbodiedAgent
from wmllm.agent.backends.openai_api import (
    OpenAICompatiblePolicyClient,
    PolicyClient,
    StaticWaitPolicyClient,
)
from wmllm.agent.backends.ws_policy import WebsocketPolicyBackend
from wmllm.api.protocol import ActionProtocol, FineARTEeDeltaProtocol
from wmllm.api.types import ActionSpace, AgentMode, AgentPolicy, ThinkMode

AgentFactory = Callable[..., AgentPolicy]
_AGENT_REGISTRY: dict[str, AgentFactory] = {}


def register_agent(kind: str, factory: AgentFactory) -> None:
    key = kind.strip().lower()
    if not key:
        raise ValueError("Agent kind must be nonempty")
    _AGENT_REGISTRY[key] = factory


def list_agent_backends() -> tuple[str, ...]:
    return tuple(sorted(_AGENT_REGISTRY))


def _build_vlm_agent(
    *,
    client: PolicyClient | None = None,
    base_url: str | None = None,
    model_name: str = "wmllm-vlm",
    api_key: str = "EMPTY",
    mode: AgentMode | str = AgentMode.DIRECT,
    think_mode: ThinkMode | str = ThinkMode.FAST,
    protocol: ActionProtocol | None = None,
    position_unit: str = "cm",
    robot_prompt_file: str | Path | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> EmbodiedAgent:
    active_think = ThinkMode(think_mode)
    if protocol is None:
        robot_prompt = (
            Path(robot_prompt_file).read_text(encoding="utf-8")
            if robot_prompt_file
            else None
        )
        protocol = FineARTEeDeltaProtocol(
            position_unit=position_unit,
            robot_prompt=robot_prompt,
        )
    if client is None:
        if not base_url:
            raise ValueError("Creating a 'vlm' agent requires either `client` or `base_url`")
        client_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            in {
                "temperature",
                "top_p",
                "max_tokens",
                "timeout_s",
                "max_retries",
                "stream",
                "max_image_edge",
            }
        }
        if active_think != ThinkMode.FAST and "max_tokens" not in client_kwargs:
            client_kwargs["max_tokens"] = 1024
        client = OpenAICompatiblePolicyClient(
            base_url=base_url,
            model_name=model_name,
            api_key=api_key,
            think_mode=active_think,
            **client_kwargs,
        )
    wm_uri = kwargs.get("wm_uri")
    future_simulator = kwargs.get("future_simulator")
    if future_simulator is None and wm_uri:
        from wmllm.agent.world_model import WsWorldModelSimulator

        future_simulator = WsWorldModelSimulator(
            uri=str(wm_uri),
            critic_client=client if kwargs.get("wm_use_vlm_critic", False) else None,
        )

    agent_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        in {
            "budget",
            "world_model",
            "max_lookahead_trials",
            "predict_every_n_turns",
            "predict_on_feedback",
            "retry_on_parse_error",
        }
    }
    if future_simulator is not None:
        agent_kwargs["future_simulator"] = future_simulator
    return EmbodiedAgent(
        client,
        name=name,
        protocol=protocol,
        mode=mode,
        think_mode=active_think,
        **agent_kwargs,
    )


def _build_wait_agent(
    *,
    protocol: ActionProtocol | None = None,
    name: str = "baseline:all_wait",
    **_: Any,
) -> EmbodiedAgent:
    return EmbodiedAgent(
        StaticWaitPolicyClient(),
        name=name,
        protocol=protocol,
        mode=AgentMode.DIRECT,
        retry_on_parse_error=False,
    )


def _build_ws_agent(
    *,
    uri: str = "ws://127.0.0.1:10093",
    name: str = "ws_policy",
    api_key: str | None = None,
    default_space: ActionSpace | str = ActionSpace.JOINT_POS,
    protocol: ActionProtocol | None = None,
    **kwargs: Any,
) -> WebsocketPolicyBackend:
    return WebsocketPolicyBackend(
        uri=uri,
        name=name,
        api_key=api_key,
        default_space=ActionSpace(default_space),
        protocol=protocol,  # type: ignore[arg-type]
        **kwargs,
    )


for _alias in ("vlm", "openai", "sglang", "vllm"):
    register_agent(_alias, _build_vlm_agent)

for _alias in ("ws", "websocket", "lawam", "starvla", "openpi", "xpolicylab"):
    register_agent(_alias, _build_ws_agent)

register_agent("all_wait", _build_wait_agent)
register_agent("wait", _build_wait_agent)


def create_agent(kind: str = "vlm", **kwargs: Any) -> AgentPolicy:
    """Instantiate an AgentPolicy by backend kind (`vlm`, `sglang`, `lawam`, `openpi`, `ws`, `all_wait`)."""
    key = kind.strip().lower()
    factory = _AGENT_REGISTRY.get(key)
    if factory is None:
        raise KeyError(
            f"Unknown agent backend {kind!r}. Registered: {', '.join(list_agent_backends())}"
        )
    return factory(**kwargs)
