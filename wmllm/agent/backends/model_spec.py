"""Provider-agnostic model + reasoning-effort specification parser.

Design guarantees:
1. Decouples model families/aliases (`gpt-*`, `gemini-*`, AGY short names `neon`, `helium`,
   `carbon`, `hydrogen`, `orchestrator`) from transport providers (`"codex"`, `"agy"`, `"http"`).
2. Treats HTTP model names (`api_base` / `local:` / `openai:` / `GEMINI:` / `api:`) as 100%
   opaque strings: trailing effort tokens, spaces, colons, and hyphens are never stripped from
   HTTP model names.
3. Never holds API keys or credentials (`ModelSpec` is safe to log, hash, cache, and `repr()`).
4. Rejects ambiguous, conflicting, or unknown unprefixed model strings instead of silently
   falling back to a default closed-source provider.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace

VALID_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
)

_EFFORT_ALIASES: dict[str, str] = {
    "extra": "xhigh",
    "extra-high": "xhigh",
    "extra_high": "xhigh",
}

_FIXED_AGY_MODELS: frozenset[str] = frozenset(
    {
        "gemini-pro-orchestrator-neon",
        "gemini-pro-orchestrator",
    }
)

_CODEX_SHORT_ALIASES: dict[tuple[str, ...], str] = {
    ("astra",): "gpt-6.3-astra",
    ("gpt", "astra"): "gpt-6.3-astra",
}

_AGY_SHORT_ALIASES: dict[tuple[str, ...], str] = {
    ("neon",): "gemini-4-neon",
    ("gemini", "neon"): "gemini-4-neon",
    ("gemini", "4", "neon"): "gemini-4-neon",
    ("carbon",): "gemini-4-carbon",
    ("gemini", "carbon"): "gemini-4-carbon",
    ("gemini", "4", "carbon"): "gemini-4-carbon",
    ("helium",): "gemini-helium",
    ("gemini", "helium"): "gemini-helium",
    ("hydrogen",): "gemini-4-hydrogen",
    ("gemini", "hydrogen"): "gemini-4-hydrogen",
    ("gemini", "4", "hydrogen"): "gemini-4-hydrogen",
    ("orchestrator",): "gemini-pro-orchestrator",
    ("gemini", "orchestrator"): "gemini-pro-orchestrator",
    ("gemini", "pro", "orchestrator"): "gemini-pro-orchestrator",
    ("orchestrator", "neon"): "gemini-pro-orchestrator-neon",
    ("gemini", "orchestrator", "neon"): "gemini-pro-orchestrator-neon",
    ("gemini", "pro", "orchestrator", "neon"): "gemini-pro-orchestrator-neon",
}

_OPENAI_O_SERIES_RE = re.compile(r"^o[134](?:-(?:mini|pro|preview))?$", re.IGNORECASE)
_SAFE_CLOSED_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def normalize_effort(effort: str | None) -> str | None:
    """Normalize and validate an explicit reasoning effort string."""
    if effort is None:
        return None
    if not isinstance(effort, str):
        raise TypeError("effort must be a string or None")
    cleaned = effort.strip().lower()
    if not cleaned:
        return None
    cleaned = _EFFORT_ALIASES.get(cleaned, cleaned)
    if cleaned not in VALID_EFFORTS:
        raise ValueError(
            f"Unsupported reasoning effort {effort!r}; expected one of {sorted(VALID_EFFORTS)}"
        )
    return cleaned


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Parsed, credential-free provider + model + effort specification."""

    provider: str
    model: str
    effort: str | None = None
    endpoint: str | None = None
    wire_api: str = "chat"
    inferred_mode: str | None = None

    @property
    def agy_wire_model_id(self) -> str:
        """Return the full ACP `modelId` expected by `agy acp` `session/set_model`."""
        if self.provider != "agy":
            raise ValueError("agy_wire_model_id is only available for provider='agy'")
        if self.model in _FIXED_AGY_MODELS:
            if self.effort is not None:
                raise ValueError(
                    f"Model {self.model!r} has a fixed reasoning tier and does not accept effort={self.effort!r}"
                )
            return self.model
        return f"{self.model}-{self.effort}" if self.effort else self.model


def _merge_efforts(
    inline_effort: str | None, explicit_effort: str | None, *, raw_spec: str
) -> str | None:
    if inline_effort is not None and explicit_effort is not None:
        if inline_effort != explicit_effort:
            raise ValueError(
                f"Conflicting reasoning effort in model spec {raw_spec!r} ({inline_effort!r}) "
                f"vs explicit effort={explicit_effort!r}"
            )
        return explicit_effort
    return explicit_effort if explicit_effort is not None else inline_effort


def _tokenize_closed_spec(text: str) -> list[str]:
    """Split a closed-source natural model string on whitespace, colons, `@`, and hyphens while keeping decimal versions intact."""
    parts: list[str] = []
    for chunk in re.split(r"[\s:@]+", text.strip()):
        if not chunk:
            continue
        # Keep decimal versions like `6.3` or `2.5` together while splitting hyphenated words
        for sub in chunk.split("-"):
            if sub:
                parts.append(sub)
    return parts


def _resolve_closed_tokens(
    tokens: list[str],
    *,
    forced_provider: str | None,
    has_explicit_prefix: bool,
    raw_body: str,
    raw_spec: str,
    explicit_effort: str | None,
) -> tuple[str, str, str | None]:
    if not tokens:
        if forced_provider == "codex" and has_explicit_prefix:
            return "codex", "gpt-6.3-astra", explicit_effort
        raise ValueError(f"Empty model identifier in {raw_spec!r}")

    lower_tokens = tuple(t.lower() for t in tokens)

    # 1. Exact fixed-tier AGY models BEFORE trailing effort extraction (`neon` is not an effort,
    #    and `gemini-pro-orchestrator-neon high` must fail explicitly rather than misparsing)
    if lower_tokens in _AGY_SHORT_ALIASES:
        canonical = _AGY_SHORT_ALIASES[lower_tokens]
        if forced_provider == "codex":
            raise ValueError(
                f"AGY model {canonical!r} cannot be routed through provider='codex'"
            )
        if canonical in _FIXED_AGY_MODELS and explicit_effort is not None:
            raise ValueError(
                f"Model {canonical!r} has a fixed reasoning tier and does not accept effort={explicit_effort!r}"
            )
        return "agy", canonical, explicit_effort

    # 2. Extract optional trailing effort token (only when at least 1 model token precedes it)
    inline_effort: str | None = None
    candidate_tail = _EFFORT_ALIASES.get(lower_tokens[-1], lower_tokens[-1])
    if len(lower_tokens) >= 2 and candidate_tail in VALID_EFFORTS:
        inline_effort = candidate_tail
        tokens = tokens[:-1]
        lower_tokens = lower_tokens[:-1]

    merged_effort = _merge_efforts(inline_effort, explicit_effort, raw_spec=raw_spec)

    # 3. Re-check AGY short aliases & fixed-tier orchestrator models after stripping trailing effort
    if lower_tokens in _AGY_SHORT_ALIASES:
        canonical = _AGY_SHORT_ALIASES[lower_tokens]
        if forced_provider == "codex":
            raise ValueError(
                f"AGY model {canonical!r} cannot be routed through provider='codex'"
            )
        if canonical in _FIXED_AGY_MODELS and merged_effort is not None:
            raise ValueError(
                f"Model {canonical!r} has a fixed reasoning tier and does not accept effort={merged_effort!r}"
            )
        return "agy", canonical, merged_effort

    # Guard against `gemini 4 helium` / `gemini-4-helium`: AGY's live catalog ID is `gemini-helium`
    if lower_tokens == ("gemini", "4", "helium"):
        raise ValueError(
            "AGY Helium model ID is 'gemini-helium' (without '-4-'); use 'gemini helium' or 'helium'"
        )

    # 4. GPT / OpenAI reasoning family (including `astra` short alias) -> Codex keyless provider
    if lower_tokens in _CODEX_SHORT_ALIASES:
        canonical_codex = _CODEX_SHORT_ALIASES[lower_tokens]
        if forced_provider == "agy" and not has_explicit_prefix:
            raise ValueError(
                f"GPT/OpenAI model {canonical_codex!r} cannot be routed to provider='agy' without explicit 'agy:' prefix"
            )
        return forced_provider or "codex", canonical_codex, merged_effort

    first = lower_tokens[0]
    joined_lower = "-".join(lower_tokens)
    if (first == "gpt" and len(lower_tokens) >= 2) or _OPENAI_O_SERIES_RE.fullmatch(
        joined_lower
    ):
        if forced_provider == "agy" and not has_explicit_prefix:
            raise ValueError(
                f"GPT/OpenAI model {joined_lower!r} cannot be routed to provider='agy' without explicit 'agy:' prefix"
            )
        target_provider = forced_provider or "codex"
        return target_provider, joined_lower, merged_effort

    # 5. Gemini family -> AGY keyless provider
    if first == "gemini" and len(lower_tokens) >= 2:
        if forced_provider == "codex":
            raise ValueError(
                f"Gemini model {joined_lower!r} cannot be routed through provider='codex'"
            )
        return "agy", joined_lower, merged_effort

    # 6. AGY-hosted Claude 5.5 family (`claude-opus-5-5`, `claude-sonnet-5-5`, or `claude opus 5.5`)
    if (
        first == "claude"
        and len(lower_tokens) >= 3
        and lower_tokens[1]
        in (
            "opus",
            "sonnet",
        )
    ):
        if forced_provider == "codex":
            raise ValueError(
                f"Claude model {joined_lower!r} cannot be routed through provider='codex'"
            )
        normalized_claude_parts: list[str] = []
        for tok in lower_tokens:
            if re.fullmatch(r"\d+\.\d+", tok):
                normalized_claude_parts.extend(tok.split("."))
            else:
                normalized_claude_parts.append(tok)
        return "agy", "-".join(normalized_claude_parts), merged_effort

    # 7. Explicit provider prefix (`codex:<custom-id>` or `agy:<custom-id>`) allows forward-compatible model IDs
    if has_explicit_prefix and forced_provider in ("codex", "agy"):
        # Reconstruct base ID cleanly if trailing effort was stripped via `:` / space / `-`
        candidate_id = joined_lower if " " in raw_body or ":" in raw_body else raw_body
        if inline_effort is not None and candidate_id.lower().endswith(
            ("-" + inline_effort, ":" + inline_effort, " " + inline_effort)
        ):
            candidate_id = candidate_id[: -(len(inline_effort) + 1)]
        if not _SAFE_CLOSED_MODEL_ID_RE.fullmatch(candidate_id):
            raise ValueError(
                f"Invalid closed-source model ID {candidate_id!r} in {raw_spec!r}"
            )
        return forced_provider, candidate_id, merged_effort

    raise ValueError(
        f"Unrecognized unprefixed model spec {raw_spec!r}; pass an explicit provider prefix "
        "('codex:<model>', 'agy:<model>', 'local:<model>', 'openai:<model>', 'GEMINI:<model>') "
        "or supply api_base / endpoint for custom HTTP deployments"
    )


def parse_model_spec(
    spec: str,
    *,
    effort: str | None = None,
    api_base: str | None = None,
    provider: str | None = None,
    wire_api: str = "chat",
    default_model: str | None = None,
) -> ModelSpec:
    """Parse a user-supplied model/API spec into a normalized, credential-free `ModelSpec`."""
    if not isinstance(spec, str):
        raise TypeError("spec must be a string")
    if _CONTROL_CHAR_RE.search(spec):
        raise ValueError("Model spec must not contain control characters")
    if api_base is not None:
        if not isinstance(api_base, str) or not api_base.strip():
            raise ValueError("api_base must be a non-empty string when provided")
        if _CONTROL_CHAR_RE.search(api_base):
            raise ValueError("api_base must not contain control characters")
    if wire_api not in ("chat", "responses"):
        raise ValueError("wire_api must be 'chat' or 'responses'")
    if provider not in (None, "codex", "agy", "http"):
        raise ValueError("provider must be None, 'codex', 'agy', or 'http'")

    explicit_effort = normalize_effort(effort)
    raw = spec.strip()

    # Mode convenience shorthand (`model="harness"` or `model="auto"`)
    if raw.lower() in ("harness", "auto") and api_base is None and provider != "http":
        mode_shorthand = raw.lower()
        if not default_model or not isinstance(default_model, str):
            raise ValueError(
                f"Model shorthand {raw!r} requires a concrete default_model"
            )
        if default_model.strip().lower() in ("harness", "auto"):
            raise ValueError("default_model cannot itself be 'harness' or 'auto'")
        resolved = parse_model_spec(
            default_model,
            effort=explicit_effort,
            api_base=api_base,
            provider=provider,
            wire_api=wire_api,
        )
        if mode_shorthand == "harness" and resolved.provider == "http":
            raise ValueError("HTTP endpoints do not support mode='harness'")
        return replace(resolved, inferred_mode=mode_shorthand)

    prefix, has_colon, rest = raw.partition(":")
    prefix_lower = prefix.lower()

    # Detect HTTP channel first (Priority 1)
    is_raw_url = prefix_lower in ("http", "https") and rest.startswith("//")
    is_http_prefix = has_colon and (
        prefix_lower in ("local", "openai", "api", "gemini_api") or prefix == "GEMINI"
    )
    if api_base is not None or provider == "http" or is_raw_url or is_http_prefix:
        if provider in ("codex", "agy"):
            raise ValueError(
                f"Cannot combine HTTP endpoint/prefix in {spec!r} with keyless provider={provider!r}"
            )
        clean_base = api_base.strip() if api_base is not None else None
        if is_raw_url:
            if clean_base is not None and clean_base.rstrip("/") != raw.rstrip("/"):
                raise ValueError("Conflicting URLs passed in both spec and api_base")
            return ModelSpec(
                provider="http",
                model="",
                effort=explicit_effort,
                endpoint=raw,
                wire_api=wire_api,
            )
        if is_http_prefix:
            opaque_model = rest.strip()
            if not opaque_model:
                raise ValueError(f"Missing model name after '{prefix}:' in {spec!r}")
            if prefix_lower == "local":
                resolved_endpoint = clean_base or os.getenv(
                    "WM_VL_URL", "http://127.0.0.1:8000/v1"
                )
            elif prefix_lower == "openai":
                resolved_endpoint = clean_base or os.getenv(
                    "OPENAI_BASE_URL", "https://api.openai.com/v1"
                )
            elif prefix == "GEMINI" or prefix_lower == "gemini_api":
                resolved_endpoint = clean_base or os.getenv(
                    "GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                )
            else:  # api:<model>
                if not clean_base:
                    raise ValueError(
                        f"Spec {spec!r} requires an explicit api_base / endpoint"
                    )
                resolved_endpoint = clean_base
            return ModelSpec(
                provider="http",
                model=opaque_model,
                effort=explicit_effort,
                endpoint=resolved_endpoint.strip(),
                wire_api=wire_api,
            )
        if not clean_base:
            raise ValueError(
                "provider='http' requires an explicit api_base / endpoint or URL spec"
            )
        # Opaque HTTP model string: preserve spaces, colons, hyphens, and suffixes verbatim
        return ModelSpec(
            provider="http",
            model=raw,
            effort=explicit_effort,
            endpoint=clean_base,
            wire_api=wire_api,
        )

    if not raw:
        raise ValueError("Model spec must not be empty")

    # Closed-source keyless channel (`codex` or `agy`)
    forced_provider = provider
    has_explicit_closed_prefix = False
    body = raw
    if has_colon and prefix_lower in ("codex", "agy"):
        if forced_provider is not None and forced_provider != prefix_lower:
            raise ValueError(
                f"Conflicting provider={forced_provider!r} and prefix '{prefix}:' in {spec!r}"
            )
        forced_provider = prefix_lower
        has_explicit_closed_prefix = True
        body = rest.strip()

    tokens = _tokenize_closed_spec(body)
    resolved_provider, resolved_model, resolved_effort = _resolve_closed_tokens(
        tokens,
        forced_provider=forced_provider,
        has_explicit_prefix=has_explicit_closed_prefix,
        raw_body=body,
        raw_spec=raw,
        explicit_effort=explicit_effort,
    )
    return ModelSpec(
        provider=resolved_provider,
        model=resolved_model,
        effort=resolved_effort,
        endpoint=None,
        wire_api=wire_api,
    )
