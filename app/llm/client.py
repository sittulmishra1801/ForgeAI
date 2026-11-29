"""Google GenAI SDK wrapper with retries, structured output validation, and budget tracking."""

from __future__ import annotations

import inspect
import json
import random
import re
import time
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Protocol, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import MODEL_PRICING_PER_1M_USD, Settings, get_settings
from app.logging_config import logger
from app.models import UsageMetrics

T = TypeVar("T", bound=BaseModel)


class LLMUnavailableError(RuntimeError):
    """Raised when the selected LLM provider is temporarily unavailable or not configured."""

    status_code = 503
    failure_kind = "unavailable"

    def __init__(
        self,
        message: str = (
            "The configured LLM provider is temporarily unavailable. Please try again. "
            "Check the selected provider and model settings if the issue continues."
        ),
        *,
        provider_status_code: Optional[int] = None,
    ):
        self.public_message = message
        self.provider_status_code = provider_status_code
        super().__init__(message)


class LLMTimeoutError(LLMUnavailableError):
    """Raised when the selected provider does not respond before the configured timeout."""

    status_code = 504
    failure_kind = "timeout"

    def __init__(self, *, provider_status_code: Optional[int] = None):
        super().__init__(
            "The configured LLM provider did not respond before the timeout. Please retry. "
            "If this continues, increase LLM_TIMEOUT_SECONDS or select another supported model.",
            provider_status_code=provider_status_code,
        )


class LLMConfigurationError(LLMUnavailableError):
    """Raised when the selected provider rejects credentials or request configuration."""

    status_code = 502
    failure_kind = "configuration"

    def __init__(
        self,
        *,
        provider_status_code: Optional[int] = None,
        provider_name: str = "Gemini",
        key_variable: str = "GEMINI_API_KEY",
        model_variable: str = "GEMINI_FACTORY_MODEL",
        message: Optional[str] = None,
    ):
        status_text = (
            f" (provider status {provider_status_code})" if provider_status_code is not None else ""
        )
        super().__init__(
            message
            or (
                f"{provider_name} rejected the request{status_text}. Check {key_variable} and its "
                f"permissions, and verify {model_variable} names a supported model."
            ),
            provider_status_code=provider_status_code,
        )


class LLMResponseError(LLMUnavailableError):
    """Raised when a provider repeatedly returns content that does not match the schema."""

    status_code = 502
    failure_kind = "invalid_response"

    def __init__(self, schema_name: str, provider_name: str = "LLM provider"):
        super().__init__(
            f"{provider_name} returned a response that did not match the required {schema_name} format. "
            "Please retry."
        )


class LLMStructuredOutputUnsupportedError(LLMConfigurationError):
    """Raised when OpenRouter cannot provide strict JSON Schema output for the selection."""

    failure_kind = "unsupported_structured_output"

    def __init__(self, schema_name: str):
        LLMConfigurationError.__init__(
            self,
            provider_name="OpenRouter",
            key_variable="OPENROUTER_API_KEY",
            model_variable="OPENROUTER_MODEL",
            message=(
                f"OpenRouter rejected strict JSON Schema output for {schema_name}. Set "
                "OPENROUTER_MODEL to a model with structured_outputs support; routing is "
                "restricted to endpoints that support required parameters."
            ),
        )


class LLMOutputTruncatedError(LLMUnavailableError):
    """Raised when the provider stops a structured response at its output limit."""

    status_code = 502
    failure_kind = "output_truncated"

    def __init__(self, schema_name: str, *, context: Optional[str] = None):
        response_name = context or f"the {schema_name} structured response"
        super().__init__(
            f"OpenRouter truncated {response_name} before it was "
            "complete. ForgeAI now requests smaller evaluation batches; retry the build. "
            "If this continues, select a model with a larger output limit."
        )


class LLMStructuredValidationError(LLMUnavailableError):
    """Raised when complete structured output fails JSON or local Pydantic validation."""

    status_code = 502

    def __init__(self, schema_name: str, *, pydantic_validation: bool):
        if pydantic_validation:
            self.failure_kind = "pydantic_validation_failed"
            message = (
                f"OpenRouter returned a complete {schema_name} response, but local Pydantic "
                "validation rejected its fields. Select a model or endpoint with reliable "
                "structured_outputs support."
            )
        else:
            self.failure_kind = "invalid_structured_json"
            message = (
                f"OpenRouter returned a complete response for {schema_name}, but it was not "
                "valid JSON. Select a model with structured_outputs support and retry."
            )
        super().__init__(message)


def _strict_json_schema(schema: Type[BaseModel]) -> Dict[str, Any]:
    """Inline definitions and produce the required-property, closed-object strict schema."""
    root = schema.model_json_schema()
    definitions = root.pop("$defs", {})
    omitted_keywords = {
        "$schema",
        "title",
        "default",
        "examples",
        "deprecated",
        "minItems",
        "maxItems",
    }

    def normalize(node: Any, active_refs: tuple[str, ...] = ()) -> Any:
        if isinstance(node, list):
            return [normalize(item, active_refs) for item in node]
        if not isinstance(node, dict):
            return node

        reference = node.get("$ref")
        if reference is not None:
            prefix = "#/$defs/"
            if not reference.startswith(prefix):
                raise ValueError("Strict JSON Schema cannot use external references.")
            reference_name = reference[len(prefix) :]
            if reference_name in active_refs or reference_name not in definitions:
                raise ValueError("Strict JSON Schema contains an unsupported recursive reference.")
            resolved = dict(definitions[reference_name])
            resolved.update({key: value for key, value in node.items() if key != "$ref"})
            return normalize(resolved, active_refs + (reference_name,))

        result = {
            key: normalize(value, active_refs)
            for key, value in node.items()
            if key not in omitted_keywords and key not in {"$defs", "$ref"}
        }
        properties = result.get("properties")
        is_object = result.get("type") == "object" or isinstance(properties, dict)
        if is_object:
            properties = properties or {}
            additional = node.get("additionalProperties", False)
            if additional not in (False, None):
                raise ValueError(
                    "Strict JSON Schema cannot represent an object with arbitrary properties."
                )
            result["type"] = "object"
            result["properties"] = properties
            result["required"] = list(properties.keys())
            result["additionalProperties"] = False
        return result

    normalized = normalize(root)
    if not isinstance(normalized, dict):
        raise ValueError("Strict JSON Schema root must be an object.")
    return normalized


def _provider_error_details(exc: Exception) -> Optional[tuple[str, Optional[int], bool]]:
    """Return (failure kind, provider HTTP status, retryable) for known provider failures."""
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "timeout", None, True
    if isinstance(exc, (httpx.TransportError, ConnectionError)):
        return "unavailable", None, True

    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        if status_code in (408, 429) or 500 <= status_code < 600:
            return ("timeout" if status_code in (408, 504) else "unavailable"), status_code, True
        if 400 <= status_code < 500:
            return "configuration", status_code, False
        return None

    try:
        from google.genai.errors import APIError, ClientError, ServerError
    except ImportError:
        return None

    if not isinstance(exc, APIError):
        return None

    status_code = getattr(exc, "code", None)
    if not isinstance(status_code, int):
        status_code = None
    provider_status = str(getattr(exc, "status", "") or "").upper()

    if isinstance(exc, ServerError):
        transient = (
            status_code is not None and 500 <= status_code < 600
        ) or provider_status in {"DEADLINE_EXCEEDED", "UNAVAILABLE"}
    elif isinstance(exc, ClientError):
        transient = status_code in (408, 429) or provider_status == "RESOURCE_EXHAUSTED"
    else:
        transient = (
            status_code in (408, 429)
            or (status_code is not None and 500 <= status_code < 600)
            or provider_status in {"DEADLINE_EXCEEDED", "UNAVAILABLE", "RESOURCE_EXHAUSTED"}
        )

    if transient:
        kind = (
            "timeout"
            if status_code in (408, 504) or provider_status == "DEADLINE_EXCEEDED"
            else "unavailable"
        )
        return kind, status_code, True
    if status_code is not None and 400 <= status_code < 500:
        return "configuration", status_code, False
    return None


def _retry_after_seconds(exc: Exception) -> Optional[float]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    value = headers.get("Retry-After") if headers is not None else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _application_provider_error(
    kind: str,
    provider_status_code: Optional[int],
    provider_name: str = "Gemini",
    key_variable: str = "GEMINI_API_KEY",
    model_variable: str = "GEMINI_FACTORY_MODEL",
) -> LLMUnavailableError:
    if kind == "timeout":
        return LLMTimeoutError(provider_status_code=provider_status_code)
    if kind == "configuration":
        return LLMConfigurationError(
            provider_status_code=provider_status_code,
            provider_name=provider_name,
            key_variable=key_variable,
            model_variable=model_variable,
        )
    if provider_name == "OpenRouter":
        message = (
            "OpenRouter is temporarily unavailable. Please try again. If the configured model "
            "continues to fail, set OPENROUTER_MODEL to another supported model."
        )
    else:
        message = (
            "Gemini is temporarily unavailable. Please try again. If the configured model "
            "continues to fail, set GEMINI_FACTORY_MODEL, GEMINI_AGENT_MODEL, or "
            "GEMINI_JUDGE_MODEL to another supported model."
        )
    return LLMUnavailableError(message, provider_status_code=provider_status_code)


def _retry_delay(attempt: int, exc: Optional[Exception] = None) -> float:
    """Use capped full-jitter exponential backoff, never retrying before Retry-After."""
    cap = min(2**attempt, 12)
    delay = random.uniform(0, cap)
    retry_after = _retry_after_seconds(exc) if exc is not None else None
    return max(delay, retry_after) if retry_after is not None else delay


class BudgetExceededError(RuntimeError):
    """Raised when configured token or cost budget is exceeded."""


class LLMClientProtocol(Protocol):
    """Interface implemented by GeminiClient and test MockLLMClient."""

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        tools: Optional[List[Callable[..., Any]]] = None,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> str: ...

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> T: ...


def _extract_json_text(raw: str) -> str:
    """Safely extract JSON object or array from model output if wrapped in markdown fences."""
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    # Trim leading/trailing non-JSON chatter if present
    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    candidates = [idx for idx in (start_obj, start_arr) if idx != -1]
    if candidates:
        start = min(candidates)
        end_char = "}" if cleaned[start] == "{" else "]"
        end = cleaned.rfind(end_char)
        if end != -1 and end >= start:
            cleaned = cleaned[start : end + 1]
    return cleaned


def _estimate_cost(model: str, prompt_tokens: int, output_tokens: int) -> tuple[float, bool]:
    pricing = MODEL_PRICING_PER_1M_USD.get(model)
    if model == "gemini-3.7-flash" and datetime.now(timezone.utc).date() >= date(2027, 1, 1):
        pricing = (1.50, 7.50)
    reliable = pricing is not None
    if pricing is None:
        pricing = (0.15, 0.60)
    in_cost = (prompt_tokens / 1_000_000.0) * pricing[0]
    out_cost = (output_tokens / 1_000_000.0) * pricing[1]
    return round(in_cost + out_cost, 6), reliable


class GeminiClient:
    """Production LLM client for Gemini and OpenRouter's OpenAI-compatible API."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._client = None

    @property
    def _provider_name(self) -> str:
        return "OpenRouter" if self.settings.llm_provider == "openrouter" else "Gemini"

    @property
    def _key_variable(self) -> str:
        return "OPENROUTER_API_KEY" if self.settings.llm_provider == "openrouter" else "GEMINI_API_KEY"

    @property
    def _model_variable(self) -> str:
        return "OPENROUTER_MODEL" if self.settings.llm_provider == "openrouter" else "GEMINI_FACTORY_MODEL"

    def _target_model(self, model: Optional[str]) -> str:
        if self.settings.llm_provider == "openrouter":
            target_model = self.settings.openrouter_model.strip()
            if not target_model or target_model == "your_openrouter_model_id_here":
                raise LLMConfigurationError(
                    provider_name="OpenRouter",
                    key_variable="OPENROUTER_API_KEY",
                    model_variable="OPENROUTER_MODEL",
                )
            return target_model
        return model or self.settings.gemini_factory_model

    def _validate_openrouter_config(self) -> None:
        if not self.settings.openrouter_api_key or self.settings.openrouter_api_key == "your_openrouter_api_key_here":
            raise LLMConfigurationError(
                provider_name="OpenRouter",
                key_variable="OPENROUTER_API_KEY",
                model_variable="OPENROUTER_MODEL",
            )

    def _get_client(self):
        if self.settings.llm_provider != "gemini":
            raise LLMConfigurationError(
                provider_name=self._provider_name,
                key_variable=self._key_variable,
                model_variable=self._model_variable,
            )
        if not self.settings.gemini_api_key or self.settings.gemini_api_key == "your_gemini_api_key_here":
            raise LLMConfigurationError(
                provider_name="Gemini",
                key_variable="GEMINI_API_KEY",
                model_variable="GEMINI_FACTORY_MODEL",
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=self.settings.llm_timeout_seconds * 1000),
            )
        return self._client

    @staticmethod
    def _tool_schema(tool: Callable[..., Any]) -> Dict[str, Any]:
        signature = inspect.signature(tool)
        properties: Dict[str, Any] = {}
        required: List[str] = []
        type_names = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
        }
        for name, parameter in signature.parameters.items():
            annotation = parameter.annotation
            if isinstance(annotation, str):
                annotation = {
                    "str": str,
                    "int": int,
                    "float": float,
                    "bool": bool,
                }.get(annotation, str)
            properties[name] = {
                "type": type_names.get(annotation, "string"),
                "description": parameter.name.replace("_", " "),
            }
            if parameter.default is inspect.Parameter.empty:
                required.append(name)
        return {
            "type": "function",
            "function": {
                "name": tool.__name__,
                "description": inspect.getdoc(tool) or tool.__name__,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    def _openrouter_generate(
        self,
        *,
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_output_tokens: int,
        schema: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Callable[..., Any]]] = None,
    ) -> Any:
        self._validate_openrouter_config()
        messages: List[Dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})

        strict_schema = None
        if schema is not None:
            try:
                strict_schema = _strict_json_schema(schema)
            except ValueError:
                raise LLMConfigurationError(
                    provider_name="OpenRouter",
                    key_variable="OPENROUTER_API_KEY",
                    model_variable="OPENROUTER_MODEL",
                    message=(
                        f"OpenRouter strict structured output cannot represent the "
                        f"{schema.__name__} schema. Use a schema with fixed object properties "
                        "and try again."
                    ),
                ) from None
            prompt = (
                f"{prompt}\n\nReturn only a JSON object conforming to this JSON Schema:\n"
                f"{json.dumps(strict_schema, ensure_ascii=True)}"
            )
        messages.append({"role": "user", "content": prompt})

        tool_map = {tool.__name__: tool for tool in (tools or [])}
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": strict_schema,
                },
            }
            payload["provider"] = {"require_parameters": True}
        if tool_map:
            payload["tools"] = [self._tool_schema(tool) for tool in tool_map.values()]
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "X-Title": self.settings.app_name,
        }
        try:
            with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                for _ in range(6):
                    response = client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    try:
                        result = response.json()
                        provider_error = result.get("error")
                        if schema is not None and isinstance(provider_error, dict):
                            provider_message = str(provider_error.get("message", "")).lower()
                            if any(
                                marker in provider_message
                                for marker in (
                                    "json_schema",
                                    "response_format",
                                    "structured output",
                                    "structured_outputs",
                                )
                            ):
                                raise LLMStructuredOutputUnsupportedError(schema.__name__) from None
                        choice = result["choices"][0]
                        message = choice["message"]
                    except (ValueError, KeyError, IndexError, TypeError):
                        raise LLMResponseError(
                            schema.__name__ if schema else "text",
                            provider_name="OpenRouter",
                        ) from None

                    tool_calls = message.get("tool_calls") or []
                    if not tool_calls:
                        content = message.get("content") or ""
                        if isinstance(content, list):
                            content = "".join(
                                part.get("text", "") for part in content if isinstance(part, dict)
                            )
                        usage = result.get("usage") or {}
                        usage_metadata = SimpleNamespace(
                            prompt_token_count=usage.get("prompt_tokens", 0),
                            candidates_token_count=usage.get("completion_tokens", 0),
                            total_token_count=usage.get("total_tokens", 0),
                        )
                        return SimpleNamespace(
                            text=content,
                            usage_metadata=usage_metadata,
                            finish_reason=choice.get("finish_reason"),
                            native_finish_reason=(
                                choice.get("native_finish_reason")
                                or message.get("native_finish_reason")
                            ),
                        )

                    if not tool_map:
                        raise LLMResponseError("tool call", provider_name="OpenRouter")

                    messages.append(message)
                    for tool_call in tool_calls:
                        function = tool_call.get("function", {})
                        tool_name = function.get("name")
                        tool = tool_map.get(tool_name)
                        if tool is None:
                            raise LLMResponseError("tool call", provider_name="OpenRouter")
                        try:
                            arguments = json.loads(function.get("arguments") or "{}")
                            if not isinstance(arguments, dict):
                                raise ValueError("tool arguments must be a JSON object")
                            tool_output = tool(**arguments)
                        except (ValueError, TypeError, json.JSONDecodeError) as exc:
                            tool_output = json.dumps({"error": str(exc)})
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.get("id", ""),
                                "content": str(tool_output),
                            }
                        )
                    payload["messages"] = messages
        except httpx.HTTPStatusError:
            raise
        except httpx.TimeoutException:
            raise
        except httpx.TransportError:
            raise
        raise LLMResponseError("tool execution", provider_name="OpenRouter")

    def _generate_content(
        self,
        *,
        model: str,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_output_tokens: int,
        schema: Optional[Type[BaseModel]] = None,
        tools: Optional[List[Callable[..., Any]]] = None,
    ) -> Any:
        if self.settings.llm_provider == "openrouter":
            return self._openrouter_generate(
                model=model,
                prompt=prompt,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                schema=schema,
                tools=tools,
            )

        client = self._get_client()
        from google.genai import types

        config_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if tools:
            config_kwargs["tools"] = tools
        if schema is not None:
            config_kwargs["response_mime_type"] = "application/json"
            config_kwargs["response_schema"] = schema
        return client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )

    def _record_usage(
        self,
        response: Any,
        model: str,
        latency_ms: float,
        usage_tracker: Optional[UsageMetrics],
    ) -> None:
        if usage_tracker is None:
            return
        usage = getattr(response, "usage_metadata", None)
        p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        o_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        t_tok = int(getattr(usage, "total_token_count", 0) or (p_tok + o_tok))
        cost_delta, reliable = _estimate_cost(model, p_tok, o_tok)

        usage_tracker.total_llm_calls += 1
        usage_tracker.prompt_tokens += p_tok
        usage_tracker.output_tokens += o_tok
        usage_tracker.total_tokens += t_tok
        usage_tracker.api_latency_ms = round(usage_tracker.api_latency_ms + latency_ms, 2)
        usage_tracker.estimated_cost_usd = round(usage_tracker.estimated_cost_usd + cost_delta, 6)
        usage_tracker.pricing_reliable = usage_tracker.pricing_reliable and reliable

    def _check_budget(self, usage_tracker: Optional[UsageMetrics]) -> None:
        if usage_tracker is None:
            return
        if usage_tracker.total_tokens >= self.settings.max_total_tokens_per_run:
            usage_tracker.budget_exceeded = True
            usage_tracker.budget_stop_reason = (
                f"Token budget reached ({usage_tracker.total_tokens} >= {self.settings.max_total_tokens_per_run})"
            )
            raise BudgetExceededError(usage_tracker.budget_stop_reason)
        if usage_tracker.estimated_cost_usd >= self.settings.max_estimated_cost_usd:
            usage_tracker.budget_exceeded = True
            usage_tracker.budget_stop_reason = (
                f"Cost budget reached (${usage_tracker.estimated_cost_usd:.4f} >= ${self.settings.max_estimated_cost_usd:.2f})"
            )
            raise BudgetExceededError(usage_tracker.budget_stop_reason)

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1024,
        tools: Optional[List[Callable[..., Any]]] = None,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> str:
        self._check_budget(usage_tracker)
        target_model = self._target_model(model)
        t0 = time.perf_counter()
        response = None
        attempts = self.settings.llm_max_retries
        for attempt in range(attempts):
            try:
                response = self._generate_content(
                    model=target_model,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    tools=tools,
                )
                break
            except Exception as exc:
                details = _provider_error_details(exc)
                if details is None:
                    raise
                kind, provider_status_code, retryable = details
                if not retryable or attempt + 1 == attempts:
                    raise _application_provider_error(
                        kind,
                        provider_status_code,
                        self._provider_name,
                        self._key_variable,
                        self._model_variable,
                    ) from None
                time.sleep(_retry_delay(attempt, exc))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        assert response is not None
        self._record_usage(response, target_model, latency_ms, usage_tracker)
        return (response.text or "").strip()

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
        usage_tracker: Optional[UsageMetrics] = None,
    ) -> T:
        self._check_budget(usage_tracker)
        target_model = self._target_model(model)

        attempts = self.settings.llm_max_retries
        for attempt in range(attempts):
            t0 = time.perf_counter()
            try:
                response = self._generate_content(
                    model=target_model,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    schema=schema,
                )
            except (ValidationError, json.JSONDecodeError, ValueError):
                # Locally invalid request construction is not a transient provider failure.
                logger.warning(
                    "Structured request construction failed for schema=%s",
                    schema.__name__,
                )
                raise
            except Exception as exc:
                details = _provider_error_details(exc)
                if details is None:
                    raise
                kind, provider_status_code, retryable = details
                if (
                    self.settings.llm_provider == "openrouter"
                    and isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code in (400, 422)
                ):
                    raise LLMStructuredOutputUnsupportedError(schema.__name__) from None
                if not retryable or attempt + 1 == attempts:
                    raise _application_provider_error(
                        kind,
                        provider_status_code,
                        self._provider_name,
                        self._key_variable,
                        self._model_variable,
                    ) from None
                time.sleep(_retry_delay(attempt, exc))
                continue

            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._record_usage(response, target_model, latency_ms, usage_tracker)
            raw_text = response.text or ""
            if self.settings.llm_provider == "openrouter":
                finish_reason = str(
                    getattr(response, "finish_reason", "")
                    or getattr(response, "native_finish_reason", "")
                ).lower()
                if finish_reason in {"length", "max_tokens", "max_output_tokens"}:
                    logger.warning(
                        "Structured output truncated (schema=%s, finish_reason=%s)",
                        schema.__name__,
                        finish_reason,
                    )
                    raise LLMOutputTruncatedError(schema.__name__) from None
            try:
                cleaned = _extract_json_text(raw_text)
                return schema.model_validate_json(cleaned)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                if self.settings.llm_provider == "openrouter":
                    logger.warning(
                        "Strict structured output failed local validation (schema=%s, error_type=%s)",
                        schema.__name__,
                        "pydantic_validation"
                        if isinstance(exc, ValidationError)
                        else "invalid_json",
                    )
                    raise LLMStructuredValidationError(
                        schema.__name__,
                        pydantic_validation=isinstance(exc, ValidationError),
                    ) from None
                if attempt + 1 == attempts:
                    logger.warning(
                        "Structured output validation exhausted (schema=%s, attempts=%d)",
                        schema.__name__,
                        attempts,
                    )
                    raise LLMResponseError(schema.__name__, self._provider_name) from None
                logger.warning(
                    "Structured output validation failed (attempt %d/%d, schema=%s)",
                    attempt + 1,
                    attempts,
                    schema.__name__,
                )
                prompt += (
                    f"\n\nIMPORTANT: Your previous response failed JSON schema validation. "
                    f"Return ONLY valid JSON conforming strictly to {schema.__name__}."
                )
                time.sleep(_retry_delay(attempt))

        raise AssertionError("LLM attempt loop ended without a response or typed error")
