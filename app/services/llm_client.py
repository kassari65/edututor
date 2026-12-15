"""Async OpenAI-compatible client service for local Ollama and cloud LLM/Embedding APIs.

All upstream credentials remain strictly server-side inside Settings (.env).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from app.config import Settings
from app.schemas import ChatRequest, ChatResponse, EmbedRequest, EmbedResponse, TokenUsage

logger = logging.getLogger("edututor.ai_service")

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


class UpstreamAIError(Exception):
    """Base exception for sanitized upstream AI failures."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _split_think_tags(text: str) -> tuple[str, str | None]:
    """Separate inline `<think>...</think>` blocks if returned inside content."""
    matches = _THINK_TAG_RE.findall(text)
    if not matches:
        return text, None
    reasoning = "\n".join(m.strip() for m in matches if m.strip()) or None
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    return cleaned, reasoning


def _model_matches(configured: str, installed_names: set[str]) -> bool:
    """Check whether a configured model tag is present (handles Ollama :latest & Gemini models/)."""
    target = configured.strip()
    if target in installed_names:
        return True
    if f"models/{target}" in installed_names:
        return True
    if target.startswith("models/") and target[7:] in installed_names:
        return True
    if ":" not in target and f"{target}:latest" in installed_names:
        return True
    return False


def sort_embedding_data(items: Sequence[Any]) -> list[Any]:
    """Order OpenAI-compatible embedding items by index, tolerating missing/None index 0.

    Google Gemini's OpenAI-compatible API omits protobuf3 default `"index": 0`, so the
    OpenAI SDK parses index 0 as `None` while subsequent items carry integer indices `1, 2, ...`.
    """
    indexed = list(enumerate(items))
    if not any(getattr(item, "index", None) is not None for _, item in indexed):
        return [item for _, item in indexed]
    return [
        item
        for _, item in sorted(
            indexed,
            key=lambda pair: (
                0 if getattr(pair[1], "index", None) is None else int(pair[1].index),
                pair[0],
            ),
        )
    ]


def _upstream_error_summary(exc: APIStatusError) -> str:
    """Extract a short upstream error summary for server logs without exposing secrets."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            msg = err.get("message") or err.get("status")
            if msg:
                return str(msg)[:200]
    return str(getattr(exc, "message", ""))[:200]


class AIService:
    """Unified async client for chat completions, SSE streaming, and embeddings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        timeout = httpx.Timeout(
            connect=10.0,
            read=settings.llm_timeout_seconds,
            write=30.0,
            pool=10.0,
        )
        self._http_client = httpx.AsyncClient(timeout=timeout)
        llm_key = settings.llm_api_key.get_secret_value().strip()
        self._llm_client = AsyncOpenAI(
            base_url=settings.llm_base_url.strip(),
            api_key=llm_key,
            http_client=self._http_client,
            max_retries=1,
        )

        same_embed_endpoint = (
            settings.effective_embedding_base_url == settings.llm_base_url.strip()
            and settings.effective_embedding_api_key == llm_key
        )
        if same_embed_endpoint:
            self._embed_client = self._llm_client
            self._embed_http_client: httpx.AsyncClient | None = None
        else:
            self._embed_http_client = httpx.AsyncClient(timeout=timeout)
            self._embed_client = AsyncOpenAI(
                base_url=settings.effective_embedding_base_url,
                api_key=settings.effective_embedding_api_key,
                http_client=self._embed_http_client,
                max_retries=1,
            )

    async def aclose(self) -> None:
        await self._http_client.aclose()
        if self._embed_http_client is not None:
            await self._embed_http_client.aclose()

    def resolve_llm_model(self, requested_model: str | None) -> str:
        default_model = self._settings.llm_model
        if not requested_model or requested_model == default_model:
            return default_model
        if not self._settings.allow_model_override:
            raise UpstreamAIError(
                status_code=400,
                detail="Custom model override is disabled on this server.",
            )
        return requested_model

    def resolve_embedding_model(self, requested_model: str | None) -> str:
        default_model = self._settings.embedding_model
        if not requested_model or requested_model == default_model:
            return default_model
        if not self._settings.allow_model_override:
            raise UpstreamAIError(
                status_code=400,
                detail="Custom embedding model override is disabled on this server.",
            )
        return requested_model

    def _build_messages(self, req: ChatRequest) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if req.system_prompt:
            messages.append({"role": "system", "content": req.system_prompt})
        for msg in req.messages:
            messages.append({"role": msg.role, "content": msg.content})
        return messages

    def _chat_extra_body(self, req: ChatRequest) -> dict[str, Any] | None:
        if req.enable_thinking:
            return None
        provider = self._settings.llm_provider.strip().lower()
        if provider == "ollama":
            # Ollama's OpenAI-compatible API uses `reasoning_effort="none"` to disable
            # Qwen3 reasoning tokens, keeping interactive responses fast and complete.
            return {"reasoning_effort": "none"}
        if provider == "gemini":
            # Keep Gemini 3 internal thinking minimal when thinking is off so output tokens
            # are spent on the student-facing answer instead of hidden reasoning.
            return {"reasoning_effort": "minimal"}
        return None

    async def chat(self, req: ChatRequest) -> ChatResponse:
        model = self.resolve_llm_model(req.model)
        messages = self._build_messages(req)
        extra_body = self._chat_extra_body(req)

        started = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
                "stream": False,
            }
            if extra_body is not None:
                kwargs["extra_body"] = extra_body

            completion = await self._llm_client.chat.completions.create(**kwargs)
        except APITimeoutError as exc:
            logger.warning("Upstream LLM request timed out: %s", type(exc).__name__)
            raise UpstreamAIError(
                504, "Upstream AI model timed out while generating a response."
            ) from exc
        except APIConnectionError as exc:
            logger.error("Upstream LLM connection failed: %s", type(exc).__name__)
            raise UpstreamAIError(503, "Upstream AI service is currently unreachable.") from exc
        except APIStatusError as exc:
            logger.error(
                "Upstream LLM returned HTTP %s: %s",
                exc.status_code,
                _upstream_error_summary(exc),
            )
            raise UpstreamAIError(
                502, f"Upstream AI service error (HTTP {exc.status_code})."
            ) from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        choice = completion.choices[0]
        raw_content = choice.message.content or ""
        reasoning = getattr(choice.message, "reasoning", None) or getattr(
            choice.message, "reasoning_content", None
        )

        reply, inline_reasoning = _split_think_tags(raw_content)
        if not reasoning and inline_reasoning:
            reasoning = inline_reasoning
        if not req.enable_thinking:
            reasoning = None

        usage = None
        if completion.usage is not None:
            usage = TokenUsage(
                prompt_tokens=completion.usage.prompt_tokens or 0,
                completion_tokens=completion.usage.completion_tokens or 0,
                total_tokens=completion.usage.total_tokens or 0,
            )

        return ChatResponse(
            id=completion.id or f"chatcmpl-{int(time.time() * 1000)}",
            model=completion.model or model,
            reply=reply,
            reasoning=reasoning,
            usage=usage,
            latency_ms=latency_ms,
        )

    async def chat_stream(self, req: ChatRequest) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) chunks for interactive frontend streaming."""
        model = self.resolve_llm_model(req.model)
        messages = self._build_messages(req)
        extra_body = self._chat_extra_body(req)
        started = time.perf_counter()

        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
                "stream": True,
            }
            if extra_body is not None:
                kwargs["extra_body"] = extra_body

            stream = await self._llm_client.chat.completions.create(**kwargs)
            resolved_model = model

            async for chunk in stream:
                if getattr(chunk, "model", None):
                    resolved_model = chunk.model
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None) or ""
                reasoning = ""
                if req.enable_thinking:
                    reasoning = (
                        getattr(delta, "reasoning", None)
                        or getattr(delta, "reasoning_content", None)
                        or ""
                    )

                if content or reasoning:
                    payload: dict[str, str] = {}
                    if content:
                        payload["content"] = content
                    if reasoning:
                        payload["reasoning"] = reasoning
                    yield f"event: delta\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            done_payload = {"model": resolved_model, "latency_ms": latency_ms}
            yield f"event: done\ndata: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

        except APITimeoutError:
            logger.warning("Upstream LLM streaming timed out")
            yield 'event: error\ndata: {"detail": "Upstream AI model timed out."}\n\n'
        except APIConnectionError:
            logger.error("Upstream LLM streaming connection failed")
            yield 'event: error\ndata: {"detail": "Upstream AI service is unreachable."}\n\n'
        except APIStatusError as exc:
            logger.error(
                "Upstream LLM streaming returned HTTP %s: %s",
                exc.status_code,
                _upstream_error_summary(exc),
            )
            err_payload = {"detail": f"Upstream AI service error (HTTP {exc.status_code})."}
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
        except Exception:
            logger.exception("Unexpected error during chat stream")
            yield 'event: error\ndata: {"detail": "Internal streaming error."}\n\n'

    async def embed(self, req: EmbedRequest) -> EmbedResponse:
        model = self.resolve_embedding_model(req.model)
        started = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "input": req.texts,
            }
            if self._settings.embedding_dimensions is not None:
                kwargs["dimensions"] = self._settings.embedding_dimensions
            response = await self._embed_client.embeddings.create(**kwargs)
        except APITimeoutError as exc:
            logger.warning("Upstream embedding timed out")
            raise UpstreamAIError(504, "Upstream embedding model timed out.") from exc
        except APIConnectionError as exc:
            logger.error("Upstream embedding connection failed")
            raise UpstreamAIError(
                503, "Upstream embedding service is currently unreachable."
            ) from exc
        except APIStatusError as exc:
            logger.error(
                "Upstream embedding returned HTTP %s: %s",
                exc.status_code,
                _upstream_error_summary(exc),
            )
            raise UpstreamAIError(
                502, f"Upstream embedding service error (HTTP {exc.status_code})."
            ) from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        ordered = sort_embedding_data(response.data)
        vectors = [list(item.embedding) for item in ordered]
        dimensions = len(vectors[0]) if vectors else 0

        return EmbedResponse(
            model=response.model or model,
            dimensions=dimensions,
            embeddings=vectors,
            latency_ms=latency_ms,
        )

    async def list_available_models(self) -> list[str]:
        """List installed/available model names without exposing upstream URLs or keys."""
        if self._settings.ollama_native_url.strip():
            url = f"{self._settings.ollama_native_url.rstrip('/')}/api/tags"
            try:
                resp = await self._http_client.get(url, timeout=3.0)
                resp.raise_for_status()
                data = resp.json()
                return sorted(
                    str(item["name"])
                    for item in data.get("models", [])
                    if isinstance(item, dict) and item.get("name")
                )
            except httpx.HTTPError:
                return []

        try:
            models = await self._llm_client.models.list(timeout=5.0)
            return sorted(item.id for item in models.data if getattr(item, "id", None))
        except Exception:
            return []

    async def check_readiness(self) -> tuple[bool, dict[str, bool]]:
        """Check upstream reachability and availability of configured LLM & embedding models."""
        llm_model = self._settings.llm_model
        embed_model = self._settings.embedding_model

        if self._settings.ollama_native_url.strip():
            url = f"{self._settings.ollama_native_url.rstrip('/')}/api/tags"
            try:
                resp = await self._http_client.get(url, timeout=3.0)
                resp.raise_for_status()
                installed = {
                    str(item["name"])
                    for item in resp.json().get("models", [])
                    if isinstance(item, dict) and item.get("name")
                }
                return True, {
                    llm_model: _model_matches(llm_model, installed),
                    embed_model: _model_matches(embed_model, installed),
                }
            except httpx.HTTPError:
                return False, {llm_model: False, embed_model: False}

        # Cloud / generic OpenAI-compatible fallback (Gemini returns `models/<name>`)
        try:
            models = await self._llm_client.models.list(timeout=5.0)
            available = {item.id for item in models.data if getattr(item, "id", None)}
            return True, {
                llm_model: _model_matches(llm_model, available) if available else True,
                embed_model: _model_matches(embed_model, available) if available else True,
            }
        except Exception:
            return False, {llm_model: False, embed_model: False}
