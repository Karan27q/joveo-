"""Gemini LLM factory and resilient structured-output invocation helpers."""

from __future__ import annotations

import time
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from talent_scout.config import Settings

T = TypeVar("T", bound=BaseModel)


def create_gemini_llm(
    settings: Settings,
    *,
    use_fallback: bool = False,
    temperature: float = 0.1,
) -> BaseChatModel:
    """Instantiate a ChatGoogleGenerativeAI model from runtime settings."""
    if not settings.google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Copy .env.example to .env and set GOOGLE_API_KEY."
        )
    model_name = settings.gemini_fallback_model if use_fallback else settings.gemini_model
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.google_api_key,
        temperature=temperature,
        max_retries=2,
    )


def invoke_structured_with_retry(
    schema: type[T],
    messages: list[BaseMessage],
    settings: Settings,
    *,
    primary_llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    max_attempts: int = 2,
) -> T:
    """Invoke structured output with retries and a fallback model on malformed/transient errors."""
    models: list[BaseChatModel] = []
    if primary_llm is not None:
        models.append(primary_llm)
    else:
        models.append(create_gemini_llm(settings, use_fallback=False))

    if fallback_llm is not None:
        models.append(fallback_llm)
    elif primary_llm is None and settings.gemini_fallback_model != settings.gemini_model:
        models.append(create_gemini_llm(settings, use_fallback=True))

    last_error: Exception | None = None
    for model in models:
        structured = model.with_structured_output(schema)
        for attempt in range(max_attempts):
            try:
                result: Any = structured.invoke(messages)
                if isinstance(result, schema):
                    return result
                if isinstance(result, dict):
                    return schema.model_validate(result)
                raise TypeError(f"Unexpected structured output type: {type(result)}")
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt + 1 < max_attempts:
                    time.sleep(0.8 * (attempt + 1))

    raise RuntimeError(f"Structured output failed for {schema.__name__}: {last_error}") from last_error
