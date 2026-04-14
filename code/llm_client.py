"""OpenAI-compatible chat client for MedPrompt consensus."""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from config import LLM_DEFAULT_MODEL, LLM_TEMPERATURE

_log = logging.getLogger(__name__)

try:
    from openai import OpenAI
except ImportError as e:  # pragma: no cover
    OpenAI = None  # type: ignore
    _import_error = e
else:
    _import_error = None


def get_api_key(explicit: Optional[str] = None) -> str:
    key = explicit or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "Set OPENAI_API_KEY in the environment, or pass --api-key / OPENAI_API_KEY in .env"
        )
    return key


def make_llm_caller(
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: Optional[float] = None,
):
    if OpenAI is None:
        raise ImportError("Install openai: pip install openai") from _import_error

    temp = LLM_TEMPERATURE if temperature is None else float(temperature)
    model = model or os.environ.get("OPENAI_MODEL", LLM_DEFAULT_MODEL)
    client = OpenAI(api_key=get_api_key(api_key))
    _log.info("LLM client ready (model=%s)", model)

    def llm(system: str, user: str) -> str:
        t0 = time.perf_counter()
        u_len = len(user)
        _log.debug("OpenAI chat.completions.create starting (user_chars=%s)...", u_len)
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=temp,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as e:
            _log.exception("OpenAI API call failed after %.2fs: %s", time.perf_counter() - t0, e)
            raise
        elapsed = time.perf_counter() - t0
        text = (resp.choices[0].message.content or "").strip()
        _log.info(
            "OpenAI response received in %.2fs (reply_chars=%s)",
            elapsed,
            len(text),
        )
        return text

    return llm
