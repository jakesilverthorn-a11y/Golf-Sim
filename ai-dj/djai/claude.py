"""One place for how the app talks to Claude: time limits, quick settings, plain-language errors."""

from __future__ import annotations

import errno

from pydantic import BaseModel, ConfigDict

from .progress import Mistake

MODEL = "claude-opus-5-5"
TIMEOUT = 90.0  # seconds per attempt; the library's own default is ten minutes, three times over
RETRIES = 1


def _all_required(schema: dict) -> None:
    """List every field as required: Claude limits how many optional fields a form may have."""
    schema["required"] = list(schema.get("properties", {}))
    for prop in schema.get("properties", {}).values():
        prop.pop("default", None)


class Form(BaseModel):
    """A form for Claude to fill in. Defaults still work when building one in Python."""

    model_config = ConfigDict(json_schema_extra=_all_required)


def ask(system: str, content: str, form: type[BaseModel], client=None) -> BaseModel:
    """Send one request and return the filled-in form."""
    import anthropic

    client = client or anthropic.Anthropic(timeout=TIMEOUT, max_retries=RETRIES)
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low"},  # filling in a form needs little thought; keep it quick
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=form,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined this request; try describing it differently")
    if response.parsed_output is None:
        raise RuntimeError(f"Claude's answer was incomplete ({response.stop_reason}); please try again")
    return response.parsed_output


def explain(e: Exception) -> str:
    """An error as a sentence that says what to do about it."""
    import anthropic

    if isinstance(e, anthropic.AuthenticationError) or "api_key" in str(e).lower():
        return "Your Anthropic API key was not accepted. Check it in Settings."
    if isinstance(e, anthropic.APITimeoutError):
        return "Claude took too long to answer. Please try again."
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach Claude. Check your internet connection and try again."
    if isinstance(e, anthropic.APIStatusError):
        if "credit balance" in str(e).lower():
            return "Your Anthropic account has no credit left. Add some at platform.claude.com under Billing."
        if isinstance(e, anthropic.RateLimitError):
            return "Your Anthropic account is over its limit right now. Wait a minute and try again."
        if e.status_code >= 500:
            return "Claude is busy right now. Please try again in a minute."
    if isinstance(e, Mistake):
        return str(e)
    if isinstance(e, MemoryError):
        return "Your computer ran out of memory. Close other programs and try again."
    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
        return "Your disk is full. Delete some old remixes or other files and try again."
    return f"Something went wrong in the app ({type(e).__name__}: {e})."
