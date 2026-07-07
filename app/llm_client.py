"""Shared Groq call helper - JSON-mode output validated against a Pydantic
model, with retry on a bad parse. Used by every LLM-reasoning node (Analyst,
Writer, Reviewer) so structured-output validation isn't duplicated per node.

Every call is also wrapped in a Langfuse generation span here, at the single
choke point all Groq calls go through - so per-agent token cost and model
breakdown show up in traces without each node having to instrument itself.
"""

import json
import os

from dotenv import load_dotenv
from groq import Groq, RateLimitError
from langfuse import get_client
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

load_dotenv()  # load here, not just in entrypoint scripts - this module reads the env var at import time
_client = Groq(api_key=os.environ["GROQ_API_KEY"])
_langfuse = get_client()

# llama-3.1-8b-instant (the original Analyst model) is deprecated by Groq as
# of 2026-06-17, shutting down 2026-08-16, with openai/gpt-oss-20b as Groq's
# own recommended replacement - switched proactively here rather than
# shipping a portfolio repo that breaks a few weeks after it's pushed. Still
# the smaller/cheaper tier relative to WRITER_MODEL/REVIEWER_MODEL, so the
# "route by task complexity" story is unchanged.
ANALYST_MODEL = "openai/gpt-oss-20b"
WRITER_MODEL = "openai/gpt-oss-120b"
REVIEWER_MODEL = "openai/gpt-oss-120b"


class StructuredOutputError(Exception):
    pass


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type(RateLimitError),
)
def _create_completion(**kwargs):
    """Groq free-tier rate limits (8,000 tokens/min on gpt-oss-120b, found
    the hard way in the sibling contract-search project's eval sweep) bite
    here too once we run the 20-question eval suite. Backing off on
    RateLimitError proactively instead of rediscovering the same failure."""
    model = kwargs.get("model")
    messages = kwargs.get("messages")
    with _langfuse.start_as_current_observation(
        name=f"groq:{model}", as_type="generation", model=model, input=messages
    ) as generation:
        resp = _client.chat.completions.create(**kwargs)
        usage = resp.usage
        generation.update(
            output=resp.choices[0].message.content,
            usage_details={
                "input": usage.prompt_tokens,
                "output": usage.completion_tokens,
                "total": usage.total_tokens,
            },
        )
        return resp


def call_structured(model: str, system_prompt: str, user_prompt: str, schema: type[BaseModel]):
    """Calls Groq in JSON mode and validates the response against `schema`.
    Retries (with the validation error fed back to the model) if the output
    doesn't parse or doesn't match the schema - mirrors the same
    schema-validated-before-trust pattern used for SQL generation elsewhere
    in this portfolio, applied here to agent-to-agent handoffs instead.

    This is the only retry loop here - it feeds the actual validation error
    back to the model, which is strictly better than a blind outer retry
    with no context, so there isn't a second retry layer wrapping this one."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    last_error = None
    for _ in range(3):
        resp = _create_completion(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        raw = resp.choices[0].message.content
        try:
            data = json.loads(raw)
            return schema.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": f"That response didn't match the required JSON schema. Error: {e}. Return corrected JSON only.",
                }
            )
    raise StructuredOutputError(f"Failed to get valid structured output: {last_error}")


def call_text(model: str, system_prompt: str, user_prompt: str) -> str:
    resp = _create_completion(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content
