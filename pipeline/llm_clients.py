"""
Provider layer — OpenAI Responses API + Amazon Bedrock models.

One entry point, `call_model(client, config, system_prompt, user_content)`,
returns one result shape for every provider:

    {"success": bool, "data": dict|None,
     "tokens": {"input": int, "output": int, "total": int},
     "error": str|None, "raw_response": str (on failure only)}

so `run_pipeline.py` stays provider-blind.

Configs used for the paper: gpt-5-mini-tuned, claude-sonnet-bedrock,
gemma-3-27b-bedrock-noexample. The others are exploratory.

Configs ("tuned" = API knobs, not fine-tuning):
    gpt-5-mini-tuned      OpenAI gpt-5-mini,  reasoning=medium, verbosity=low, seed
    gpt-5.4-mini-tuned    OpenAI gpt-5.4-mini, same knobs
    claude-sonnet-bedrock Claude Sonnet on AWS Bedrock (AnthropicBedrock,
                          API key or standard AWS credential chain),
                          output_config effort=medium as the tuned-parity knob.
                          No temperature/top_p; no seed analog — run-to-run
                          variance expected.
    gpt-6-luna-bedrock    OpenAI GPT-6 Luna via Bedrock Converse
                          (global.openai.gpt-6-luna), 32K output cap.
    gemma-3-27b-bedrock  Google Gemma 3 27B IT through the native Bedrock
                          Converse API, temperature=0.
    gemma-3-27b-bedrock-grounded
                          Same model/settings with an evidence-only system
                          addendum designed to suppress unsupported scores.
    gemma-3-27b-bedrock-noexample
                          Same model/settings; v4 prompts with the sample-
                          answer numbers replaced by placeholders.
    gemma-3-27b-bedrock-noexample-rules
                          No-example prompts + the GROUNDING_RULES addendum.

OpenAI calls use the Responses API with a fixed prompt_cache_key as a
pseudo-seed (gpt-5 reasoning models reject `seed`).
"""

from __future__ import annotations

import json
import os
import time
import re

from prompts import GROUNDING_RULES

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------

_GEMMA_EVIDENCE_GUARDRAIL = """
FINAL EVIDENCE-ONLY RULES — DO NOT HALLUCINATE:
- Never invent, infer, estimate, reconstruct, or guess a cognitive-test score
  or sub-score. Precision is more important than recall.
- Return a non-null numeric value only when the ORIGINAL CLINICAL NOTE
  explicitly documents that value or contains an unambiguous scored response
  from which the requested leaf is directly read.
- A test name, section heading, blank/template form, eligibility threshold,
  diagnosis, qualitative cognitive description, plan to administer a test, or
  reference to an unavailable/other note is NOT evidence of a score.
- Do not convert diagnoses, symptoms, prose, ranges, cutoffs, or eligibility
  criteria into MMSE, Columbia mMMS, or CDR values.
- Every non-null extracted number must have a local_context quote copied
  verbatim from the original note that directly supports that exact number. If
  you cannot provide that quote, omit the leaf/value rather than guessing.
- For reviewer calls, remove any unsupported first-pass leaf. Do not preserve
  or add a value merely because it looks plausible or makes totals reconcile.
- When evidence is absent, ambiguous, contradictory, or only templated, return
  no extraction for it using the empty/null behavior required by the JSON
  schema. Never fill missing information from medical knowledge.
""".strip()

CONFIGS: dict[str, dict] = {
    "gpt-5-mini-tuned": {
        "label": "gpt-5-mini-tuned",
        "provider": "openai",
        "model": "gpt-5-mini",
        "reasoning": "medium",
        "verbosity": "low",
        "seed": 12345,
        "tag": "gpt5minituned",
        "description": "gpt-5-mini with Responses-API tuning: reasoning "
                       "effort=medium, verbosity=low, seed=12345.",
    },
    "gpt-5.4-mini-tuned": {
        "label": "gpt-5.4-mini-tuned",
        "provider": "openai",
        "model": "gpt-5.4-mini",
        "reasoning": "medium",
        "verbosity": "low",
        "seed": 12345,
        "tag": "gpt54minituned",
        "description": "gpt-5.4-mini with the same tuning knobs as "
                       "gpt-5-mini-tuned.",
    },
    "claude-sonnet-bedrock": {
        "label": "claude-sonnet-bedrock",
        "provider": "bedrock",
        "model": "global.anthropic.claude-sonnet-4-6",
        "effort": "medium",
        "seed": None,
        "tag": "sonnetbedrock",
        "description": "Claude Sonnet via native AWS Bedrock; "
                       "output_config effort=medium (tuned parity).",
    },
    "gpt-6-luna-bedrock": {
        "label": "gpt-6-luna-bedrock",
        "provider": "bedrock_converse",
        "model": "global.openai.gpt-6-luna",
        "max_output_tokens": 32768,
        "seed": None,
        "tag": "gpt6lunabedrock",
        "description": "OpenAI GPT-6 Luna through the native Bedrock "
                       "Converse API (global inference profile), default "
                       "reasoning; reasoning tokens count against the cap.",
    },
    "gemma-3-27b-bedrock": {
        "label": "gemma-3-27b-bedrock",
        "provider": "bedrock_converse",
        "model": "google.gemma-3-27b-it",
        "temperature": 0,
        "seed": None,
        "tag": "gemma327bbedrock",
        "description": "Google Gemma 3 27B IT through the native AWS "
                       "Bedrock Converse API, temperature=0.",
    },
    "gemma-3-27b-bedrock-grounded": {
        "label": "gemma-3-27b-bedrock-grounded",
        "provider": "bedrock_converse",
        "model": "google.gemma-3-27b-it",
        "temperature": 0,
        "seed": None,
        "prompt_profile": "evidence-only-v1",
        "system_prompt_suffix": _GEMMA_EVIDENCE_GUARDRAIL,
        "tag": "gemma327bgrounded",
        "description": "Google Gemma 3 27B IT through native AWS Bedrock "
                       "Converse with the evidence-only-v1 anti-hallucination "
                       "system addendum and temperature=0.",
    },
    "gemma-3-27b-bedrock-noexample": {
        "label": "gemma-3-27b-bedrock-noexample",
        "provider": "bedrock_converse",
        "model": "google.gemma-3-27b-it",
        "temperature": 0,
        "seed": None,
        "prompt_variant": "no_example",
        "tag": "gemma327bnoex",
        "description": "Gemma 3 27B IT, temperature=0, v4 prompts with the "
                       "sample-answer numbers replaced by placeholders.",
    },
    "gemma-3-27b-bedrock-noexample-rules": {
        "label": "gemma-3-27b-bedrock-noexample-rules",
        "provider": "bedrock_converse",
        "model": "google.gemma-3-27b-it",
        "temperature": 0,
        "seed": None,
        "prompt_variant": "no_example",
        "prompt_profile": "grounding-rules-v1",
        "system_prompt_suffix": GROUNDING_RULES,
        "tag": "gemma327bnoexrules",
        "description": "Gemma 3 27B IT, temperature=0, no-example v4 prompts "
                       "+ the GROUNDING_RULES anti-hallucination addendum.",
    },
}


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


def make_client(config: dict, aws_region: str | None = None,
                aws_profile: str | None = None):
    """Build the provider client for a config.

    OpenAI: OPENAI_API_KEY from the environment (.env loaded by the runner).
    Bedrock: AnthropicBedrock; region from the aws_region arg, else
    AWS_REGION, else us-east-1. Authentication: an explicit aws_profile arg
    wins; otherwise AWS_BEDROCK_API_KEY (AWS_BEDROCK_API is accepted as an
    alias), then the AWS_PROFILE env / normal credential chain.
    """
    if config["provider"] == "openai":
        from openai import OpenAI
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    if config["provider"] == "bedrock":
        region = aws_region or os.getenv("AWS_REGION") or "us-east-1"
        profile = aws_profile or os.getenv("AWS_PROFILE")
        # An explicit aws_profile (the runner's --aws-profile) beats the
        # env API key, so a stale key in .env cannot shadow a fresh SSO login.
        api_key = None if aws_profile else (os.getenv("AWS_BEDROCK_API_KEY")
                                            or os.getenv("AWS_BEDROCK_API"))
        from anthropic import AnthropicBedrock
        return AnthropicBedrock(
            aws_region=region,
            aws_profile=None if api_key else profile,
            api_key=api_key,
        )

    if config["provider"] == "bedrock_converse":
        region = aws_region or os.getenv("AWS_REGION") or "us-east-1"
        profile = aws_profile or os.getenv("AWS_PROFILE")
        # An explicit aws_profile (the runner's --aws-profile) beats the
        # env API key, so a stale key in .env cannot shadow a fresh SSO login.
        api_key = None if aws_profile else (os.getenv("AWS_BEDROCK_API_KEY")
                                            or os.getenv("AWS_BEDROCK_API"))
        import boto3
        from botocore.config import Config
        runtime_config = Config(
            connect_timeout=10,
            read_timeout=600,
            max_pool_connections=100,
            retries={"max_attempts": 5, "mode": "adaptive"},
        )
        if api_key:
            # Botocore's Bedrock bearer-token resolver reads this canonical
            # environment variable. Keep the project-specific .env alias out
            # of command lines and logs.
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = api_key
            return boto3.client("bedrock-runtime", region_name=region,
                                config=runtime_config)
        if profile:
            return boto3.Session(profile_name=profile).client(
                "bedrock-runtime", region_name=region, config=runtime_config
            )
        return boto3.client("bedrock-runtime", region_name=region,
                            config=runtime_config)

    raise ValueError(f"Unknown provider: {config['provider']}")


# ---------------------------------------------------------------------------
# Shared parsing helpers (same behavior as v2/v3 runners)
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def _strip_fences(text: str) -> str:
    return _JSON_FENCE_RE.sub("", text.strip()).strip()


_STRING_END_CHARS = frozenset(",:}]")


def _escape_stray_quotes(text: str) -> str:
    """Escape unescaped double quotes that appear INSIDE JSON string values.

    Gemma 3 copies quoted phrases out of the note using CSV-style doubling
    (``""benign""`` instead of ``\\"benign\\"``), which is invalid JSON and
    broke ~10% of its calls. A quote inside a string is treated as the real
    terminator only when the next non-space character is one that can follow a
    string value; otherwise it is escaped and the string continues.
    """
    out: list[str] = []
    in_string = False
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if not in_string:
            out.append(ch)
            if ch == '"':
                in_string = True
            i += 1
            continue
        if ch == "\\":                      # keep existing escapes intact
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == '"':
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j >= n or text[j] in _STRING_END_CHARS:
                out.append(ch)              # genuine end of the string
                in_string = False
            else:
                out.append('\\"')           # stray quote inside the value
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _escape_stray_quotes_strict(text: str) -> str:
    """Last-resort variant of _escape_stray_quotes that knows keys from values.

    The first pass ends a string at any quote followed by one of ``,:}]``, so
    a doubled quote before a colon (``"Repetition ""no ifs..."": 1/1"``) or a
    comma (``"\\"street\\"", dominoes"``) still cuts a value short. Here a quote
    ends a KEY only before ``:``, and ends a VALUE only before ``}`` / ``]`` or
    before a ``,`` that is itself followed by the start of the next JSON token.
    """
    out: list[str] = []
    stack: list[str] = []
    in_string = is_key = False
    i, n = 0, len(text)

    def skip_space(j: int) -> int:
        while j < n and text[j] in " \t\r\n":
            j += 1
        return j

    while i < n:
        ch = text[i]
        if not in_string:
            if ch in "{[":
                stack.append(ch)
            elif ch in "}]" and stack:
                stack.pop()
            elif ch == '"':
                prev = next((c for c in reversed(out) if c not in " \t\r\n"), "")
                is_key = bool(stack) and stack[-1] == "{" and prev in "{,"
                in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "\\":
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == '"':
            j = skip_space(i + 1)
            nxt = text[j] if j < n else ""
            if is_key:
                end = nxt == ":"
            elif nxt in ("}", "]", ""):
                end = True
            elif nxt == ",":
                k = skip_space(j + 1)
                end = k < n and text[k] in '"{[-0123456789tfn'
            else:
                end = False
            out.append(ch if end else '\\"')
            in_string = not end
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_json(raw: str):
    """Parse model output into JSON. Falls back to the outermost {...} slice
    (Bedrock has no json_object mode, so prose can leak around the object),
    then to repairing unescaped quotes inside string values."""
    cleaned = _strip_fences(raw)
    try:
        return json.loads(cleaned), None
    except json.JSONDecodeError as exc:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        candidates = [cleaned]
        if start != -1 and end > start:
            candidates.append(cleaned[start : end + 1])
        for candidate in candidates[1:] + [_escape_stray_quotes(c) for c in candidates]:
            try:
                return json.loads(candidate), None
            except json.JSONDecodeError:
                continue
        # Raw newlines can end up inside a repaired value, hence strict=False.
        for candidate in [_escape_stray_quotes_strict(c) for c in candidates]:
            try:
                return json.loads(candidate, strict=False), None
            except json.JSONDecodeError:
                continue
        return None, f"JSON parse error: {exc}"


def _extract_output_text(response) -> str:
    if hasattr(response, "output_text") and response.output_text:
        return response.output_text
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for part in getattr(item, "content", []) or []:
            text = getattr(part, "text", None)
            if text:
                chunks.append(text)
    return "".join(chunks)


def _extract_openai_usage(response) -> dict:
    usage = getattr(response, "usage", None)
    if not usage:
        return {"input": 0, "output": 0, "total": 0}
    return {
        "input": getattr(usage, "input_tokens", 0) or 0,
        "output": getattr(usage, "output_tokens", 0) or 0,
        "total": getattr(usage, "total_tokens", 0) or 0,
    }


# ---------------------------------------------------------------------------
# Provider calls
# ---------------------------------------------------------------------------


def _call_openai(client, config, system_prompt, user_content, max_output_tokens):
    text_cfg: dict = {"format": {"type": "json_object"}}
    if config.get("verbosity") is not None:
        text_cfg["verbosity"] = config["verbosity"]
    kwargs: dict = {
        "model": config["model"],
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "text": text_cfg,
        "max_output_tokens": max_output_tokens,
    }
    if config.get("reasoning") is not None:
        kwargs["reasoning"] = {"effort": config["reasoning"]}
    if config.get("seed") is not None:
        # Responses API rejects `seed` for gpt-5 reasoning models; send it as
        # prompt_cache_key instead (same intent).
        kwargs["prompt_cache_key"] = f"seed-{config['seed']}"
    try:
        response = client.responses.create(**kwargs)
    except Exception as exc:
        return {"success": False, "data": None,
                "tokens": {"input": 0, "output": 0, "total": 0},
                "error": f"API error: {exc}"}
    raw = _extract_output_text(response)
    tokens = _extract_openai_usage(response)
    if getattr(response, "status", None) == "incomplete":
        det = getattr(response, "incomplete_details", None)
        return {"success": False, "data": None, "tokens": tokens,
                "error": f"incomplete (reason={getattr(det, 'reason', None)})",
                "raw_response": raw[:5000]}
    data, err = _parse_json(raw)
    if err:
        return {"success": False, "data": None, "tokens": tokens,
                "error": err, "raw_response": raw[:5000]}
    return {"success": True, "data": data, "tokens": tokens, "error": None}


def _call_bedrock(client, config, system_prompt, user_content, max_output_tokens):
    kwargs: dict = {
        "model": config["model"],
        "max_tokens": max_output_tokens,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_content}],
    }
    if config.get("effort") is not None:
        kwargs["output_config"] = {"effort": config["effort"]}
    try:
        response = client.messages.create(**kwargs)
    except Exception as exc:
        return {"success": False, "data": None,
                "tokens": {"input": 0, "output": 0, "total": 0},
                "error": f"API error: {exc}"}

    usage = getattr(response, "usage", None)
    inp = getattr(usage, "input_tokens", 0) or 0
    out = getattr(usage, "output_tokens", 0) or 0
    tokens = {"input": inp, "output": out, "total": inp + out}

    raw = "".join(
        getattr(block, "text", "") or ""
        for block in getattr(response, "content", []) or []
        if getattr(block, "type", None) == "text"
    )
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "max_tokens":
        return {"success": False, "data": None, "tokens": tokens,
                "error": "incomplete (stop_reason=max_tokens)",
                "raw_response": raw[:5000]}
    if stop_reason == "refusal":
        return {"success": False, "data": None, "tokens": tokens,
                "error": "model refusal (stop_reason=refusal)",
                "raw_response": raw[:5000]}
    data, err = _parse_json(raw)
    if err:
        return {"success": False, "data": None, "tokens": tokens,
                "error": err, "raw_response": raw[:5000]}
    return {"success": True, "data": data, "tokens": tokens, "error": None}


def _call_bedrock_converse(client, config, system_prompt, user_content,
                           max_output_tokens):
    inference_config = {"maxTokens": max_output_tokens}
    if config.get("temperature") is not None:
        inference_config["temperature"] = config["temperature"]
    try:
        response = client.converse(
            modelId=config["model"],
            system=[{"text": system_prompt}],
            messages=[{
                "role": "user",
                "content": [{"text": user_content}],
            }],
            inferenceConfig=inference_config,
        )
    except Exception as exc:
        return {"success": False, "data": None,
                "tokens": {"input": 0, "output": 0, "total": 0},
                "error": f"API error: {exc}"}

    usage = response.get("usage") or {}
    inp = usage.get("inputTokens", 0) or 0
    out = usage.get("outputTokens", 0) or 0
    total = usage.get("totalTokens", inp + out) or (inp + out)
    tokens = {"input": inp, "output": out, "total": total,
              "cache_read": usage.get("cacheReadInputTokens", 0) or 0,
              "cache_write": usage.get("cacheWriteInputTokens", 0) or 0}
    content = (((response.get("output") or {}).get("message") or {})
               .get("content") or [])
    raw = "".join(block.get("text", "") for block in content
                  if isinstance(block, dict))
    stop_reason = response.get("stopReason")
    if stop_reason == "max_tokens":
        return {"success": False, "data": None, "tokens": tokens,
                "error": "incomplete (stop_reason=max_tokens)",
                "raw_response": raw[:5000]}
    if stop_reason not in (None, "end_turn", "stop_sequence"):
        return {"success": False, "data": None, "tokens": tokens,
                "error": f"Bedrock stop_reason={stop_reason}",
                "raw_response": raw[:5000]}
    if not raw.strip():
        # Seen intermittently on Bedrock under concurrency (text block empty
        # or absent, zero usage); a plain retry succeeds.
        return {"success": False, "data": None, "tokens": tokens,
                "error": f"empty response (stop_reason={stop_reason}, "
                         f"blocks={[next(iter(b)) for b in content if isinstance(b, dict)]})",
                "raw_response": ""}
    data, err = _parse_json(raw)
    if err:
        return {"success": False, "data": None, "tokens": tokens,
                "error": err, "raw_response": raw[:5000]}
    return {"success": True, "data": data, "tokens": tokens, "error": None}


# Per-provider output caps. OpenAI Responses counts reasoning tokens against
# max_output_tokens — gpt-5.4-mini at effort=medium blew through 16384 on
# reviewer calls in smoke testing, so OpenAI gets 32768. Bedrock stays at
# 16384 (visible text only; also under the SDK's non-streaming guard).
_MAX_OUTPUT_TOKENS = {
    "openai": 32768,
    "bedrock": 16384,
    "bedrock_converse": 8192,
}

# Errors worth one same-parameters retry: malformed JSON (stochastic — seen
# ~1/10 on Bedrock, which has no json_object mode) and truncation.
_RETRYABLE = ("JSON parse error", "incomplete", "empty response")


def call_model(client, config, system_prompt, user_content,
               max_output_tokens: int | None = None) -> dict:
    """One model call; provider chosen by config. Returns the v3 result shape.
    Retries once on malformed-JSON / truncated output."""
    cap = (max_output_tokens or config.get("max_output_tokens")
           or _MAX_OUTPUT_TOKENS[config["provider"]])
    if config.get("system_prompt_suffix"):
        system_prompt = (
            f"{system_prompt.rstrip()}\n\n"
            f"{config['system_prompt_suffix'].strip()}"
        )
    if config["provider"] == "openai":
        fn = _call_openai
    elif config["provider"] == "bedrock":
        fn = _call_bedrock
    elif config["provider"] == "bedrock_converse":
        fn = _call_bedrock_converse
    else:
        raise ValueError(f"Unknown provider: {config['provider']}")
    result = fn(client, config, system_prompt, user_content, cap)
    first_error = result["error"]
    attempts = 0
    # One retry for malformed/truncated output; up to three (with backoff)
    # for empty responses, which are transient.
    max_retries = 3 if "empty response" in (first_error or "") else 1
    while (not result["success"] and attempts < max_retries and any(
            m in (result["error"] or "") for m in _RETRYABLE)):
        attempts += 1
        if "empty response" in (result["error"] or ""):
            time.sleep(2 * attempts)
        prev_tokens = result["tokens"]
        result = fn(client, config, system_prompt, user_content, cap)
        result["tokens"] = {k: prev_tokens.get(k, 0) + result["tokens"].get(k, 0)
                            for k in ("input", "output", "total")}
        if not result["success"] and attempts >= max_retries:
            result["error"] = f"{result['error']} (after retry; first: {first_error})"
    return result
