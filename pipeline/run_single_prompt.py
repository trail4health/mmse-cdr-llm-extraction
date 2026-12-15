"""
Single-prompt comparison arm: one short instruction, no calculator, no
reviewer.

Providers
---------
Default (--model) uses the OpenAI Responses API with a Pydantic schema
(structured output). --config routes through llm_clients.py so the same
prompt runs on Amazon Bedrock models:

    python pipeline/run_single_prompt.py                       # GPT-5 mini
    python pipeline/run_single_prompt.py --config claude-sonnet-bedrock
    python pipeline/run_single_prompt.py --config gemma-3-27b-bedrock

Bedrock has no structured-output mode, so there the response schema is
appended to the prompt instead (metadata.schema_mode records which). The
prompt text is otherwise identical.

Free-text score labels in the output are mapped onto the pipeline's fields
by analysis/evaluate.py (adapt_note).
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(Path(__file__).parent))


BASELINE_PROMPT = (
    "Extract all MMSE, Columbia mMMS, and CDR score information from this "
    "clinical note, including the test, score or domain, value, maximum "
    "possible value, whether it is current or historical, and supporting text."
)

# Only for providers without structured output (Bedrock). Describes the same
# shape the Pydantic model enforces on the OpenAI path.
SCHEMA_INSTRUCTION = (
    "\n\nReturn only a JSON object with a single key \"scores\", whose value "
    "is a list of objects with exactly these keys: test_name (string), "
    "score_type (string), score_value (number or null), score_max (number or "
    "null), is_current (true, false, or null), evidence (string)."
)


class Score(BaseModel):
    test_name: str
    score_type: str
    score_value: float | None
    score_max: float | None
    is_current: bool | None
    evidence: str


class BaselineExtraction(BaseModel):
    scores: list[Score]


def extract_note(client: OpenAI, model: str, note_text: str) -> tuple[dict, dict]:
    response = client.responses.parse(
        model=model,
        store=False,
        input=[
            {"role": "system", "content": BASELINE_PROMPT},
            {"role": "user", "content": note_text},
        ],
        text_format=BaselineExtraction,
    )
    if response.output_parsed is None:
        raise RuntimeError("Model returned no parsed output")

    usage = response.usage
    tokens = {
        "input": getattr(usage, "input_tokens", 0),
        "output": getattr(usage, "output_tokens", 0),
        "total": getattr(usage, "total_tokens", 0),
    }
    return response.output_parsed.model_dump(), tokens


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _normalize(data) -> dict:
    """Coerce a provider's parsed JSON into the BaselineExtraction shape."""
    if isinstance(data, list):
        raw = data
    elif isinstance(data, dict):
        raw = data.get("scores")
        if not isinstance(raw, list):
            raw = next((v for v in data.values() if isinstance(v, list)), [])
    else:
        raw = []

    scores = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        is_current = item.get("is_current")
        scores.append({
            "test_name": str(item.get("test_name") or ""),
            "score_type": str(item.get("score_type") or ""),
            "score_value": _number(item.get("score_value")),
            "score_max": _number(item.get("score_max")),
            "is_current": is_current if isinstance(is_current, bool) else None,
            "evidence": str(item.get("evidence") or ""),
        })
    return {"scores": scores}


def extract_note_via_config(client, config: dict, note_text: str) -> tuple[dict, dict]:
    """Same minimal prompt through the provider layer (llm_clients.py)."""
    from llm_clients import call_model

    result = call_model(client, config, BASELINE_PROMPT + SCHEMA_INSTRUCTION,
                        note_text)
    if not result["success"]:
        raise RuntimeError(result["error"])
    return _normalize(result["data"]), result["tokens"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(REPO / "examples" / "synthetic_notes.json"),
    )
    parser.add_argument("--model", default="gpt-5-mini",
                        help="OpenAI model; ignored when --config is given")
    parser.add_argument("--config", default=None,
                        help="llm_clients config name (e.g. "
                             "claude-sonnet-bedrock, gemma-3-27b-bedrock)")
    parser.add_argument("--aws-region", default=None)
    parser.add_argument("--aws-profile", default=None)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    load_dotenv(override=True)

    if args.config:
        from llm_clients import CONFIGS, make_client

        if args.config not in CONFIGS:
            raise SystemExit(
                f"Unknown config {args.config!r}. Available: "
                + ", ".join(sorted(CONFIGS))
            )
        config = CONFIGS[args.config]
        client = make_client(config, aws_region=args.aws_region,
                             aws_profile=args.aws_profile)
        model_label = config["model"]
        provider = config["provider"]
        schema_mode = ("structured_output" if provider == "openai"
                       else "prompt_described")
        tag = config.get("tag") or args.config

        def run_one(note_text):
            return extract_note_via_config(client, config, note_text)
    else:
        config = None
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        model_label = args.model
        provider = "openai"
        schema_mode = "structured_output"
        tag = None

        def run_one(note_text):
            return extract_note(client, args.model, note_text)

    input_path = Path(args.input).resolve()

    source = json.loads(input_path.read_text(encoding="utf-8"))
    notes = source["results"]
    if args.limit is not None:
        notes = notes[: args.limit]

    print(f"Model: {model_label} ({provider}, schema={schema_mode})")

    results = [None] * len(notes)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, note["note_text"]): index
            for index, note in enumerate(notes)
        }
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Baseline extraction"
        ):
            index = futures[future]
            note = notes[index]
            try:
                extraction, tokens = future.result()
                error = None
            except Exception as exc:
                extraction = {"scores": []}
                tokens = {"input": 0, "output": 0, "total": 0}
                error = str(exc)

            results[index] = {
                "note_id": note["note_id"],
                "person_id": note.get("person_id"),
                "contact_date": note.get("contact_date"),
                "pat_enc_csn_id": note.get("pat_enc_csn_id"),
                "extraction": extraction,
                "tokens": tokens,
                "error": error,
            }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = (f"single_prompt_{tag}_{timestamp}.json"
            if tag else f"single_prompt_{timestamp}.json")
    output_path = (Path(args.output) if args.output else REPO / "results" / stem).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    successful = sum(result["error"] is None for result in results)
    notes_with_score_records = sum(
        bool(result["extraction"]["scores"]) for result in results
    )
    notes_with_scores = sum(
        any(score["score_value"] is not None for score in result["extraction"]["scores"])
        for result in results
    )
    total_scores = sum(len(result["extraction"]["scores"]) for result in results)
    total_nonnull_scores = sum(
        score["score_value"] is not None
        for result in results
        for score in result["extraction"]["scores"]
    )
    total_tokens = sum(result["tokens"]["total"] for result in results)
    output = {
        "metadata": {
            "timestamp": timestamp,
            "description": "Minimal-prompt baseline MMSE/Columbia mMMS/CDR extraction",
            "source_file": input_path.name,
            "model": model_label,
            "config": args.config,
            "provider": provider,
            "schema_mode": schema_mode,
            "prompt": BASELINE_PROMPT,
            "total_notes": len(notes),
            "successful_extractions": successful,
            "notes_with_score_records": notes_with_score_records,
            "notes_with_scores": notes_with_scores,
            "total_scores": total_scores,
            "total_nonnull_scores": total_nonnull_scores,
            "total_tokens": total_tokens,
        },
        "results": results,
    }
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(f"Saved: {output_path}")
    print(f"Successful: {successful}/{len(notes)}")
    print(f"Notes with scores: {notes_with_scores}/{len(notes)}")
    print(f"Non-null scores extracted: {total_nonnull_scores} ({total_scores} records)")
    print(f"Tokens: {total_tokens:,}")


if __name__ == "__main__":
    main()
