"""
Three-stage MMSE / Columbia mMMS / CDR extraction pipeline.

For each note:

    Stage 1  LLM extractor   leaf sub-items only (e.g. orientation-time,
                             naming, each CDR box) plus any totals the note
                             documents. No arithmetic.
    Stage 2  LLM reviewer    applies the clinic's documentation conventions
                             and corrects, adds or removes Stage 1 leaves.
    Stage 3  Calculator      compute_totals.py, deterministic Python, no LLM:
                             sums leaves into domain and total scores, applies
                             the Folstein attention rule and the CDR global
                             algorithm (Morris 1993), reconciles against
                             documented totals, and withholds out-of-range
                             values.

Each output record holds two sets of rows:
    extraction.initial_cognitive_scores   Stage 1 + calculator (no reviewer)
    extraction.cognitive_scores           Stage 1 + reviewer + calculator
plus the raw Stage 1 / Stage 2 / calculator payloads under `pipeline`.

The same model runs both LLM stages; pick it with --config (see
llm_clients.py). Configs used in the paper:
    gpt-5-mini-tuned                OpenAI, reasoning=medium, verbosity=low
    claude-sonnet-bedrock           Amazon Bedrock, Claude Sonnet 4.6
    gemma-3-27b-bedrock-noexample   Amazon Bedrock, Gemma 3 27B IT

Usage
-----
    python pipeline/run_pipeline.py --config gpt-5-mini-tuned
    python pipeline/run_pipeline.py --config gpt-5-mini-tuned \
        --input my_notes.json --output results/my_run.json --workers 4
    python pipeline/run_pipeline.py --config claude-sonnet-bedrock \
        --aws-profile <your-profile> --workers 2

Input: {"results": [{"note_id": ..., "note_text": ...}, ...]}; see
examples/synthetic_notes.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
REPO = Path(__file__).resolve().parent.parent

from compute_totals import compute_all, finalize_rows
from llm_clients import CONFIGS, call_model, make_client
from prompts import PROMPT_VARIANTS

load_dotenv(override=True)


# ---------------------------------------------------------------------------
# Reviewer plumbing (unchanged from v3)
# ---------------------------------------------------------------------------

_LEAF_FIELDS = (
    "test_name", "leaf_score_type", "score_value", "score_max",
    "is_current", "visit_time", "local_context", "confidence",
)


def _build_reviewer_message(note_text: str, call1_data: dict) -> str:
    leaves_json = json.dumps(call1_data.get("leaf_scores", []), indent=2)
    totals_json = json.dumps(call1_data.get("documented_totals", {}), indent=2)
    rule = "═══════════════════════════════════════════════════════════════"
    return (
        f"{rule}\nORIGINAL CLINICAL NOTE\n{rule}\n{note_text}\n\n"
        f"{rule}\nFIRST-PASS LEAF EXTRACTIONS\n{rule}\n{leaves_json}\n\n"
        f"{rule}\nDOCUMENTED TOTALS (from first pass)\n{rule}\n{totals_json}\n\n"
        "Review every leaf and return ONLY the JSON per your system prompt."
    )


def _reviewed_to_leaf_scores(reviewed_leaves: list[dict]) -> list[dict]:
    """Map the reviewer's corrected leaves into the calculator's leaf_scores
    shape. 'removed' leaves are kept for audit but EXCLUDED from the sum."""
    out = []
    for leaf in reviewed_leaves or []:
        if not isinstance(leaf, dict):
            continue
        if leaf.get("review_action") == "removed":
            continue
        if not leaf.get("leaf_score_type") or not leaf.get("test_name"):
            continue
        out.append({k: leaf.get(k) for k in _LEAF_FIELDS})
    return out


def _merge_documented_totals(call1_totals: dict, reviewer_totals) -> dict:
    """Reviewer totals override Call 1 key by key. The reviewer prompt asks it
    to keep the first pass's keys, so an OMITTED key keeps the Call-1 value
    (Gemma often echoes only the template's two keys, which would otherwise
    silently drop e.g. the Columbia total); an explicit null still clears it."""
    if not isinstance(reviewer_totals, dict):
        return call1_totals
    return {**call1_totals, **reviewer_totals}


def _review_action_counts(reviewed_leaves: list[dict]) -> dict:
    counts = {"unchanged": 0, "corrected": 0, "added": 0, "removed": 0}
    for leaf in reviewed_leaves or []:
        a = (leaf or {}).get("review_action")
        if a in counts:
            counts[a] += 1
    return counts


# ---------------------------------------------------------------------------
# Per-note pipeline
# ---------------------------------------------------------------------------


def _empty_result(src, note_text, config, stage_error, call1=None, call2=None):
    return {
        "note_id": src.get("note_id"),
        "person_id": src.get("person_id"),
        "arm": src.get("arm"),
        "cohort": src.get("cohort"),
        "contact_date": src.get("contact_date"),
        "pat_enc_csn_id": src.get("pat_enc_csn_id"),
        "note_text": note_text,
        "note_length": len(note_text or ""),
        "extraction": {
            "success": False, "cognitive_scores": [],
            "summary_reasoning": None, "error": stage_error,
            "tokens": (call1 or {}).get("tokens", {"input": 0, "output": 0, "total": 0}),
        },
        "pipeline": {
            "version": "v4", "config": config["label"],
            "provider": config["provider"], "model": config["model"],
            "call1": call1, "review": call2, "calculator": None,
        },
    }


def process_one_note(client, src, config, system_suffix: str = "") -> dict:
    """system_suffix is appended to both system prompts — used for per-model
    prompt experiments; empty = stock prompts."""
    note_text = src.get("note_text") or ""
    if not note_text:
        return _empty_result(src, note_text, config, "empty note_text")
    drafter_prompt, reviewer_prompt = PROMPT_VARIANTS[config.get("prompt_variant", "stock")]

    # ── Call 1 — replicable drafter (no clinic conventions) ──────────────
    c1 = call_model(client, config, drafter_prompt + system_suffix,
                    note_text)
    if not c1["success"]:
        return _empty_result(src, note_text, config,
                             f"call1 failed: {c1['error']}", call1=c1)

    call1_data = c1["data"] or {}
    if not isinstance(call1_data.get("leaf_scores"), list):
        call1_data["leaf_scores"] = []
    if not isinstance(call1_data.get("documented_totals"), dict):
        call1_data["documented_totals"] = {}

    # ── Initial rows: calculator on the RAW drafter leaves (no reviewer) ──
    # Kept for error analysis — what the score would have been BEFORE the
    # reviewer applied the clinic conventions.
    initial_calc = compute_all({
        "leaf_scores": call1_data["leaf_scores"],
        "documented_totals": call1_data["documented_totals"],
    }, digit_span_from_lengths=True, partial_overall=True, columbia_requires_total=True)
    initial_rows = finalize_rows(initial_calc, note_text)

    # ── Call 2 — reviewer (owns the clinic conventions) ──────────────────
    c2 = call_model(client, config, reviewer_prompt + system_suffix,
                    _build_reviewer_message(note_text, call1_data))

    review_summary = None
    extraction_error = None
    if c2["success"]:
        c2_data = c2["data"] or {}
        reviewed_leaves = c2_data.get("reviewed_leaves")
        if not isinstance(reviewed_leaves, list):
            reviewed_leaves = []
        documented = _merge_documented_totals(call1_data["documented_totals"],
                                              c2_data.get("documented_totals"))
        review_summary = c2_data.get("review_summary")
    else:
        # Reviewer failed → fall back to the raw Call-1 leaves so the note
        # still produces results (no convention corrections applied).
        extraction_error = f"reviewer failed (using raw leaves): {c2['error']}"
        reviewed_leaves = [
            {**l, "review_action": "unchanged", "original_value": l.get("score_value")}
            for l in call1_data["leaf_scores"]
        ]
        documented = call1_data["documented_totals"]

    # ── Python calculator on the REVIEWED leaves + reconciliation ────────
    calc_payload = {
        "leaf_scores": _reviewed_to_leaf_scores(reviewed_leaves),
        "documented_totals": documented,
    }
    calculator = compute_all(calc_payload, digit_span_from_lengths=True,
                             partial_overall=True, columbia_requires_total=True)
    final_rows = finalize_rows(calculator, note_text)

    total_tokens = c1["tokens"]["total"] + c2["tokens"]["total"]
    return {
        "note_id": src.get("note_id"),
        "person_id": src.get("person_id"),
        "arm": src.get("arm"),
        "cohort": src.get("cohort"),
        "contact_date": src.get("contact_date"),
        "pat_enc_csn_id": src.get("pat_enc_csn_id"),
        "note_text": note_text,
        "note_length": len(note_text),
        "extraction": {
            "success": True,
            "cognitive_scores": final_rows,
            "initial_cognitive_scores": initial_rows,
            "summary_reasoning": review_summary,
            "error": extraction_error,
            "tokens": {
                "input": c1["tokens"]["input"] + c2["tokens"]["input"],
                "output": c1["tokens"]["output"] + c2["tokens"]["output"],
                "total": total_tokens,
            },
        },
        "pipeline": {
            "version": "v4",
            "config": config["label"],
            "provider": config["provider"],
            "model": config["model"],
            "call1": c1,
            "review": c2,
            "reviewed_leaves": reviewed_leaves,
            "review_action_counts": _review_action_counts(reviewed_leaves),
            "calculator": calculator,
        },
    }


# ---------------------------------------------------------------------------
# Batch driver
# ---------------------------------------------------------------------------


_CHECKPOINT_VERSION = 1


def _input_fingerprint(source_results) -> str:
    """Return a stable digest of the selected notes and their identifiers."""
    digest = hashlib.sha256()
    for index, note in enumerate(source_results):
        payload = {
            "index": index,
            "note_id": note.get("note_id"),
            "person_id": note.get("person_id"),
            "arm": note.get("arm"),
            "cohort": note.get("cohort"),
            "contact_date": note.get("contact_date"),
            "pat_enc_csn_id": note.get("pat_enc_csn_id"),
            "note_text": note.get("note_text") or "",
        }
        digest.update(
            json.dumps(payload, sort_keys=True, separators=(",", ":"),
                       default=str).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _checkpoint_manifest(config, source_results, source_file,
                         input_fingerprint) -> dict:
    return {
        "type": "manifest",
        "checkpoint_version": _CHECKPOINT_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": config["label"],
        "provider": config["provider"],
        "model": config["model"],
        "source_file": str(source_file),
        "total_notes": len(source_results),
        "input_fingerprint": input_fingerprint,
    }


def _checkpoint_expected(config, source_results, input_fingerprint) -> dict:
    return {
        "checkpoint_version": _CHECKPOINT_VERSION,
        "config": config["label"],
        "provider": config["provider"],
        "model": config["model"],
        "total_notes": len(source_results),
        "input_fingerprint": input_fingerprint,
    }


def _initialize_checkpoint(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(
            f"Checkpoint already exists: {path}\n"
            "Use --resume to continue it or choose a different --output."
        )
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, separators=(",", ":"), default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _load_checkpoint(path: Path, expected: dict) -> tuple[list, dict]:
    """Load append-only JSONL, keeping the latest result for each index."""
    if not path.exists():
        raise SystemExit(f"Checkpoint not found for --resume: {path}")

    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
        try:
            manifest = json.loads(first)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid checkpoint manifest in {path}: {exc}")
        if manifest.get("type") != "manifest":
            raise SystemExit(f"Checkpoint has no valid manifest: {path}")

        mismatches = [
            f"{key}: checkpoint={manifest.get(key)!r}, current={value!r}"
            for key, value in expected.items()
            if manifest.get(key) != value
        ]
        if mismatches:
            raise SystemExit(
                "Refusing to resume with different input/config:\n  "
                + "\n  ".join(mismatches)
            )

        results = [None] * expected["total_notes"]
        ignored_lines = 0
        for line in fh:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A process kill can tear only the final buffered JSONL line.
                ignored_lines += 1
                continue
            if record.get("type") != "result":
                continue
            index = record.get("index")
            if isinstance(index, int) and 0 <= index < len(results):
                results[index] = record.get("result")

    return results, {"manifest": manifest, "ignored_lines": ignored_lines}


def _append_checkpoint(fh, index: int, result: dict) -> None:
    record = {"type": "result", "index": index, "result": result}
    fh.write(json.dumps(record, separators=(",", ":"), default=str) + "\n")


def _flush_checkpoint(fh) -> None:
    fh.flush()
    os.fsync(fh.fileno())


def _result_summary(results: list) -> dict:
    summary = {
        "completed_notes": 0,
        "successful_extractions": 0,
        "failed_extractions": 0,
        "flagged_notes": 0,
        "flagged_rows": 0,
        "notes_with_mismatch": 0,
        "reviewer_corrected_leaves": 0,
        "reviewer_added_leaves": 0,
        "reviewer_removed_leaves": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    for out in results:
        if not isinstance(out, dict):
            continue
        summary["completed_notes"] += 1
        ext = out.get("extraction") or {}
        if ext.get("success"):
            summary["successful_extractions"] += 1
        else:
            summary["failed_extractions"] += 1
        tokens = ext.get("tokens") or {}
        for key in ("input", "output", "total"):
            summary[f"{key}_tokens"] += tokens.get(key, 0) or 0
        calc = (out.get("pipeline") or {}).get("calculator") or {}
        if (calc.get("summary") or {}).get("mismatch_count", 0):
            summary["notes_with_mismatch"] += 1
        rac = (out.get("pipeline") or {}).get("review_action_counts") or {}
        summary["reviewer_corrected_leaves"] += rac.get("corrected", 0) or 0
        summary["reviewer_added_leaves"] += rac.get("added", 0) or 0
        summary["reviewer_removed_leaves"] += rac.get("removed", 0) or 0
        note_flagged = 0
        for row in ext.get("cognitive_scores") or []:
            if row.get("verifier_status") == "flagged":
                summary["flagged_rows"] += 1
                note_flagged += 1
        if note_flagged:
            summary["flagged_notes"] += 1
    return summary


def _write_final_output(output_path: Path, payload: dict) -> None:
    """Atomically publish the completed result JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(temp_path, output_path)


def run_batch(config, source_results, workers, output_path,
              source_file, input_fingerprint, checkpoint_path,
              checkpoint_every=10, resume=False,
              aws_region=None, aws_profile=None):
    expected = _checkpoint_expected(config, source_results, input_fingerprint)
    if resume:
        results, checkpoint_info = _load_checkpoint(checkpoint_path, expected)
        if checkpoint_info["ignored_lines"]:
            print(f"  checkpoint: ignored {checkpoint_info['ignored_lines']} torn/invalid line(s)")
    else:
        if output_path.exists():
            raise SystemExit(f"Output already exists: {output_path}")
        manifest = _checkpoint_manifest(
            config, source_results, source_file, input_fingerprint
        )
        _initialize_checkpoint(checkpoint_path, manifest)
        results = [None] * len(source_results)

    # Failed records stay in the audit log but are retried on --resume.
    pending = [
        index for index, result in enumerate(results)
        if not isinstance(result, dict)
        or not (result.get("extraction") or {}).get("success")
    ]
    initial_summary = _result_summary(results)

    print("\n" + "=" * 70)
    print("  v4 pipeline: replicable drafter -> REVIEWER -> calculator")
    print("=" * 70)
    print(f"  config:  {config['label']}  provider={config['provider']}  model={config['model']}")
    print(f"  notes:   {len(source_results)} total, {len(pending)} pending, "
          f"{initial_summary['successful_extractions']} resumed")
    print(f"  workers: {workers}")
    print(f"  output:  {output_path}")
    print(f"  checkpoint: {checkpoint_path} (fsync every {checkpoint_every})")
    print("=" * 70)

    if pending:
        client = make_client(config, aws_region=aws_region, aws_profile=aws_profile)
        # Establish Bedrock's TLS connection serially before several worker
        # threads use the shared boto3 client.  On macOS, simultaneous first
        # handshakes can race inside OpenSSL certificate verification and
        # terminate the interpreter with SIGSEGV before any result is saved.
        if config["provider"] == "bedrock_converse" and workers > 1:
            warmup = call_model(
                client,
                config,
                "Return one valid JSON object only.",
                "Return exactly an empty JSON object: {}",
                max_output_tokens=64,
            )
            if not warmup["success"]:
                raise RuntimeError(
                    "Bedrock serial warm-up failed: "
                    f"{warmup.get('error') or 'unknown error'}"
                )
            print("  bedrock: serial TLS/model warm-up succeeded")
        live_successes = initial_summary["successful_extractions"]
        live_failures = initial_summary["failed_extractions"]
        live_tokens = initial_summary["total_tokens"]

        def _work(i: int):
            return i, process_one_note(client, source_results[i], config)

        checkpoint_fh = open(checkpoint_path, "a", encoding="utf-8")
        since_flush = 0
        interrupted = False
        ex = ThreadPoolExecutor(max_workers=workers)
        futures = {ex.submit(_work, i): i for i in pending}
        try:
            pbar = tqdm(as_completed(futures), total=len(pending),
                        desc=f"v4:{config['tag']}", unit="note")
            for fut in pbar:
                try:
                    idx, out = fut.result()
                except Exception as exc:
                    idx = futures[fut]
                    out = _empty_result(source_results[idx], "", config,
                                        f"thread exception: {exc}")
                previous = results[idx] if isinstance(results[idx], dict) else None
                if previous:
                    previous_ext = previous.get("extraction") or {}
                    if previous_ext.get("success"):
                        live_successes -= 1
                    else:
                        live_failures -= 1
                    live_tokens -= (previous_ext.get("tokens") or {}).get("total", 0) or 0
                results[idx] = out
                ext = out.get("extraction") or {}
                if ext.get("success"):
                    live_successes += 1
                else:
                    live_failures += 1
                live_tokens += (ext.get("tokens") or {}).get("total", 0) or 0
                _append_checkpoint(checkpoint_fh, idx, out)
                since_flush += 1
                if since_flush >= checkpoint_every:
                    _flush_checkpoint(checkpoint_fh)
                    since_flush = 0
                pbar.set_postfix(
                    ok=live_successes,
                    failed=live_failures,
                    tokens=f"{live_tokens:,}",
                )
        except KeyboardInterrupt:
            interrupted = True
            for future in futures:
                future.cancel()
            _flush_checkpoint(checkpoint_fh)
            print(f"\nInterrupted. Resume with --resume; checkpoint: {checkpoint_path}")
            raise
        finally:
            _flush_checkpoint(checkpoint_fh)
            checkpoint_fh.close()
            ex.shutdown(wait=not interrupted, cancel_futures=interrupted)

    summary = _result_summary(results)

    metadata = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "pipeline": "v4 (replicable drafter -> reviewer-owns-conventions -> calculator + reconcile)",
        "config": config["label"],
        "provider": config["provider"],
        "model": config["model"],
        "config_knobs": {k: config.get(k) for k in
                         ("reasoning", "verbosity", "effort", "temperature",
                          "seed", "prompt_profile", "prompt_variant") if k in config},
        "prompts_module": "prompts",
        "source_file": str(source_file),
        "input_fingerprint": input_fingerprint,
        "total_notes": len(source_results),
        **summary,
        "checkpoint_file": str(checkpoint_path),
    }
    payload = {"metadata": metadata, "results": results}
    _write_final_output(output_path, payload)

    print(f"\nv4 [{config['label']}] done: "
          f"ok={summary['successful_extractions']}/{len(source_results)}  "
          f"failed={summary['failed_extractions']}  "
          f"flagged_rows={summary['flagged_rows']}  "
          f"mismatch_notes={summary['notes_with_mismatch']}")
    print("  reviewer: "
          f"corrected={summary['reviewer_corrected_leaves']} "
          f"added={summary['reviewer_added_leaves']} "
          f"removed={summary['reviewer_removed_leaves']}")
    print(f"  tokens={summary['total_tokens']:,}\n  output={output_path}")
    return output_path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True,
                   choices=[*CONFIGS.keys(), "all"],
                   help="Model config to run (or 'all' for every config).")
    p.add_argument("--bedrock-model", default=None,
                   help="Override the Bedrock model id "
                        "(default global.anthropic.claude-sonnet-4-6).")
    p.add_argument("--aws-region", default=None,
                   help="AWS region for Bedrock (default AWS_REGION or us-east-1).")
    p.add_argument("--aws-profile", default=None,
                   help="AWS profile for Bedrock when not using "
                        "AWS_BEDROCK_API_KEY.")
    p.add_argument("--input", default=str(REPO / "examples" / "synthetic_notes.json"))
    p.add_argument("--output_dir", default=str(REPO / "results"))
    p.add_argument("--output", default=None,
                   help="Exact output JSON path. Required with --resume.")
    p.add_argument("--num_notes", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint JSONL path (default: <output>.checkpoint.jsonl).")
    p.add_argument("--checkpoint-every", type=int, default=10,
                   help="Flush+fsync after this many completed notes (default: 10).")
    p.add_argument("--resume", action="store_true",
                   help="Resume successful notes from the matching checkpoint.")
    p.add_argument("--tag", default=None,
                   help="Filename tag; defaults to the config's tag.")
    args = p.parse_args()

    if args.checkpoint_every < 1:
        p.error("--checkpoint-every must be at least 1")
    if args.resume and not args.output:
        p.error("--resume requires an explicit --output so the checkpoint path is stable")
    if args.output and args.config == "all":
        p.error("--output may only be used with one explicit --config")
    if args.checkpoint and args.config == "all":
        p.error("--checkpoint may only be used with one explicit --config")

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")
    with open(input_path) as fh:
        batch = json.load(fh)
    source_results = batch.get("results") or []
    if args.num_notes is not None:
        source_results = source_results[: args.num_notes]
    if not source_results:
        raise SystemExit("No notes found in input.")
    input_fingerprint = _input_fingerprint(source_results)

    config_names = list(CONFIGS.keys()) if args.config == "all" else [args.config]
    for name in config_names:
        config = dict(CONFIGS[name])
        if config["provider"].startswith("bedrock") and args.bedrock_model:
            config["model"] = args.bedrock_model
        tag = args.tag if (args.tag and args.config != "all") else config["tag"]
        if args.output:
            output_path = Path(args.output).resolve()
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = Path(args.output_dir).resolve() / (
                f"mmse_cdr_{tag}_{ts}.json"
            )
        if args.checkpoint:
            checkpoint_path = Path(args.checkpoint).resolve()
        else:
            checkpoint_path = output_path.with_name(
                output_path.name + ".checkpoint.jsonl"
            )
        run_batch(config, source_results, args.workers, output_path,
                  source_file=input_path,
                  input_fingerprint=input_fingerprint,
                  checkpoint_path=checkpoint_path,
                  checkpoint_every=args.checkpoint_every,
                  resume=args.resume,
                  aws_region=args.aws_region, aws_profile=args.aws_profile)


if __name__ == "__main__":
    main()
