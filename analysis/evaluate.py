"""
Field-level accuracy, bootstrap confidence intervals and inference cost for
the MMSE / Columbia mMMS / CDR extraction paper (table + figure).

Fields
    25 per note: MMSE total + 6 domains, Columbia mMMS total + 9 domains,
    CDR global, CDR sum of boxes (CDR-SB), and the six CDR boxes (each box
    counted once).

Reference labels
    Two reviewers graded every field of a first-pass extraction as correct
    (1) or incorrect (0) in a workbook with an "Accuracy" sheet (one row per
    note, one column per field, in SCORE_COLUMNS order) and a "Reason" sheet.
    Where a field was graded correct, that extraction's value (including
    "no score") is the reference value. Fields graded incorrect do not record
    the right value and are excluded; blank grades are skipped.

Metrics
    Accuracy   share of labeled fields where the model value equals the
               reference (a "no score" label matched by a blank is correct)
    95% CI     note-level bootstrap, 2,000 resamples of notes (fields within
               a note are not independent)
    Invented   reference has no score, model gave one
    Missed     reference has a score, model gave none
    Wrong      both have a value and they differ
    Cost       tokens recorded in each run file x on-demand list price
               (USD per 1M input / output tokens; reasoning tokens are
               billed as output and included)

Arms (per model)
    Single prompt              pipeline/run_single_prompt.py
    Extractor + calculator     pipeline/run_pipeline.py, initial rows
    + reviewer                 pipeline/run_pipeline.py, final rows

Usage
    python analysis/evaluate.py \\
        --gold data/reference_labels.xlsx \\
        --graded-run data/first_pass_extraction.json \\
        --runs-dir results --out figures

The clinical notes and reference labels are not distributed with this
repository. Edit ARMS to point at your own run files.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

N_BOOT = 2000
SEED = 20261120

PRICES = {  # USD per 1M tokens (input, output), on-demand list prices, 2026-11-20
    "GPT-5 mini": (0.25, 2.00),          # OpenAI API, standard tier
    "Claude Sonnet 4.6": (3.00, 15.00),  # Amazon Bedrock, global endpoint
    "Gemma 3 27B": (0.23, 0.38),         # Amazon Bedrock, US regions
}
MODELS = list(PRICES)
STAGES = ["basic", "guided", "full"]
STAGE_LABEL = {
    "basic": "Single prompt",
    "guided": "Extractor + calculator",
    "full": "Extractor + calculator + reviewer",
}
# (model, stage) -> (run file in --runs-dir, which rows)
#   basic    single-prompt output, mapped onto the 25 fields by adapt_note
#   initial  extraction.initial_cognitive_scores (extractor + calculator)
#   final    extraction.cognitive_scores (extractor + reviewer + calculator)
# Gemma uses the no_example prompt variant (gemma-3-27b-bedrock-noexample).
ARMS = {
    ("GPT-5 mini", "basic"): ("merged_60_mmse_cdr_baseline_simple_20260821_072241.json", "basic"),
    ("GPT-5 mini", "guided"): ("merged_60_mmse_cdr_v4_gpt5minituned_20260708_171956.json", "initial"),
    ("GPT-5 mini", "full"): ("merged_60_mmse_cdr_v4_gpt5minituned_20260708_171956.json", "final"),
    ("Claude Sonnet 4.6", "basic"): ("merged_60_mmse_cdr_baseline_simple_sonnetbedrock_20260908_111802.json", "basic"),
    ("Claude Sonnet 4.6", "guided"): ("mmse_cdr_v4_sonnetbedrock_final.json", "initial"),
    ("Claude Sonnet 4.6", "full"): ("mmse_cdr_v4_sonnetbedrock_final.json", "final"),
    ("Gemma 3 27B", "basic"): ("merged_60_mmse_cdr_baseline_simple_gemma327bbedrock_20260908_124054.json", "basic"),
    ("Gemma 3 27B", "guided"): ("mmse_cdr_v4_gemma327bnoex_20261001_totalsmerged.json", "initial"),
    ("Gemma 3 27B", "full"): ("mmse_cdr_v4_gemma327bnoex_20261001_totalsmerged.json", "final"),
}

# ---------------------------------------------------------------------------
# Fields. The labeling workbook has 31 columns: the six CDR boxes appear
# under both CDR-Global and CDR-SB. Each box is scored once (columns 25-30
# are dropped), giving 25 fields.
# ---------------------------------------------------------------------------
SCORE_COLUMNS: list[tuple[str, str, str]] = [
    # (workbook column label, test_name, score_type)
    ("MMSE-Folstein Overall Score",          "MMSE",          "overall"),
    ("MMSE-Folstein Section 1: Orientation", "MMSE",          "orientation"),
    ("MMSE-Folstein Section 2: Registration","MMSE",          "registration"),
    ("MMSE-Folstein Section 3: Attention",   "MMSE",          "attention_calculation"),
    ("MMSE-Folstein Section 4: Recall",      "MMSE",          "recall"),
    ("MMSE-Folstein Section 5: Language",    "MMSE",          "language"),
    ("MMSE-Folstein Section 6: Construction","MMSE",          "visuoconstruction"),

    ("MMSE-Columbia Overall Score",          "Columbia_MMS",  "overall"),
    ("MMSE-Columbia Section 1: Orientation", "Columbia_MMS",  "orientation"),
    ("MMSE-Columbia Section 2: Registration","Columbia_MMS",  "registration"),
    ("MMSE-Columbia Section 3: Digit Span",  "Columbia_MMS",  "digit_span"),
    ("MMSE-Columbia Section 4: Attention",   "Columbia_MMS",  "attention_calculation"),
    ("MMSE-Columbia Section 5: Recall",      "Columbia_MMS",  "recall"),
    ("MMSE-Columbia Section 6: Knowledge",   "Columbia_MMS",  "presidents"),
    ("MMSE-Columbia Section 7: Naming",      "Columbia_MMS",  "naming"),
    ("MMSE-Columbia Section 8: Language",    "Columbia_MMS",  "language"),
    ("MMSE-Columbia Section 9: Construction","Columbia_MMS",  "construction"),

    ("CDR-Global Overall Score",             "CDR",           "global"),
    ("CDR-Global Section 1: Memory",         "CDR",           "memory"),
    ("CDR-Global Section 2: Orientation",    "CDR",           "orientation"),
    ("CDR-Global Section 3: Judgment",       "CDR",           "judgment_problem_solving"),
    ("CDR-Global Section 4: Community",      "CDR",           "community_affairs"),
    ("CDR-Global Section 5: Home",           "CDR",           "home_hobbies"),
    ("CDR-Global Section 6: Personal Care",  "CDR",           "personal_care"),

    ("CDR-SB Overall Score",                 "CDR",           "sum_of_boxes"),
    ("CDR-SB Section 1: Memory",             "CDR",           "memory"),
    ("CDR-SB Section 2: Orientation",        "CDR",           "orientation"),
    ("CDR-SB Section 3: Judgment",           "CDR",           "judgment_problem_solving"),
    ("CDR-SB Section 4: Community",          "CDR",           "community_affairs"),
    ("CDR-SB Section 5: Home",               "CDR",           "home_hobbies"),
    ("CDR-SB Section 6: Personal Care",      "CDR",           "personal_care"),
]
UNIQUE = [ci for ci in range(len(SCORE_COLUMNS)) if not 25 <= ci <= 30]
INSTRUMENT = {ci: {"MMSE": "MMSE", "Columbia_MMS": "mMMS", "CDR": "CDR"}[SCORE_COLUMNS[ci][1]]
              for ci in UNIQUE}
TOTALS = {0: "MMSE total", 7: "mMMS total", 17: "CDR global", 24: "CDR-SB"}


def _norm(v):
    if v is None:
        return None
    try:
        f = float(v)
        return int(f) if f == int(f) else f
    except (TypeError, ValueError):
        return v


def extract_cognitive_rows(result: dict) -> list[dict]:
    """Pull cognitive_scores out of a result, regardless of nesting."""
    ext = result.get("extraction") or {}
    if not isinstance(ext, dict):
        return []
    if isinstance(ext.get("cognitive_scores"), list):
        return ext["cognitive_scores"]
    data = ext.get("data") or {}
    if isinstance(data, dict) and isinstance(data.get("cognitive_scores"), list):
        return data["cognitive_scores"]
    return []


def _index_rows_by_test_score(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Map (test_name, score_type) -> the FIRST current-visit row matching it."""
    result: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row.get("test_name"), row.get("score_type"))
        if key in result:
            existing = result[key]
            if existing.get("is_current") is False and row.get("is_current") is True:
                result[key] = row
            continue
        result[key] = row
    return result


# ---------------------------------------------------------------------------
# Reference labels
# ---------------------------------------------------------------------------
DATA_ROW_FIRST, DATA_ROW_LAST = 3, 62


def _label_to_index(label: str) -> int:
    """Workbook row label -> position in the graded run file, which lists the
    50 notes with cognitive testing first, then the 10 without."""
    m = re.fullmatch(r"MMSECDRwithout(\d+)", label)
    if m:
        return 50 + int(m.group(1)) - 1
    m = re.fullmatch(r"MMSECDR(\d+)", label)
    if m:
        return int(m.group(1)) - 1
    raise ValueError(f"unrecognized row label: {label!r}")


def load_gold(gold_path: Path, graded_run_path: Path) -> dict:
    """{(note_id, column index): reference value} for fields graded correct."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(gold_path, data_only=True)
    ws_acc = wb["Accuracy"]

    base = json.loads(Path(graded_run_path).read_text())
    md = base.get("metadata", {})
    assert md.get("with_cog") == 50 and md.get("without_cog") == 10, (
        f"graded-run ordering assumption broken: metadata={md}")
    results = base["results"]
    assert len(results) == 60

    hdrs = [ws_acc.cell(row=2, column=c).value for c in range(2, 33)]
    for i, (h, sc) in enumerate(zip(hdrs, SCORE_COLUMNS)):
        assert (h or "").strip() == sc[0].strip(), (
            f"column {i} label mismatch: workbook={h!r} vs SCORE_COLUMNS={sc[0]!r}")

    graded_idx = {str(r["note_id"]): _index_rows_by_test_score(extract_cognitive_rows(r))
                  for r in results}
    gold = {}
    for r in range(DATA_ROW_FIRST, DATA_ROW_LAST + 1):
        label = ws_acc.cell(row=r, column=1).value
        note_id = str(results[_label_to_index(label)]["note_id"])
        for ci, (_, test, stype) in enumerate(SCORE_COLUMNS):
            if ws_acc.cell(row=r, column=2 + ci).value == 1:
                row = graded_idx[note_id].get((test, stype))
                gold[(note_id, ci)] = _norm((row or {}).get("score_value"))
    return gold


# ---------------------------------------------------------------------------
# Single-prompt output -> the pipeline's fields. The single prompt returns
# free-text test / score labels; map each to a (test, score_type) field and
# keep one row per field (non-null, current, matching max, parent label win).
# ---------------------------------------------------------------------------
EXPECTED_MAX = {
    ("MMSE", "overall"): 30, ("MMSE", "orientation"): 10, ("MMSE", "registration"): 3,
    ("MMSE", "attention_calculation"): 5, ("MMSE", "recall"): 3, ("MMSE", "language"): 9,
    ("MMSE", "visuoconstruction"): 1,
    ("Columbia_MMS", "overall"): 57, ("Columbia_MMS", "orientation"): 10,
    ("Columbia_MMS", "registration"): 3, ("Columbia_MMS", "digit_span"): 10,
    ("Columbia_MMS", "attention_calculation"): 7, ("Columbia_MMS", "recall"): 3,
    ("Columbia_MMS", "presidents"): 5, ("Columbia_MMS", "naming"): 10,
    ("Columbia_MMS", "language"): 7, ("Columbia_MMS", "construction"): 2,
    ("CDR", "global"): 3, ("CDR", "sum_of_boxes"): 18, ("CDR", "memory"): 3,
    ("CDR", "orientation"): 3, ("CDR", "judgment_problem_solving"): 3,
    ("CDR", "community_affairs"): 3, ("CDR", "home_hobbies"): 3, ("CDR", "personal_care"): 3,
}


def normalized_text(value) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def canonical_test(score: dict) -> str | None:
    text = normalized_text(score.get("test_name"))
    if any(token in text for token in ("columbia", "mmms", "cmms")):
        return "Columbia_MMS"
    if "cdr" in text or "clinical dementia rating" in text or "clinical disease rating" in text:
        return "CDR"
    if "mmse" in text or "folstein" in text:
        return "MMSE"
    return None


def canonical_type(test: str, score: dict) -> str | None:
    test_text = normalized_text(score.get("test_name"))
    type_text = normalized_text(score.get("score_type"))
    text = f"{test_text} {type_text}"
    score_max = score.get("score_max")

    if test == "CDR":
        if "sum of boxes" in text or "cdr sb" in text:
            return "sum_of_boxes"
        if "global" in text or type_text in {"overall", "total"}:
            return "global"
        if "judgment" in text or "problem solving" in text:
            return "judgment_problem_solving"
        if "community" in text:
            return "community_affairs"
        if "home" in text or "hobbies" in text:
            return "home_hobbies"
        if "personal care" in text:
            return "personal_care"
        if "orientation" in text:
            return "orientation"
        if "memory" in text:
            return "memory"
        return None

    if any(token in type_text for token in ("total", "overall")):
        return "overall"
    if "orientation" in text:
        if (" time" in f" {text}" or " place" in f" {text}") and score_max not in (10, 10.0):
            return None
        return "orientation"
    if "registration" in text or "immediate recall" in text:
        return "registration"
    if test == "Columbia_MMS" and "digit span" in text:
        if "forward" in text or "backward" in text:
            return None
        return "digit_span"
    if "attention" in text or "calculation" in text or "concentration" in text:
        return "attention_calculation"
    if "recall" in text or "short term memory" in text or "delayed memory" in text:
        if any(token in text for token in ("cue", "choice", "recognition", "list")):
            return None
        return "recall"
    if test == "Columbia_MMS" and "president" in text:
        return "presidents"
    if test == "Columbia_MMS" and "naming" in text:
        if score_max in (10, 10.0):
            return "naming"
        return None
    if "language" in text:
        return "language"
    if test == "MMSE" and any(token in text for token in ("construction", "visuospatial", "pentagon")):
        return "visuoconstruction"
    if test == "Columbia_MMS" and any(token in text for token in ("construction", "drawing", "cube", "circle diamond")):
        return "construction"
    return None


def priority(test: str, score_type: str, score: dict) -> tuple:
    expected_max = EXPECTED_MAX.get((test, score_type))
    score_max = score.get("score_max")
    max_match = score_max is not None and expected_max is not None and float(score_max) == float(expected_max)
    nonnull = score.get("score_value") is not None
    current = score.get("is_current") is not False
    raw_type = normalized_text(score.get("score_type"))
    parent_word = any(token in raw_type for token in ("total", "overall", "domain", "global", "sum of boxes"))
    return (nonnull, current, max_match, parent_word)


def adapt_note(result: dict) -> list[dict]:
    """Single-prompt result -> one row per (test, score_type) field."""
    chosen: dict[tuple[str, str], tuple[tuple, dict]] = {}
    for score in (result.get("extraction") or {}).get("scores") or []:
        test = canonical_test(score)
        if not test:
            continue
        score_type = canonical_type(test, score)
        if not score_type:
            continue
        key = (test, score_type)
        rank = priority(test, score_type, score)
        if key not in chosen or rank > chosen[key][0]:
            chosen[key] = (rank, {"test_name": test, "score_type": score_type,
                                  "score_value": score.get("score_value"),
                                  "is_current": score.get("is_current")})
    return [item[1] for item in chosen.values()]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def index_arm(path: Path, rows: str) -> dict:
    """{note_id: {(test, score_type): row}} for one arm."""
    out = {}
    for res in json.loads(Path(path).read_text())["results"]:
        nid = str(res.get("note_id"))
        if rows == "basic":
            arm_rows = adapt_note(res)
        else:
            key = "initial_cognitive_scores" if rows == "initial" else "cognitive_scores"
            arm_rows = (res.get("extraction") or {}).get(key) or []
        out[nid] = _index_rows_by_test_score(arm_rows)
    return out


def per_note_cells(idx: dict, gold: dict) -> pd.DataFrame:
    rows = []
    for (nid, ci), g in gold.items():
        if ci not in INSTRUMENT or nid not in idx:
            continue
        _, test, stype = SCORE_COLUMNS[ci]
        v = _norm((idx[nid].get((test, stype)) or {}).get("score_value"))
        kind = ("correct" if v == g else "invented" if g is None
                else "missed" if v is None else "wrong")
        rows.append({"note_id": nid, "ci": ci, "instrument": INSTRUMENT[ci], "kind": kind})
    return pd.DataFrame(rows)


def boot_ci(cells: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float]:
    """Note-level bootstrap: resample notes, pool their fields."""
    by_note = cells.assign(ok=cells["kind"].eq("correct")).groupby("note_id")["ok"].agg(["sum", "count"])
    s, n = by_note["sum"].to_numpy(), by_note["count"].to_numpy()
    draws = rng.integers(0, len(s), size=(N_BOOT, len(s)))
    acc = s[draws].sum(1) / n[draws].sum(1)
    return tuple(np.percentile(acc, [2.5, 97.5]))


def run_tokens(path: Path, stage: str) -> tuple[int, int, int]:
    """(input, output, n_notes) for the LLM calls this stage needs."""
    res = json.loads(Path(path).read_text())["results"]
    i = o = 0
    for r in res:
        if stage == "basic":
            t = [r.get("tokens") or {}]
        else:
            p = r.get("pipeline") or {}
            t = [p.get("call1", {}).get("tokens") or {}]
            if stage == "full":
                t.append(p.get("review", {}).get("tokens") or {})
        for x in t:
            i += x.get("input") or 0
            o += x.get("output") or 0
    return i, o, len(res)


def build_table(gold: dict, runs_dir: Path) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for model in MODELS:
        for stage in STAGES:
            fname, which = ARMS[(model, stage)]
            cells = per_note_cells(index_arm(runs_dir / fname, which), gold)
            ok = cells["kind"].eq("correct")
            lo, hi = boot_ci(cells, rng)
            i, o, n = run_tokens(runs_dir / fname, stage)
            pin, pout = PRICES[model]
            cost_note = (i * pin + o * pout) / 1e6 / n
            row = {
                "model": model, "stage": stage, "pipeline": STAGE_LABEL[stage],
                "n_notes": cells["note_id"].nunique(), "n_cells": len(cells),
                "acc": ok.mean(), "ci_lo": lo, "ci_hi": hi,
            }
            for inst in ["MMSE", "mMMS", "CDR"]:
                row[f"acc_{inst}"] = ok[cells["instrument"].eq(inst)].mean()
            tot = cells["ci"].isin(TOTALS)
            row["acc_totals"] = ok[tot].mean()
            row["acc_items"] = ok[~tot].mean()
            for k in ["invented", "missed", "wrong"]:
                row[k] = int(cells["kind"].eq(k).sum())
            row.update({
                "input_tok_per_note": i / n, "output_tok_per_note": o / n,
                "cost_per_note": cost_note, "cost_per_1k": cost_note * 1000,
            })
            rows.append(row)
    df = pd.DataFrame(rows)
    df["cost_x_cheapest"] = df["cost_per_1k"] / df["cost_per_1k"].min()
    return df


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
FOOTNOTE = (
    "Accuracy = share of {n:,} reviewer-labeled fields (25 per note x 60 notes; a "
    "'no score' label matched by a blank counts as correct). Total scores = MMSE total, "
    "Columbia mMMS total, CDR global, CDR-SB; sub-items = the 21 domain/box scores. "
    "95% CI from a note-level bootstrap (2,000 resamples). Invented = model gave a value "
    "where the label has none; missed = label has a value, model gave none; wrong = both "
    "have a value and they differ. Cost = tokens recorded in each run x on-demand list "
    "price (USD per 1M input/output tokens: GPT-5 mini 0.25/2.00, OpenAI API; Claude "
    "Sonnet 4.6 3.00/15.00, Amazon Bedrock global endpoint; Gemma 3 27B 0.23/0.38, "
    "Amazon Bedrock US regions; checked 2026-11-20). Reasoning tokens are billed as "
    "output and included. Gemma extractor prompts exclude the worked-example numbers."
)


def write_tables(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    pretty = pd.DataFrame({
        "Model": df["model"],
        "Pipeline": df["pipeline"],
        "Accuracy, % (95% CI)": [f"{pct(a)} ({pct(l)}-{pct(h)})"
                                 for a, l, h in zip(df["acc"], df["ci_lo"], df["ci_hi"])],
        "Total scores, %": df["acc_totals"].map(pct),
        "Sub-items, %": df["acc_items"].map(pct),
        "Invented": df["invented"],
        "Missed": df["missed"],
        "Wrong": df["wrong"],
        "Cost per 1,000 notes, USD": df["cost_per_1k"].map(lambda v: f"{v:,.2f}"),
    })
    supp = pd.DataFrame({
        "Model": df["model"],
        "Pipeline": df["pipeline"],
        "MMSE, %": df["acc_MMSE"].map(pct),
        "Columbia mMMS, %": df["acc_mMMS"].map(pct),
        "CDR, %": df["acc_CDR"].map(pct),
        "Input tokens/note": df["input_tok_per_note"].round(0).astype(int),
        "Output tokens/note": df["output_tok_per_note"].round(0).astype(int),
        "Cost per note, USD": df["cost_per_note"].map(lambda v: f"{v:.4f}"),
    })
    df.to_csv(out / "performance_cost_table_raw.csv", index=False)
    pretty.to_csv(out / "performance_cost_table.csv", index=False)
    note = FOOTNOTE.format(n=int(df["n_cells"].iloc[0]))
    with pd.ExcelWriter(out / "performance_cost_table.xlsx", engine="openpyxl") as xw:
        pretty.to_excel(xw, sheet_name="Table", index=False)
        supp.to_excel(xw, sheet_name="Supplement", index=False)
        df.to_excel(xw, sheet_name="Raw", index=False)
        for name, frame in (("Table", pretty), ("Supplement", supp)):
            ws = xw.sheets[name]
            ws.cell(row=len(frame) + 3, column=1, value=note)
            for col in ws.columns:
                width = max(len(str(c.value)) for c in col[: len(frame) + 1])
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 36)

    tex_note = note.replace("%", r"\%").replace(" x ", r" $\times$ ")
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Extraction accuracy and inference cost by model and pipeline "
        r"(60 reviewer-labeled Columbia notes).}",
        r"\label{tab:perf_cost}",
        r"\begin{tabular}{llcccrrrr}", r"\toprule",
        r" & & Accuracy, \% & Total & Sub- & & & & Cost / 1,000 \\",
        r"Model & Pipeline & (95\% CI) & scores, \% & items, \% & Invented & Missed & Wrong & notes (USD) \\",
        r"\midrule",
    ]
    for k, (_, r) in enumerate(df.iterrows()):
        if k and r["stage"] == "basic":
            lines.append(r"\addlinespace")
        name = r["model"] if r["stage"] == "basic" else ""
        lines.append(
            f"{name} & {r['pipeline']} & {pct(r['acc'])} ({pct(r['ci_lo'])}--{pct(r['ci_hi'])}) & "
            f"{pct(r['acc_totals'])} & {pct(r['acc_items'])} & {r['invented']} & {r['missed']} & "
            f"{r['wrong']} & {r['cost_per_1k']:,.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\parbox{\textwidth}{\footnotesize " + tex_note + "}",
              r"\end{table*}"]
    (out / "performance_cost_table.tex").write_text("\n".join(lines) + "\n")
    return pretty


COLORS = {"GPT-5 mini": "#2a78d6", "Claude Sonnet 4.6": "#eb6834", "Gemma 3 27B": "#1baf7a"}
MARKERS = {"GPT-5 mini": "o", "Claude Sonnet 4.6": "s", "Gemma 3 27B": "^"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SHORT = {"basic": "Single prompt", "guided": "+ Calculator", "full": "+ Reviewer"}


def make_figure(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    off = {  # label offsets (points) per (model, stage)
        ("GPT-5 mini", "basic"): (8, -12), ("GPT-5 mini", "guided"): (-10, 9),
        ("GPT-5 mini", "full"): (8, -12),
        ("Claude Sonnet 4.6", "basic"): (8, 6), ("Claude Sonnet 4.6", "guided"): (8, -12),
        ("Claude Sonnet 4.6", "full"): (-8, 9),
        ("Gemma 3 27B", "basic"): (8, -4), ("Gemma 3 27B", "guided"): (-8, 9),
        ("Gemma 3 27B", "full"): (-8, -12),
    }
    for model in MODELS:
        d = df[df["model"] == model].set_index("stage").loc[STAGES]
        x, y = d["cost_per_1k"].to_numpy(), 100 * d["acc"].to_numpy()
        lo, hi = 100 * d["ci_lo"].to_numpy(), 100 * d["ci_hi"].to_numpy()
        c = COLORS[model]
        ax.plot(x, y, color=c, linewidth=1.6, zorder=2)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=c, elinewidth=1.0,
                    capsize=2.5, capthick=1.0, alpha=0.75, zorder=2)
        ax.scatter(x, y, s=46, marker=MARKERS[model], color=c, edgecolor="white",
                   linewidth=1.6, zorder=3)
        for st, xi, yi in zip(STAGES, x, y):
            dx, dy = off[(model, st)]
            ax.annotate(SHORT[st], (xi, yi), xytext=(dx, dy), textcoords="offset points",
                        ha="left" if dx > 0 else "right", va="center", fontsize=7.5, color=INK2)

    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100, 200]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"${t}" for t in ticks])
    ax.set_xlim(1.1, 330)
    ax.set_ylim(55, 100)
    ax.set_xlabel("Inference cost per 1,000 notes (USD, log scale)")
    ax.set_ylabel("Field-level accuracy (%)")

    handles = [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], markersize=6.5,
                      markeredgecolor="white", linewidth=1.6, label=m) for m in MODELS]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5,
              handlelength=2.2, labelcolor=INK)
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out / f"performance_cost_figure.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, help="reference-label workbook (.xlsx)")
    p.add_argument("--graded-run", required=True,
                   help="the first-pass extraction run the workbook grades (.json)")
    p.add_argument("--runs-dir", default="results", help="folder holding the ARMS run files")
    p.add_argument("--out", default="figures", help="output folder")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gold = load_gold(Path(args.gold), Path(args.graded_run))
    table = build_table(gold, Path(args.runs_dir))
    pretty = write_tables(table, out)
    make_figure(table, out)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pretty.to_string(index=False))


if __name__ == "__main__":
    main()
