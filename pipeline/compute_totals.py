"""
Deterministic Python calculator (Stage 3) for the MMSE / Columbia mMMS / CDR
extraction pipeline. Run this file to execute its self-tests.

Given the leaf sub-scores from the extractor/reviewer, this module rolls them up
into the 25 parent rows (MMSE=7, Columbia_MMS=10, CDR=8) the downstream
wide-format Excel converter expects. It then reconciles each parent
against any documented total the note provided, attaching a mismatch_flag
when they disagree.

No LLM calls. Pure arithmetic + the standard CDR global-score algorithm
(Morris 1993).

`compute_all(...)` builds the parent rows; `finalize_rows(...)` then
applies the deterministic decision policy (documented total wins when
valid; otherwise the computed sum; never report a value that violates
the form's allowed range) and emits the final cognitive_scores rows with
verifier_status / verifier_concerns already set.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


# ---------------------------------------------------------------------------
# Canonical parent score_max values
# ---------------------------------------------------------------------------

MMSE_PARENT_MAXES: dict[str, int] = {
    "overall": 30,
    "orientation": 10,
    "registration": 3,
    "attention_calculation": 5,
    "recall": 3,
    "language": 8,
    "visuoconstruction": 1,
}

COLUMBIA_PARENT_MAXES: dict[str, int] = {
    "overall": 57,
    "orientation": 10,
    "registration": 3,
    "digit_span": 10,
    "attention_calculation": 7,
    "recall": 3,
    "presidents": 5,
    "naming": 10,
    "language": 7,
    "construction": 2,
}

CDR_PARENT_MAXES: dict[str, float] = {
    "global": 3,
    "sum_of_boxes": 18,
    "memory": 3,
    "orientation": 3,
    "judgment_problem_solving": 3,
    "community_affairs": 3,
    "home_hobbies": 3,
    "personal_care": 3,
}

# Mapping: parent score_type -> list of leaf score_types it sums.
# Folstein attention_calculation uses WORLD only by clinic protocol;
# serial7s is intentionally excluded.
MMSE_PARENT_TO_LEAVES: dict[str, list[str]] = {
    "orientation": ["time", "place"],
    "registration": ["registration"],
    "attention_calculation": ["world"],
    "recall": ["recall"],
    "language": ["naming", "repetition", "three_step_command",
                 "read_and_follow", "writing"],
    "visuoconstruction": ["visuoconstruction"],
}

COLUMBIA_PARENT_TO_LEAVES: dict[str, list[str]] = {
    "orientation": ["time", "place"],
    "registration": ["registration"],
    "digit_span": ["digit_span_forward", "digit_span_backward"],
    "attention_calculation": ["serial7s", "world", "add_change"],
    "recall": ["recall"],
    "presidents": ["presidents"],
    "naming": ["naming"],
    "language": ["mms_repetition", "mms_three_step",
                 "mms_read_and_follow", "mms_writing"],
    "construction": ["circle_diamond", "cube"],
}

# Informational leaves: raw digit-span lengths ("Forward 7, Backward 4"
# means the longest sequence repeated, NOT mMMS points). Never summed.
DIGIT_SPAN_LENGTH_LEAVES = ["digit_span_forward_length", "digit_span_backward_length"]

CDR_DOMAINS_PRIMARY = "memory"
CDR_DOMAINS_SECONDARY = [
    "orientation",
    "judgment_problem_solving",
    "community_affairs",
    "home_hobbies",
    "personal_care",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _index_leaves(
    leaves: list[dict], test_name: str
) -> tuple[dict[str, dict], list[dict]]:
    """Return ({leaf_score_type: leaf_row}, warnings) for this test_name.

    Leaves are grouped by administration: when the note contains both a
    current and a historical administration of the same test, only the
    current one is indexed (never mix leaves across administrations into
    one sum). Duplicate leaf types within the chosen administration are
    kept first-wins and reported as a warning instead of silently dropped.
    """
    rows = [
        l for l in leaves
        if l.get("test_name") == test_name and l.get("leaf_score_type")
    ]
    if not rows:
        return {}, []

    warnings: list[dict] = []
    current = [l for l in rows if l.get("is_current") is not False]
    historical = [l for l in rows if l.get("is_current") is False]
    chosen = current if current else historical
    if current and historical:
        warnings.append({
            "type": "mixed_instances",
            "test_name": test_name,
            "description": (
                f"{test_name}: note contains both current and historical "
                "leaf scores; only the current administration was used "
                "for parent sums."
            ),
        })

    out: dict[str, dict] = {}
    for leaf in chosen:
        key = leaf["leaf_score_type"]
        if key not in out:
            out[key] = leaf
            continue
        prev_val = out[key].get("score_value")
        new_val = leaf.get("score_value")
        if prev_val != new_val:
            warnings.append({
                "type": "duplicate_leaves",
                "test_name": test_name,
                "description": (
                    f"{test_name}.{key}: multiple values extracted for the "
                    f"same administration ({prev_val} vs {new_val}); kept "
                    "the first. Needs review."
                ),
            })
    return out, warnings


def _sum_leaves(
    leaf_index: dict[str, dict], leaf_keys: list[str]
) -> tuple[float | None, list[str], list[str]]:
    """Sum the values of the given leaves.

    Returns (computed_value, used_leaves, missing_leaves).
    computed_value is None when every requested leaf is missing/null.
    """
    used: list[str] = []
    missing: list[str] = []
    total: float = 0.0
    found_any = False
    for key in leaf_keys:
        leaf = leaf_index.get(key)
        if leaf is None or leaf.get("score_value") is None:
            missing.append(key)
            continue
        try:
            total += float(leaf["score_value"])
        except (TypeError, ValueError):
            missing.append(key)
            continue
        used.append(key)
        found_any = True
    if not found_any:
        return None, used, missing
    if total.is_integer():
        return int(total), used, missing
    return total, used, missing


def _first_local_context(leaf_index: dict[str, dict], keys: list[str]) -> str | None:
    """Return the first non-null local_context across the given leaves."""
    for key in keys:
        leaf = leaf_index.get(key)
        if leaf is None:
            continue
        ctx = leaf.get("local_context")
        if ctx:
            return ctx
    return None


def _representative_visit_time(leaf_index: dict[str, dict]) -> str | None:
    for leaf in leaf_index.values():
        vt = leaf.get("visit_time")
        if vt:
            return vt
    return None


def _representative_is_current(leaf_index: dict[str, dict]) -> bool | None:
    for leaf in leaf_index.values():
        ic = leaf.get("is_current")
        if ic is not None:
            return ic
    return None


# ---------------------------------------------------------------------------
# Parent builders
# ---------------------------------------------------------------------------


def _make_parent_row(
    test_name: str,
    score_type: str,
    score_max: float,
    computed_value: float | int | None,
    documented_value: float | int | None,
    source_leaves: list[str],
    missing_leaves: list[str],
    local_context: str | None,
    visit_time: str | None,
    is_current: bool | None,
    notes: str | None = None,
    suppress_mismatch: bool = False,
) -> dict[str, Any]:
    # A partial overall sum is expected to fall below a documented total, so
    # comparing them is not a real disagreement — callers suppress it.
    mismatch = None if suppress_mismatch else _mismatch_flag(
        computed_value, documented_value)
    return {
        "test_name": test_name,
        "score_type": score_type,
        "score_max": score_max,
        "computed_value": computed_value,
        "documented_value": documented_value,
        "source_leaves": source_leaves,
        "missing_leaves": missing_leaves,
        "mismatch_flag": mismatch,
        "local_context": local_context,
        "visit_time": visit_time,
        "is_current": is_current,
        "calculator_notes": notes,
    }


def _mismatch_flag(
    computed: float | int | None, documented: float | int | None, tol: float = 1e-9
) -> dict | None:
    if computed is None or documented is None:
        return None
    try:
        c = float(computed)
        d = float(documented)
    except (TypeError, ValueError):
        return None
    if abs(c - d) <= tol:
        return None
    return {"computed": computed, "documented": documented, "delta": round(c - d, 4)}


# ---------------------------------------------------------------------------
# MMSE
# ---------------------------------------------------------------------------


def _overall_value(
    parent_values: dict, partial_overall: bool
) -> float | int | None:
    """Sum the subdomain values into an overall total.

    Default (partial_overall=False): null unless EVERY subdomain is present.
    partial_overall=True: sum whatever subdomains exist (a floor that
    understates when some are missing); finalize_rows flags it partial.
    """
    present = [v for v in parent_values.values() if v is not None]
    if not present:
        return None
    if any(v is None for v in parent_values.values()) and not partial_overall:
        return None
    total = sum(present)
    return int(total) if isinstance(total, float) and total.is_integer() else total


def compute_mmse_parents(
    leaves: list[dict], documented_totals: dict, partial_overall: bool = False
) -> tuple[list[dict], list[dict]]:
    """Build the 7 MMSE parent rows from leaves, applying Folstein protocol.

    Returns ([], []) when no MMSE leaves were extracted.
    """
    idx, warnings = _index_leaves(leaves, "MMSE")
    if not idx:
        return [], warnings

    parents: list[dict] = []
    parent_values: dict[str, float | int | None] = {}

    for parent_key in [
        "orientation",
        "registration",
        "attention_calculation",
        "recall",
        "language",
        "visuoconstruction",
    ]:
        leaf_keys = MMSE_PARENT_TO_LEAVES[parent_key]
        computed, used, missing = _sum_leaves(idx, leaf_keys)
        parent_values[parent_key] = computed
        documented_key = {
            "orientation": "mmse_orientation",
            "attention_calculation": "mmse_attention",
            "language": "mmse_language",
        }.get(parent_key)
        documented = documented_totals.get(documented_key) if documented_key else None

        protocol_note = None
        if parent_key == "attention_calculation":
            serial7s_leaf = idx.get("serial7s")
            if serial7s_leaf and serial7s_leaf.get("score_value") is not None:
                protocol_note = (
                    "Folstein protocol: serial7s ignored when computing "
                    "attention_calculation; only WORLD counted."
                )

        parents.append(
            _make_parent_row(
                test_name="MMSE",
                score_type=parent_key,
                score_max=MMSE_PARENT_MAXES[parent_key],
                computed_value=computed,
                documented_value=documented,
                source_leaves=used,
                missing_leaves=missing,
                local_context=_first_local_context(idx, leaf_keys),
                visit_time=_representative_visit_time(idx),
                is_current=_representative_is_current(idx),
                notes=protocol_note,
            )
        )

    # overall = sum of the six MMSE parents
    overall_computed = _overall_value(parent_values, partial_overall)
    overall_missing = [k for k, v in parent_values.items() if v is None]
    overall_partial = bool(overall_missing) and overall_computed is not None

    parents.insert(
        0,
        _make_parent_row(
            test_name="MMSE",
            score_type="overall",
            score_max=MMSE_PARENT_MAXES["overall"],
            computed_value=overall_computed,
            documented_value=documented_totals.get("mmse_overall"),
            source_leaves=[
                k for k, v in parent_values.items() if v is not None
            ],
            missing_leaves=overall_missing,
            suppress_mismatch=overall_partial,
            local_context=None,
            visit_time=_representative_visit_time(idx),
            is_current=_representative_is_current(idx),
            notes="overall = sum of the six MMSE parent rows.",
        ),
    )
    return parents, warnings


# ---------------------------------------------------------------------------
# Columbia mMMS
# ---------------------------------------------------------------------------


def compute_columbia_parents(
    leaves: list[dict], documented_totals: dict,
    digit_span_from_lengths: bool = False, partial_overall: bool = False,
    requires_total: bool = False,
) -> tuple[list[dict], list[dict]]:
    idx, warnings = _index_leaves(leaves, "Columbia_MMS")
    if not idx:
        return [], warnings
    # Columbia mMMS = Folstein MMSE + a few extra sections. If the note does
    # not document a Columbia TOTAL, the patient did not take the extra
    # sections (only Folstein), so any "Columbia" sub-items we extracted are
    # really the shared Folstein sections. Emit NO Columbia rows in that case.
    if requires_total and documented_totals.get("columbia_mms_overall") is None:
        return [], warnings

    parents: list[dict] = []
    parent_values: dict[str, float | int | None] = {}

    parent_order = [
        "orientation",
        "registration",
        "digit_span",
        "attention_calculation",
        "recall",
        "presidents",
        "naming",
        "language",
        "construction",
    ]
    documented_map = {
        "orientation": "columbia_mms_orientation",
        "attention_calculation": "columbia_mms_attention",
        "language": "columbia_mms_language",
        "construction": "columbia_mms_construction",
    }

    for parent_key in parent_order:
        leaf_keys = COLUMBIA_PARENT_TO_LEAVES[parent_key]
        computed, used, missing = _sum_leaves(idx, leaf_keys)

        span_note = None
        if parent_key == "digit_span":
            fwd_len = (idx.get("digit_span_forward_length") or {}).get("score_value")
            bwd_len = (idx.get("digit_span_backward_length") or {}).get("score_value")
            lengths_present = fwd_len is not None or bwd_len is not None
            if digit_span_from_lengths and computed is None and lengths_present:
                # ADRC mMMS form: "Record highest level reached but credit
                # only 6 and 4 toward the total score." Forward credits up to 6
                # points, backward up to 4 (total /10) — applied per component,
                # NOT as a plain forward+backward capped at 10. So a forward
                # span of 5 and a backward span of 6 scores 5 + min(6,4) = 9,
                # not 11/10 (the backward span is capped at 4).
                fwd_pts = min(fwd_len or 0, 6)
                bwd_pts = min(bwd_len or 0, 4)
                computed = fwd_pts + bwd_pts
                used = [k for k in DIGIT_SPAN_LENGTH_LEAVES
                        if (idx.get(k) or {}).get("score_value") is not None]
                missing = []
                span_note = (
                    f"Digit span scored from span lengths "
                    f"(forward {fwd_len}→{fwd_pts}/6, backward {bwd_len}→{bwd_pts}/4); "
                    f"per ADRC form, forward credits max 6 and backward max 4 "
                    f"(total {computed}/10)."
                )
            elif lengths_present and computed is None:
                span_note = (
                    "Digit span documented as raw span lengths (forward/"
                    "backward sequence length), not mMMS points; points "
                    "not computable from lengths."
                )
            elif lengths_present:
                span_note = (
                    "Note also documents raw span lengths; only explicit "
                    "point scores were summed."
                )

        parent_values[parent_key] = computed

        documented = documented_totals.get(documented_map.get(parent_key)) \
            if documented_map.get(parent_key) else None
        parents.append(
            _make_parent_row(
                test_name="Columbia_MMS",
                score_type=parent_key,
                score_max=COLUMBIA_PARENT_MAXES[parent_key],
                computed_value=computed,
                documented_value=documented,
                source_leaves=used,
                missing_leaves=missing,
                local_context=_first_local_context(idx, leaf_keys),
                visit_time=_representative_visit_time(idx),
                is_current=_representative_is_current(idx),
                notes=span_note,
            )
        )

    overall_computed = _overall_value(parent_values, partial_overall)
    overall_missing = [k for k, v in parent_values.items() if v is None]
    overall_partial = bool(overall_missing) and overall_computed is not None

    parents.insert(
        0,
        _make_parent_row(
            test_name="Columbia_MMS",
            score_type="overall",
            score_max=COLUMBIA_PARENT_MAXES["overall"],
            computed_value=overall_computed,
            documented_value=documented_totals.get("columbia_mms_overall"),
            source_leaves=[
                k for k, v in parent_values.items() if v is not None
            ],
            missing_leaves=overall_missing,
            suppress_mismatch=overall_partial,
            local_context=None,
            visit_time=_representative_visit_time(idx),
            is_current=_representative_is_current(idx),
            notes="overall = sum of the nine Columbia_MMS parent rows.",
        ),
    )
    return parents, warnings


# ---------------------------------------------------------------------------
# CDR — standard Morris (1993) global score algorithm
# ---------------------------------------------------------------------------


def compute_cdr_global(memory: float | None, secondary: list[float | None],
                       strict_morris: bool = False) -> tuple[float | None, str]:
    """Apply the standard CDR global-score algorithm.

    strict_morris (default False = legacy behavior used by v2/v3): also apply
    two Morris (1993) rules the legacy implementation lacks — (a) when exactly
    3 secondary domains lie on one side of memory and 2 on the other, global =
    memory; (b) when memory >= 1, global cannot be 0 (a majority of 0 gives 0.5).

    memory: CDR memory domain (primary)
    secondary: 5 secondary domain scores in any order
               (orientation, judgment, community, home, personal_care)

    Returns (global_score, reasoning_string).
    Returns (None, reason) when the available data is insufficient or
    the algorithm cannot pick unambiguously — Call 2 then makes a
    model_judgment call.
    """
    if memory is None:
        return None, "memory is null"

    sec = [s for s in secondary if s is not None]
    if len(sec) < 3:
        return None, "fewer than 3 secondary domains documented"

    m = memory

    # Special-case memory = 0 (takes precedence): CDR = 0 unless ≥2
    # secondary domains show impairment, in which case CDR = 0.5.
    if m == 0:
        n_impaired = sum(1 for s in sec if s >= 0.5)
        if n_impaired >= 2:
            return 0.5, "memory = 0 but ≥2 secondary domains impaired → global = 0.5"
        return 0, "memory = 0 and fewer than 2 secondary domains impaired"

    # Rule 1: at least 3 secondary domains score the same as memory
    eq = sum(1 for s in sec if s == m)
    if eq >= 3:
        return m, "Morris rule 1: ≥3 secondary domains equal memory"

    # Special-case memory = 0.5: CDR is 0.5 unless ≥3 secondary domains ≥ 1
    if m == 0.5:
        n_ge_1 = sum(1 for s in sec if s >= 1)
        if n_ge_1 >= 3:
            return 1, "memory = 0.5 and ≥3 secondary domains ≥ 1 → global = 1"
        return 0.5, "memory = 0.5 and fewer than 3 secondary ≥ 1 → global = 0.5"

    # memory ≥ 1
    greater = [s for s in sec if s > m]
    lesser = [s for s in sec if s < m]

    # Strict Morris (a): 3 on one side of memory and 2 on the other -> memory.
    if strict_morris and (len(greater), len(lesser)) in ((3, 2), (2, 3)):
        return m, ("Morris rule 2 (3 vs 2 split): 3 secondary domains on one "
                   "side of memory and 2 on the other → global = memory")

    # Rule 2: ≥3 secondary domains on one side of memory → global is the
    # majority value among the domains on that side (closest to memory on tie)
    if len(greater) >= 3 or len(lesser) >= 3:
        side = greater if len(greater) >= len(lesser) else lesser
        counts = Counter(side)
        top_freq = counts.most_common(1)[0][1]
        tied = [v for v, c in counts.items() if c == top_freq]
        value = min(tied, key=lambda v: abs(v - m))
        if strict_morris and m >= 1 and value == 0:
            return 0.5, ("Morris rule 2: majority of secondary domains is 0 but "
                         "memory ≥ 1 → CDR cannot be 0, global = 0.5")
        return value, (
            f"Morris rule 2: ≥3 secondary domains on one side of memory; "
            f"majority value = {value}"
        )

    # Rule 3: 1-2 secondary domains equal memory and no more than 2 on
    # either side → global = memory
    if eq >= 1 and len(greater) <= 2 and len(lesser) <= 2:
        return m, (
            "Morris rule 3: 1-2 secondary domains equal memory, ≤2 on "
            "either side → global = memory"
        )

    # Ambiguous — defer to human/LLM review
    return None, "Morris rules ambiguous; deferring to review"


def compute_cdr(
    leaves: list[dict], documented_totals: dict, strict_morris: bool = False
) -> tuple[list[dict], list[dict]]:
    idx, warnings = _index_leaves(leaves, "CDR")
    if not idx:
        return [], warnings

    parents: list[dict] = []
    domain_values: dict[str, float | None] = {}

    # Individual domain rows (memory + 5 secondary)
    for domain in [CDR_DOMAINS_PRIMARY, *CDR_DOMAINS_SECONDARY]:
        leaf = idx.get(domain)
        value = leaf.get("score_value") if leaf else None
        domain_values[domain] = value
        parents.append(
            _make_parent_row(
                test_name="CDR",
                score_type=domain,
                score_max=CDR_PARENT_MAXES[domain],
                computed_value=value,
                documented_value=None,
                source_leaves=[domain] if value is not None else [],
                missing_leaves=[] if value is not None else [domain],
                local_context=leaf.get("local_context") if leaf else None,
                visit_time=leaf.get("visit_time") if leaf else None,
                is_current=leaf.get("is_current") if leaf else None,
            )
        )

    # sum_of_boxes = sum of the 6 domains (when all present)
    components = [domain_values[d] for d in [CDR_DOMAINS_PRIMARY, *CDR_DOMAINS_SECONDARY]]
    if any(v is None for v in components):
        sob_computed: float | int | None = None
        sob_missing = [
            d for d in [CDR_DOMAINS_PRIMARY, *CDR_DOMAINS_SECONDARY]
            if domain_values[d] is None
        ]
    else:
        sob_computed = sum(v for v in components if v is not None)
        if isinstance(sob_computed, float) and sob_computed.is_integer():
            sob_computed = int(sob_computed)
        sob_missing = []

    parents.insert(
        1,
        _make_parent_row(
            test_name="CDR",
            score_type="sum_of_boxes",
            score_max=CDR_PARENT_MAXES["sum_of_boxes"],
            computed_value=sob_computed,
            documented_value=documented_totals.get("cdr_sum_of_boxes"),
            source_leaves=[CDR_DOMAINS_PRIMARY, *CDR_DOMAINS_SECONDARY]
                if not sob_missing else [
                    d for d in [CDR_DOMAINS_PRIMARY, *CDR_DOMAINS_SECONDARY]
                    if domain_values[d] is not None
                ],
            missing_leaves=sob_missing,
            local_context=None,
            visit_time=_representative_visit_time(idx),
            is_current=_representative_is_current(idx),
            notes="sum_of_boxes = sum of the 6 CDR domain scores.",
        ),
    )

    # global_cdr via Morris (1993) algorithm
    secondary_values = [domain_values[d] for d in CDR_DOMAINS_SECONDARY]
    global_value, global_reason = compute_cdr_global(
        domain_values[CDR_DOMAINS_PRIMARY], secondary_values,
        strict_morris=strict_morris,
    )

    parents.insert(
        0,
        _make_parent_row(
            test_name="CDR",
            score_type="global",
            score_max=CDR_PARENT_MAXES["global"],
            computed_value=global_value,
            documented_value=documented_totals.get("cdr_global"),
            source_leaves=[CDR_DOMAINS_PRIMARY, *CDR_DOMAINS_SECONDARY],
            missing_leaves=[
                d for d in [CDR_DOMAINS_PRIMARY, *CDR_DOMAINS_SECONDARY]
                if domain_values[d] is None
            ],
            local_context=None,
            visit_time=_representative_visit_time(idx),
            is_current=_representative_is_current(idx),
            notes=f"global_cdr via Morris (1993) algorithm: {global_reason}",
        ),
    )

    return parents, warnings


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------


def compute_all(call1_payload: dict, digit_span_from_lengths: bool = False,
                partial_overall: bool = False,
                columbia_requires_total: bool = False,
                strict_morris: bool = False) -> dict:
    """Run the calculator on a single note's Call-1 output.

    digit_span_from_lengths: when True, Columbia digit span is scored from the
    recorded forward/backward span LENGTHS (forward credits max 6, backward max
    4, total /10, per the ADRC mMMS form) whenever explicit point scores are
    absent. Default False
    preserves the original behavior (digit span null when only lengths exist).

    Returns:
        {
            "parents": [ ... up to 25 parent rows ... ],
            "summary": {"mmse_present": bool, "columbia_present": bool,
                         "cdr_present": bool, "mismatch_count": int,
                         "tests_present": [...]}
        }
    """
    leaves = call1_payload.get("leaf_scores") or []
    documented = call1_payload.get("documented_totals") or {}

    mmse_parents, mmse_warn = compute_mmse_parents(
        leaves, documented, partial_overall=partial_overall)
    columbia_parents, columbia_warn = compute_columbia_parents(
        leaves, documented, digit_span_from_lengths=digit_span_from_lengths,
        partial_overall=partial_overall, requires_total=columbia_requires_total)
    cdr_parents, cdr_warn = compute_cdr(leaves, documented,
                                        strict_morris=strict_morris)

    parents = mmse_parents + columbia_parents + cdr_parents
    warnings = mmse_warn + columbia_warn + cdr_warn

    mismatch_count = sum(1 for p in parents if p.get("mismatch_flag"))
    tests_present = sorted({p["test_name"] for p in parents})

    return {
        "parents": parents,
        "warnings": warnings,
        "summary": {
            "mmse_present": any(p["test_name"] == "MMSE" for p in parents),
            "columbia_present": any(p["test_name"] == "Columbia_MMS" for p in parents),
            "cdr_present": any(p["test_name"] == "CDR" for p in parents),
            "tests_present": tests_present,
            "mismatch_count": mismatch_count,
            "warning_count": len(warnings),
            "parent_count": len(parents),
            "leaf_count": len(leaves),
        },
    }


# ---------------------------------------------------------------------------
# Deterministic validation + final decision policy
# ---------------------------------------------------------------------------

ALLOWED_CDR_GLOBAL = {0, 0.5, 1, 2, 3}
ALLOWED_CDR_DOMAIN = {0, 0.5, 1, 2, 3}
ALLOWED_CDR_PERSONAL_CARE = {0, 1, 2, 3}

# Parents whose value is a sum of >1 leaf: a partial sum is NOT a valid
# score and must be flagged when sub-items are missing.
MULTI_LEAF_PARENTS = {
    ("MMSE", "orientation"),
    ("MMSE", "language"),
    ("Columbia_MMS", "orientation"),
    ("Columbia_MMS", "digit_span"),
    ("Columbia_MMS", "attention_calculation"),
    ("Columbia_MMS", "language"),
    ("Columbia_MMS", "construction"),
}


def validate_value(
    test_name: str, score_type: str, value: float | int | None
) -> list[str]:
    """Return a list of violation descriptions for a candidate value.

    Empty list = valid. These are hard form constraints — they do not
    depend on the note text and are never delegated to an LLM.
    """
    if value is None:
        return []
    try:
        v = float(value)
    except (TypeError, ValueError):
        return [f"non-numeric value {value!r}"]

    violations: list[str] = []

    if test_name == "CDR":
        if score_type == "global":
            if v not in ALLOWED_CDR_GLOBAL:
                violations.append(
                    f"CDR global = {value} not in allowed set {sorted(ALLOWED_CDR_GLOBAL)}"
                )
        elif score_type == "sum_of_boxes":
            if not (0 <= v <= 18):
                violations.append(f"CDR sum_of_boxes = {value} outside [0, 18]")
        elif score_type == "personal_care":
            if v not in ALLOWED_CDR_PERSONAL_CARE:
                violations.append(
                    f"CDR personal_care = {value} not in allowed set "
                    f"{sorted(ALLOWED_CDR_PERSONAL_CARE)} (no 0.5)"
                )
        else:
            if v not in ALLOWED_CDR_DOMAIN:
                violations.append(
                    f"CDR {score_type} = {value} not in allowed set "
                    f"{sorted(ALLOWED_CDR_DOMAIN)}"
                )
        return violations

    maxes = MMSE_PARENT_MAXES if test_name == "MMSE" else COLUMBIA_PARENT_MAXES
    score_max = maxes.get(score_type)
    if score_max is not None and v > score_max:
        violations.append(
            f"{test_name} {score_type} = {value} exceeds form max {score_max}"
        )
    if v < 0:
        violations.append(f"{test_name} {score_type} = {value} is negative")
    if v != int(v):
        violations.append(
            f"{test_name} {score_type} = {value} is non-integer"
        )
    return violations


def _normalize_ws(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def quote_in_note(quote: str | None, note_text: str | None) -> bool | None:
    """Whitespace-insensitive verbatim check. None when not checkable."""
    if not quote or not note_text:
        return None
    return _normalize_ws(quote) in _normalize_ws(note_text)


def classify_concern_origin(concern: dict) -> str:
    """Deterministic triage: is this concern likely a NOTE error (the
    clinician wrote something wrong/non-standard), an LLM error (the
    extractor misread the note), or ambiguous (reviewer must decide)?

    This is a prior for the reviewer, not a verdict. Reviewer
    adjudication (the Adjudication sheet) is authoritative.
    """
    ctype = concern.get("concern_type")
    desc = (concern.get("description") or "").lower()
    has_documented = concern.get("documented_value") is not None
    has_computed = concern.get("computed_value") is not None

    if ctype in ("invalid_value", "exceeds_form_max"):
        # The note itself wrote an out-of-range value vs. our sum of
        # (possibly misread) leaves being impossible.
        if has_documented:
            return "note"
        if has_computed:
            return "llm"
        return "ambiguous"
    if ctype in ("missed_in_note", "inconsistent_with_note"):
        return "llm"
    if ctype == "protocol_violation":
        return "note"
    if ctype == "parent_subitem_mismatch":
        # Clinician arithmetic error vs. a leaf extracted wrong — the
        # single most adjudication-worthy category.
        return "ambiguous"
    if ctype == "partial_subitems":
        return "ambiguous"
    if "historical" in desc or "mixed" in desc:
        return "note"
    return "ambiguous"


def _concern(
    concern_type: str,
    description: str,
    reasoning: str,
    evidence_quote: str | None = None,
    computed_value: float | int | None = None,
    documented_value: float | int | None = None,
    suggested_value: float | int | None = None,
) -> dict:
    concern = {
        "concern_type": concern_type,
        "description": description,
        "evidence_quote": evidence_quote,
        "computed_value": computed_value,
        "documented_value": documented_value,
        "suggested_value": suggested_value,
        "reasoning": reasoning,
    }
    concern["error_origin"] = classify_concern_origin(concern)
    return concern


def finalize_rows(
    calculator_output: dict, note_text: str | None = None
) -> list[dict]:
    """Apply the deterministic decision policy to calculator parent rows.

    Policy per parent row:
      1. Documented total present AND valid  -> report documented
         (clinician authority). If the computed sum disagrees, attach a
         parent_subitem_mismatch concern — flag, never silently pick.
      2. Documented present but INVALID (e.g. CDR=1.5, language 10/8)
         -> score_value=null + invalid_value/exceeds_form_max concern.
         The raw documented value is preserved in the concern for review.
      3. No documented total, computed sum valid -> report computed.
         Partial sums on multi-leaf parents are flagged partial_subitems.
      4. Computed invalid -> score_value=null + concern.
      5. Neither -> score_value=null, unflagged (genuinely absent).

    Folstein attention: when only Serial 7s is documented (WORLD absent),
    the value stays null and a protocol_violation advisory is attached.

    Returns final cognitive_scores rows. Call 2 may annotate these rows
    (confidence, reasoning, additional concerns) but never change values.
    """
    rows: list[dict] = []
    warnings = calculator_output.get("warnings") or []

    for p in calculator_output.get("parents") or []:
        test = p["test_name"]
        stype = p["score_type"]
        documented = p.get("documented_value")
        computed = p.get("computed_value")
        concerns: list[dict] = []

        doc_violations = validate_value(test, stype, documented)
        comp_violations = validate_value(test, stype, computed)

        value: float | int | None = None
        source: str | None = None
        reasoning: str | None = None

        if documented is not None and not doc_violations:
            value = documented
            source = "documented_in_note"
            reasoning = (
                "Note documents this total; documented value takes "
                "precedence over the computed sum by policy."
            )
            if p.get("mismatch_flag"):
                mf = p["mismatch_flag"]
                concerns.append(_concern(
                    "parent_subitem_mismatch",
                    f"Documented total ({mf['documented']}) disagrees with "
                    f"sum of sub-items ({mf['computed']}), delta "
                    f"{mf['delta']}.",
                    "Policy: report the clinician-documented total but flag "
                    "the disagreement for human review — either the note's "
                    "arithmetic or the sub-item extraction is wrong.",
                    computed_value=mf["computed"],
                    documented_value=mf["documented"],
                ))
        elif documented is not None and doc_violations:
            value = None
            source = None
            reasoning = (
                "Note documents a value that violates the form's "
                "constraints; withheld from the final dataset pending "
                "human review."
            )
            ctype = (
                "exceeds_form_max"
                if any("exceeds" in v for v in doc_violations)
                else "invalid_value"
            )
            concerns.append(_concern(
                ctype,
                "; ".join(doc_violations),
                "The note itself documents an out-of-range value (note "
                "error or non-standard local usage). Policy: never report "
                "an invalid value; preserve it here for review.",
                documented_value=documented,
            ))
        elif computed is not None and not comp_violations:
            value = computed
            source = "computed_from_subscores"
            reasoning = (
                "No documented total in the note; value is the "
                "deterministic sum of extracted sub-items."
            )
            if p.get("missing_leaves") and (
                (test, stype) in MULTI_LEAF_PARENTS or stype == "overall"
            ):
                unit = "subdomain" if stype == "overall" else "sub-item"
                concerns.append(_concern(
                    "partial_subitems",
                    f"Only {len(p.get('source_leaves') or [])} {unit}(s) "
                    f"documented; missing: "
                    f"{', '.join(p['missing_leaves'])}. Value is a partial "
                    "sum and may understate the true score.",
                    f"Undocumented {unit}s contribute 0 to the sum; "
                    "review whether the note implies full credit for them.",
                    computed_value=computed,
                ))
        elif computed is not None and comp_violations:
            value = None
            source = None
            reasoning = (
                "Computed sum violates form constraints (likely a leaf "
                "extracted on the wrong scale); withheld pending review."
            )
            ctype = (
                "exceeds_form_max"
                if any("exceeds" in v for v in comp_violations)
                else "invalid_value"
            )
            concerns.append(_concern(
                ctype,
                "; ".join(comp_violations),
                "Sum of extracted sub-items is impossible for this form — "
                "a sub-item was probably documented on a different scale "
                "(e.g., Columbia-style /2 repetition, digit-span lengths).",
                computed_value=computed,
            ))
        else:
            value = None
            source = None
            reasoning = "Neither a documented total nor sub-items were found."

        # Folstein attention protocol advisory
        if (
            test == "MMSE"
            and stype == "attention_calculation"
            and value is None
            and p.get("calculator_notes")
            and "serial7s ignored" in p["calculator_notes"]
        ):
            concerns.append(_concern(
                "protocol_violation",
                "Only Serial 7s documented for Folstein attention; clinic "
                "protocol scores attention from WORLD-backwards only, so "
                "the value stays null.",
                "Flagging so reviewers can confirm WORLD was truly not "
                "administered (vs. missed by extraction).",
            ))

        # Quote grounding
        quote_verified = quote_in_note(p.get("local_context"), note_text)

        # Calculator warnings (mixed instances / duplicate leaves) attach
        # to this test's summary row so they surface exactly once.
        if stype in ("overall", "global"):
            for w in warnings:
                if w.get("test_name") == test:
                    concerns.append(_concern(
                        "other",
                        w["description"],
                        "Raised deterministically by the calculator while "
                        "grouping leaf scores.",
                    ))

        rows.append({
            "test_name": test,
            "score_type": stype,
            "score_value": value,
            "score_max": p["score_max"],
            "visit_time": p.get("visit_time"),
            "local_context": p.get("local_context"),
            "is_current": p.get("is_current"),
            "confidence": (
                None if value is None else ("low" if concerns else "high")
            ),
            "confidence_reasoning": None,
            "value_source": source,
            "value_reasoning": reasoning,
            "quote_verified": quote_verified,
            "verifier_status": "flagged" if concerns else "ok",
            "verifier_concerns": concerns,
        })

    return rows


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _get_row(rows: list[dict], test: str, stype: str) -> dict:
    return next(r for r in rows if r["test_name"] == test and r["score_type"] == stype)


def _worked_example_tests() -> None:
    """Assertions derived from the clinic worked examples and the failure
    modes observed on the development notes."""

    # Example 1: dual-scale repetition "Repeated 2/2 (1/1)" — Call 1 emits
    # the Folstein-scale parenthetical (1/1). Language = 2+1+3+1+0 = 7.
    out = compute_all({
        "leaf_scores": [
            {"test_name": "MMSE", "leaf_score_type": "naming", "score_value": 2, "score_max": 2, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "repetition", "score_value": 1, "score_max": 1, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "three_step_command", "score_value": 3, "score_max": 3, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "read_and_follow", "score_value": 1, "score_max": 1, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "writing", "score_value": 0, "score_max": 1, "is_current": True},
        ],
        "documented_totals": {},
    })
    rows = finalize_rows(out)
    lang = _get_row(rows, "MMSE", "language")
    assert lang["score_value"] == 7 and lang["score_max"] == 8, lang
    assert lang["verifier_status"] == "ok", lang

    # Example 4: Columbia language = 2+3+1+1 = 7/7
    out = compute_all({
        "leaf_scores": [
            {"test_name": "Columbia_MMS", "leaf_score_type": "mms_repetition", "score_value": 2, "score_max": 2, "is_current": True},
            {"test_name": "Columbia_MMS", "leaf_score_type": "mms_three_step", "score_value": 3, "score_max": 3, "is_current": True},
            {"test_name": "Columbia_MMS", "leaf_score_type": "mms_read_and_follow", "score_value": 1, "score_max": 1, "is_current": True},
            {"test_name": "Columbia_MMS", "leaf_score_type": "mms_writing", "score_value": 1, "score_max": 1, "is_current": True},
        ],
        "documented_totals": {},
    })
    lang = _get_row(finalize_rows(out), "Columbia_MMS", "language")
    assert lang["score_value"] == 7 and lang["score_max"] == 7, lang

    # Example 6: construction "2/3 (1/2, 1/1)" — combined Columbia score
    # arrives as a documented total; Folstein pentagon as a leaf.
    out = compute_all({
        "leaf_scores": [
            {"test_name": "Columbia_MMS", "leaf_score_type": "circle_diamond", "score_value": None, "score_max": 1, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "visuoconstruction", "score_value": 1, "score_max": 1, "is_current": True},
        ],
        "documented_totals": {"columbia_mms_construction": 1},
    })
    rows = finalize_rows(out)
    cons = _get_row(rows, "Columbia_MMS", "construction")
    assert cons["score_value"] == 1 and cons["value_source"] == "documented_in_note", cons
    vis = _get_row(rows, "MMSE", "visuoconstruction")
    assert vis["score_value"] == 1, vis

    # Example 8: "unable to spell words forward or in reverse" → world 0/5
    out = compute_all({
        "leaf_scores": [
            {"test_name": "MMSE", "leaf_score_type": "world", "score_value": 0, "score_max": 5, "is_current": True},
        ],
        "documented_totals": {},
    })
    att = _get_row(finalize_rows(out), "MMSE", "attention_calculation")
    assert att["score_value"] == 0, att

    # Bug fix: documented CDR=1.5 (note error) must be withheld + flagged,
    # never reported.
    out = compute_all({
        "leaf_scores": [
            {"test_name": "CDR", "leaf_score_type": "memory", "score_value": 1, "score_max": 3, "is_current": True},
        ],
        "documented_totals": {"cdr_global": 1.5},
    })
    g = _get_row(finalize_rows(out), "CDR", "global")
    assert g["score_value"] is None and g["verifier_status"] == "flagged", g
    assert any(c["concern_type"] == "invalid_value" and c["documented_value"] == 1.5
               for c in g["verifier_concerns"]), g

    # Bug fix: computed language 9 > max 8 must be withheld + flagged.
    out = compute_all({
        "leaf_scores": [
            {"test_name": "MMSE", "leaf_score_type": "naming", "score_value": 2, "score_max": 2, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "repetition", "score_value": 2, "score_max": 2, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "three_step_command", "score_value": 3, "score_max": 3, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "read_and_follow", "score_value": 1, "score_max": 1, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "writing", "score_value": 1, "score_max": 1, "is_current": True},
        ],
        "documented_totals": {},
    })
    lang = _get_row(finalize_rows(out), "MMSE", "language")
    assert lang["score_value"] is None and lang["verifier_status"] == "flagged", lang

    # Bug fix: digit-span lengths are not points.
    out = compute_all({
        "leaf_scores": [
            {"test_name": "Columbia_MMS", "leaf_score_type": "digit_span_forward_length", "score_value": 7, "score_max": None, "is_current": True},
            {"test_name": "Columbia_MMS", "leaf_score_type": "digit_span_backward_length", "score_value": 4, "score_max": None, "is_current": True},
        ],
        "documented_totals": {},
    })
    ds = _get_row(finalize_rows(out), "Columbia_MMS", "digit_span")
    assert ds["score_value"] is None, ds

    # Policy: documented overall wins over disagreeing computed sum, flagged.
    out = compute_all({
        "leaf_scores": [
            {"test_name": "MMSE", "leaf_score_type": "time", "score_value": 5, "score_max": 5, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "place", "score_value": 5, "score_max": 5, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "registration", "score_value": 3, "score_max": 3, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "world", "score_value": 5, "score_max": 5, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "recall", "score_value": 3, "score_max": 3, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "naming", "score_value": 2, "score_max": 2, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "repetition", "score_value": 1, "score_max": 1, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "three_step_command", "score_value": 3, "score_max": 3, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "read_and_follow", "score_value": 1, "score_max": 1, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "writing", "score_value": 1, "score_max": 1, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "visuoconstruction", "score_value": 1, "score_max": 1, "is_current": True},
        ],
        "documented_totals": {"mmse_overall": 27},
    })
    overall = _get_row(finalize_rows(out), "MMSE", "overall")
    assert overall["score_value"] == 27, overall
    assert overall["value_source"] == "documented_in_note", overall
    assert any(c["concern_type"] == "parent_subitem_mismatch" and c["computed_value"] == 30
               for c in overall["verifier_concerns"]), overall

    # Morris fix: memory=1, all secondaries=2 → global must be 2 (old code
    # returned memory).
    g, reason = compute_cdr_global(1, [2, 2, 2, 2, 2])
    assert g == 2, (g, reason)
    # memory=1, secondaries 0.5,0.5,0,0 → majority below memory, tie → 0.5
    g, reason = compute_cdr_global(1, [0.5, 0.5, 0, 0, None])
    assert g == 0.5, (g, reason)
    # memory=0, ≥2 secondaries impaired → 0.5
    g, reason = compute_cdr_global(0, [0.5, 0.5, 0, 0, 0])
    assert g == 0.5, (g, reason)

    # Instance grouping: historical + current must never mix.
    out = compute_all({
        "leaf_scores": [
            {"test_name": "MMSE", "leaf_score_type": "time", "score_value": 5, "score_max": 5, "is_current": True},
            {"test_name": "MMSE", "leaf_score_type": "place", "score_value": 2, "score_max": 5, "is_current": False},
        ],
        "documented_totals": {},
    })
    ori = _get_row(finalize_rows(out), "MMSE", "orientation")
    assert ori["score_value"] == 5, ori  # current-only partial sum
    assert any(c["concern_type"] == "partial_subitems" for c in ori["verifier_concerns"]), ori
    assert out["warnings"], out["warnings"]

    # Quote grounding
    assert quote_in_note("time 5/5", "Orientation:  time   5/5; place 5/5") is True
    assert quote_in_note("totally made up", "Orientation: time 5/5") is False

    print("worked-example + bug-fix assertions: ALL PASSED")


def _self_test() -> None:
    """Quick sanity check on a synthetic note payload."""
    payload = {
        "leaf_scores": [
            # MMSE
            {"test_name": "MMSE", "leaf_score_type": "time", "score_value": 5, "score_max": 5, "is_current": True, "visit_time": "01/15/2025", "local_context": "time 5/5"},
            {"test_name": "MMSE", "leaf_score_type": "place", "score_value": 5, "score_max": 5, "is_current": True, "visit_time": "01/15/2025", "local_context": "place 5/5"},
            {"test_name": "MMSE", "leaf_score_type": "registration", "score_value": 3, "score_max": 3, "is_current": True, "visit_time": "01/15/2025", "local_context": "reg 3/3"},
            {"test_name": "MMSE", "leaf_score_type": "world", "score_value": 4, "score_max": 5, "is_current": True, "visit_time": "01/15/2025", "local_context": "WORLD 4/5"},
            {"test_name": "MMSE", "leaf_score_type": "serial7s", "score_value": 5, "score_max": 5, "is_current": True, "visit_time": "01/15/2025", "local_context": "S7 5/5"},
            {"test_name": "MMSE", "leaf_score_type": "recall", "score_value": 2, "score_max": 3, "is_current": True, "visit_time": "01/15/2025", "local_context": "recall 2/3"},
            {"test_name": "MMSE", "leaf_score_type": "naming", "score_value": 2, "score_max": 2, "is_current": True, "visit_time": "01/15/2025", "local_context": "name 2/2"},
            {"test_name": "MMSE", "leaf_score_type": "repetition", "score_value": 1, "score_max": 1, "is_current": True, "visit_time": "01/15/2025", "local_context": "rep 1/1"},
            {"test_name": "MMSE", "leaf_score_type": "three_step_command", "score_value": 3, "score_max": 3, "is_current": True, "visit_time": "01/15/2025", "local_context": "3-step 3/3"},
            {"test_name": "MMSE", "leaf_score_type": "read_and_follow", "score_value": 1, "score_max": 1, "is_current": True, "visit_time": "01/15/2025", "local_context": "read 1/1"},
            {"test_name": "MMSE", "leaf_score_type": "writing", "score_value": 1, "score_max": 1, "is_current": True, "visit_time": "01/15/2025", "local_context": "write 1/1"},
            {"test_name": "MMSE", "leaf_score_type": "visuoconstruction", "score_value": 1, "score_max": 1, "is_current": True, "visit_time": "01/15/2025", "local_context": "pentagons 1/1"},
            # CDR — memory 0.5, secondary domains mostly 0 → global stays 0.5
            {"test_name": "CDR", "leaf_score_type": "memory", "score_value": 0.5, "score_max": 3, "is_current": True, "visit_time": "01/15/2025"},
            {"test_name": "CDR", "leaf_score_type": "orientation", "score_value": 0, "score_max": 3, "is_current": True, "visit_time": "01/15/2025"},
            {"test_name": "CDR", "leaf_score_type": "judgment_problem_solving", "score_value": 0.5, "score_max": 3, "is_current": True, "visit_time": "01/15/2025"},
            {"test_name": "CDR", "leaf_score_type": "community_affairs", "score_value": 0, "score_max": 3, "is_current": True, "visit_time": "01/15/2025"},
            {"test_name": "CDR", "leaf_score_type": "home_hobbies", "score_value": 0, "score_max": 3, "is_current": True, "visit_time": "01/15/2025"},
            {"test_name": "CDR", "leaf_score_type": "personal_care", "score_value": 0, "score_max": 3, "is_current": True, "visit_time": "01/15/2025"},
        ],
        "documented_totals": {
            "mmse_overall": 28,
            "mmse_overall_quote": "Folstein 28/30",
            "cdr_global": 0.5,
            "cdr_global_quote": "Global CDR = 0.5",
            "cdr_sum_of_boxes": 1.0,
            "cdr_sum_of_boxes_quote": "CDR-SB 1.0",
        },
    }
    out = compute_all(payload)
    print(f"parents: {len(out['parents'])}  mismatches: {out['summary']['mismatch_count']}")
    for p in out["parents"]:
        flag = "*" if p.get("mismatch_flag") else " "
        print(
            f"  {flag} {p['test_name']:13s} {p['score_type']:24s} "
            f"computed={p['computed_value']}  documented={p['documented_value']}  "
            f"max={p['score_max']}"
        )


if __name__ == "__main__":
    _self_test()
    _worked_example_tests()
