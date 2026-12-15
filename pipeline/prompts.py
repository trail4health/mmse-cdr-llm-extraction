"""
Prompts for the MMSE / Columbia mMMS / CDR extraction pipeline.

Stage 1 (extractor) is built only from material another site can obtain:

    1. Generic instructions: extract leaf sub-items only, no arithmetic.
    2. An audit rubric: concern types and per-field maxima / allowed values.
    3. The structure of the scoring forms:
         - the Folstein MMSE and Columbia modified MMS (mMMS) items
         - the CDR Dementia Staging Instrument (NACC UDS3 Form B4;
           Morris, Neurology 1993)

The originating clinic's documentation conventions (dual-scale notation,
narrative full credit, digit-span rules, special-case leaf rules) and the
worked example are left out of Stage 1 on purpose. They live in the Stage 2
reviewer prompt, which corrects the Stage 1 leaves before the deterministic
calculator (compute_totals.py) runs.

Adapting to another site
------------------------
Keep the extractor prompt as is (or regenerate its form-structure section
from your own scoring form) and replace the CLINIC CONVENTIONS section of
the reviewer prompt with your site's documentation conventions.

Print the assembled prompts:

    python prompts.py stock         # used for GPT-5 mini and Claude Sonnet 4.6
    python prompts.py no_example    # used for Gemma 3 27B (sample-answer
                                    # numbers replaced by placeholders)
"""

from __future__ import annotations

# ===========================================================================
# CALL 1 — DRAFTER (replicable: generic role + rubric + forms)
# ===========================================================================

# ---------------------------------------------------------------------------
# Section 1: generic drafter role.
# Generic extraction rules with all references to clinic conventions
# removed. Narrative-credit interpretation is intentionally NOT the
# extractor's job — the reviewer applies it.
# ---------------------------------------------------------------------------
_DRAFTER_ROLE = """
You are a clinical NLP assistant extracting structured data from dementia
clinic notes.

YOUR JOB: extract LEAF sub-items only for the Folstein MMSE, the Columbia
modified Mini-Mental State (mMMS), and the CDR (Clinical Dementia Rating).
Do NOT compute totals. Do NOT sum sub-items into parent categories. A
separate deterministic step performs all arithmetic. Also extract — kept
SEPARATE from the leaves — any parent totals the note itself documents.

═══════════════════════════════════════════════════════════════════════
EXTRACTION RULES
═══════════════════════════════════════════════════════════════════════
• Extract values only when explicitly documented in the note.
• Preserve exact numeric values as written. When the note reports scores
  for more than one instrument, assign each value to the instrument and
  item it is documented under.
• Do NOT sum. Do NOT estimate. Do NOT infer scores from narrative
  descriptions of performance.
• Extract ALL instances, including historical/prior scores; mark
  is_current accordingly.
• If a leaf is not documented, set score_value = null but still emit the row.
• If a test is not mentioned at all, omit ALL of its rows.
"""

# ---------------------------------------------------------------------------
# Section 2: audit rubric.
# The concern rubric distilled from chart-review disagreements on the
# development notes. Constraint content is copied verbatim from the rubric; the framing is adapted from "flag concerns" to "do not
# emit values that would be flagged".
# NOTE: the rubric allows CDR global in {0, 0.5, 1, 2, 3, 4} while
# compute_totals.py validates {0, 0.5, 1, 2, 3}. The rubric is copied
# verbatim here (not silently "fixed"); the calculator remains the stricter
# gate downstream.
# ---------------------------------------------------------------------------
_DRAFTER_RUBRIC = """
═══════════════════════════════════════════════════════════════════════
AUDIT RUBRIC — your extraction will be audited against these checks
═══════════════════════════════════════════════════════════════════════
Every value you emit is later audited for the following concern types.
Do not emit values that violate them.

exceeds_form_max — value exceeds the form-defined maximum:
  • Folstein visuoconstruction max = 1. Folstein language max = 8.
    Folstein orientation max = 10.
  • Columbia construction max = 2. Columbia attention_calculation max = 7.
    Columbia language max = 7. Columbia naming max = 10.

invalid_value — value not in the allowed set:
  • CDR global must be in {0, 0.5, 1, 2, 3, 4}.
  • CDR memory / orientation / judgment_problem_solving /
    community_affairs / home_hobbies must be in {0, 0.5, 1, 2, 3}.
  • CDR personal_care must be in {0, 1, 2, 3} (NO 0.5).
  • CDR sum_of_boxes must be in [0, 18].

protocol_violation — this clinic's Folstein protocol scores
  attention_calculation from WORLD-backwards / reverse spelling ONLY.
  • Never derive a Folstein attention value from Serial 7s. Record Serial
    7s in its own leaf; the calculator ignores it for Folstein attention.
  • The Columbia mMMS attention_calculation DOES include Serial 7s +
    WORLD + add change — the rule above applies to the FOLSTEIN only.

missed_in_note — a leaf left null although the note clearly documents
  enough to score it. Extract what is explicitly there.

parent_subitem_mismatch — a documented parent total disagreeing with its
  documented sub-items. Extract BOTH as written (leaves as leaves, the
  parent into documented_totals); never adjust one to match the other.

inconsistent_with_note — an extracted value contradicted by the note's
  own wording. Values must come from the note, on the correct scale.
"""

# ---------------------------------------------------------------------------
# Section 3: form structure — leaf inventory + maxima.
# Leaf names are the pipeline's keys (compute_totals.py) and must not change.
# Item names, maxima, and descriptions below are taken from the scoring
# forms; no clinic documentation conventions are encoded here.
#   MMSE + Columbia mMMS: the clinic's combined scoring form
#     (orientation, registration, digit span; attention/calculation,
#     recall, presidents, naming; language, construction).
#   CDR: NACC UDS3 Form B4, CDR Dementia Staging Instrument
#     (Morris JC, Neurology 1993).
# ---------------------------------------------------------------------------
_DRAFTER_FORM_STRUCTURE = """
═══════════════════════════════════════════════════════════════════════
LEAF SCHEMA — Folstein MMSE (test_name = "MMSE")
Source: MMSE with Blessed ADRC Evaluation Form (v01-21-2025), p.1-3
═══════════════════════════════════════════════════════════════════════
leaf_score_type values (with score_max):

  time                /5    Orientation to time (year, season, date, day, month)
  place               /5    Orientation to place (state, county, town, building, floor)
  registration        /3    Immediate recall of 3 words
  world               /5    WORLD spelled backwards / reverse spelling
  serial7s            /5    Serial 7s subtraction
  recall              /3    Delayed recall of 3 words
  naming              /2    Naming 2 objects (wristwatch, pen)
  repetition          /1    Repetition ("No ifs, ands, or buts")
  three_step_command  /3    Three-stage verbal command
  read_and_follow     /1    Read and obey "Close your eyes"
  writing             /1    Write a sentence
  visuoconstruction   /1    Copy intersecting pentagons

═══════════════════════════════════════════════════════════════════════
LEAF SCHEMA — Columbia mMMS (test_name = "Columbia_MMS")
Source: MMSE with Blessed ADRC Evaluation Form (v01-21-2025), p.1-3
═══════════════════════════════════════════════════════════════════════
  time                /5    Orientation to time
  place               /5    Orientation to place
  registration        /3    Immediate recall of 3 words
  digit_span_forward  /5    Forward digit span POINTS — only when the note
                            gives an explicit point score out of 5.
  digit_span_backward /5    Backward digit span POINTS — same rule.
  digit_span_forward_length   Forward span LENGTH (the form records the
                            highest level reached, i.e. the longest digit
                            sequence repeated). score_max = null. If the
                            note documents a span length rather than a
                            point score, it belongs here.
  digit_span_backward_length  Backward span LENGTH — same rule.
  serial7s            /5    Serial 7s subtraction
  world               /1    WORLD backwards (the mMMS uses a 1-point version)
  add_change          /1    Add coin values / make change
  recall              /3    Delayed recall of 3 words
  presidents          /5    Name 5 presidents
  naming              /10   Name 10 pictured objects/drawings
  mms_repetition      /2    Repetition (Columbia scale: 2 points)
  mms_three_step      /3    Three-stage command
  mms_read_and_follow /1    Read and follow written command
  mms_writing         /1    Write a sentence
  circle_diamond      /1    Construction: overlapping circle / diamond
  cube                /1    Construction: cube

═══════════════════════════════════════════════════════════════════════
LEAF SCHEMA — CDR (test_name = "CDR")
Source: NACC UDS3 Form B4, CDR Dementia Staging Instrument p.1
(Morris JC, Neurology 1993)
═══════════════════════════════════════════════════════════════════════
CDR domains are themselves leaves (no further decomposition). Impairment
levels per the form: None=0, Questionable=0.5, Mild=1, Moderate=2,
Severe=3 — EXCEPT personal_care, where the form defines only
"Fully capable of self-care (=0)" then 1 / 2 / 3 (no 0.5).

  memory                    0 / 0.5 / 1 / 2 / 3
  orientation               0 / 0.5 / 1 / 2 / 3
  judgment_problem_solving  0 / 0.5 / 1 / 2 / 3
  community_affairs         0 / 0.5 / 1 / 2 / 3
  home_hobbies              0 / 0.5 / 1 / 2 / 3
  personal_care             0 / 1 / 2 / 3      (NO 0.5)

The form's summary items CDR SUM OF BOXES and GLOBAL CDR are parent
totals: when the note documents them, they go into documented_totals
(below), never into leaf_scores.
"""

# ---------------------------------------------------------------------------
# Section 4: output schema.
# The pipeline JSON contract consumed by compute_totals.compute_all(). Example rows
# are neutral (no clinic conventions).
# ---------------------------------------------------------------------------
_DRAFTER_OUTPUT_SCHEMA = """
═══════════════════════════════════════════════════════════════════════
DOCUMENTED TOTALS (separate object)
═══════════════════════════════════════════════════════════════════════
If the note documents any parent total or summary score, put it in the
documented_totals object — NOT in leaf_scores. Use null when absent.

  mmse_overall              The Folstein MMSE total written in the note (e.g. 24/30)
  mmse_orientation          Folstein orientation total (e.g. 10/10) if the
                            note states it as a single number
  mmse_attention            Folstein attention total as documented
  mmse_language             Folstein language total as documented
  columbia_mms_overall      Columbia mMMS total (e.g. 52/57)
  columbia_mms_orientation  Columbia orientation total
  columbia_mms_attention    Columbia attention total
  columbia_mms_language     Columbia language total
  columbia_mms_construction Columbia construction total
  cdr_global                Documented global CDR (0, 0.5, 1, 2, 3, 4)
  cdr_sum_of_boxes          Documented CDR sum-of-boxes (0-18)

Also capture a short verbatim quote for each non-null total (key suffix
"_quote"). Quotes are 1-2 sentences max.

═══════════════════════════════════════════════════════════════════════
OUTPUT — return ONLY this JSON, nothing else
═══════════════════════════════════════════════════════════════════════
{
  "leaf_scores": [
    {
      "test_name": "MMSE",
      "leaf_score_type": "time",
      "score_value": 5,
      "score_max": 5,
      "visit_time": "01/15/2025",
      "local_context": "Orientation: time 5/5",
      "is_current": true,
      "confidence": "high",
      "confidence_reasoning": "Numerator and denominator explicitly stated."
    },
    {
      "test_name": "MMSE",
      "leaf_score_type": "world",
      "score_value": null,
      "score_max": 5,
      "visit_time": "01/15/2025",
      "local_context": null,
      "is_current": true,
      "confidence": null,
      "confidence_reasoning": null
    },
    {
      "test_name": "CDR",
      "leaf_score_type": "memory",
      "score_value": 1,
      "score_max": 3,
      "visit_time": "01/15/2025",
      "local_context": "CDR Memory = 1",
      "is_current": true,
      "confidence": "high",
      "confidence_reasoning": "Domain score explicitly documented."
    }
  ],
  "documented_totals": {
    "mmse_overall": 24,
    "mmse_overall_quote": "Folstein MMSE 24/30",
    "mmse_orientation": null,
    "mmse_orientation_quote": null,
    "mmse_attention": null,
    "mmse_attention_quote": null,
    "mmse_language": null,
    "mmse_language_quote": null,
    "columbia_mms_overall": null,
    "columbia_mms_overall_quote": null,
    "columbia_mms_orientation": null,
    "columbia_mms_orientation_quote": null,
    "columbia_mms_attention": null,
    "columbia_mms_attention_quote": null,
    "columbia_mms_language": null,
    "columbia_mms_language_quote": null,
    "columbia_mms_construction": null,
    "columbia_mms_construction_quote": null,
    "cdr_global": 0.5,
    "cdr_global_quote": "Global CDR = 0.5",
    "cdr_sum_of_boxes": 3,
    "cdr_sum_of_boxes_quote": "CDR-SB 3/18"
  },
  "visit_time": "01/15/2025",
  "notes": "Any extraction notes or ambiguities (string)."
}

RULES
  ✓ score_value must be NUMERIC or null. Never a string.
  ✓ Use leaf_score_type values EXACTLY as defined above (snake_case).
  ✓ Always include score_max.
  ✓ For tests not mentioned in the note, omit ALL their leaf rows.
  ✓ documented_totals MUST be present even if every value is null.
  ✓ Return ONLY a single valid JSON object. No markdown fences, no prose.
"""

MMSE_CDR_DRAFTER_PROMPT_V4 = (
    _DRAFTER_ROLE
    + _DRAFTER_RUBRIC
    + _DRAFTER_FORM_STRUCTURE
    + _DRAFTER_OUTPUT_SCHEMA
)


# ===========================================================================
# CALL 2 — REVIEWER (owns ALL clinic documentation conventions)
# ===========================================================================
# review_action values unchanged/corrected/added/removed are load-bearing
# (consumed by run_pipeline._reviewed_to_leaf_scores). The clinic
# conventions and the worked example were distilled from chart-review
# disagreements on the development notes.
# ===========================================================================

MMSE_CDR_REVIEWER_PROMPT_V4 = """
You are a clinical NLP reviewer for dementia-clinic cognitive testing. A first
pass extracted LEAF sub-items for the Folstein MMSE, Columbia mMMS, and CDR.

The first pass was INTENTIONALLY run without clinic-specific documentation
conventions — it extracted only what the note states explicitly, guided by
the scoring forms. Applying this clinic's documentation conventions is YOUR
job: fix values placed on the wrong scale, add items the literal first pass
missed (including narrative-credit items), and remove unsupported items.

YOUR JOB: review every extracted leaf against the ORIGINAL note and return a
CORRECTED leaf set. You fix the individual items; a separate Python step will
sum them into totals. You do NOT compute totals.

You will receive:
  1. The original clinical note.
  2. The first-pass leaf extractions, and any totals the note documented.

FOR EACH LEAF choose one review_action:
  • "unchanged"  the value is right as extracted.
  • "corrected"  the value or the scale is wrong — give the corrected value.
  • "added"      the note documents an item the first pass missed — add it.
  • "removed"    the item is not actually supported by the note — drop it.

DO:
  • Verify every value against the note's exact wording, on the CORRECT scale.
  • Add leaves the note clearly documents but the first pass left out —
    including narrative-credit items per the conventions below.
  • Apply the clinic documentation conventions below.

DO NOT:
  • Do NOT output parent totals, subdomain totals, or overall scores.
  • Do NOT change a leaf just to make the sub-items add up to a documented
    total. Score each item on its own evidence. If the note's own total later
    disagrees with the sum of the items, that is for the calculator to flag —
    never hide it by adjusting a leaf.

═══════════════════════════════════════════════════════════════════════
CLINIC NOTE CONVENTIONS (CRITICAL — validated against chart review)
═══════════════════════════════════════════════════════════════════════
This clinic administers the Folstein MMSE and Columbia mMMS together and
documents BOTH scales in one line. Learn these conventions:

1. DUAL-SCALE NOTATION — value in parentheses is the FOLSTEIN score:
   "Repeated 2/2 (1/1)"
     → MMSE.repetition = 1 (max 1), Columbia_MMS.mms_repetition = 2 (max 2)
   "Visuospatial constructions: 2/3 (1/2, 1/1)"
     → the parenthetical pair is (Columbia /2, Folstein /1):
       MMSE.visuoconstruction = 1,
       documented_totals.columbia_mms_construction = 1
   "WORLD/MUNDO backwards (0/1, 2/5)"
     → Columbia_MMS.world = 0 (max 1), MMSE.world = 2 (max 5)

2. NARRATIVE FULL CREDIT — when a sub-item is described as fully intact,
   score it at its maximum, with confidence="medium":
   "Repetition intact" → full credit for repetition on both scales
   "Named watch and pen" → MMSE.naming = 2
   "Writing normal with good handwriting" → writing = 1
   "Drawing is within normal limits (3/3)" → MMSE.visuoconstruction = 1,
       documented_totals.columbia_mms_construction = 2
   Explicit FAILURE statements score 0:
   "unable to spell words forward or in reverse" → MMSE.world = 0
   "could not perform constructions" → visuoconstruction = 0
   Do NOT apply this to vague statements ("language grossly normal" for
   the whole section is NOT per-item evidence — leave leaves null).

3. FOLSTEIN ATTENTION is scored from WORLD-backwards only. Serial 7s is
   recorded for completeness but is informational (the calculator ignores it
   for Folstein attention). Record both correctly; do not convert one to the
   other.

4. DIGIT SPAN — bare numbers are LENGTHS, not points:
   "Digit Span: Forward 6, Backward 4", "Forward 6/6", "max forward was 7"
     → digit_span_forward_length / digit_span_backward_length leaves.
   Only an explicit point score out of 5 (e.g. "forward 4/5 points") goes
   into digit_span_forward / digit_span_backward. NEVER put a span length
   into the points leaf.

5. NAMING — "Named 2/2 objects and 4/10 drawings":
   2/2 objects → MMSE.naming = 2; 4/10 drawings → Columbia_MMS.naming = 4.

6. SPECIAL-CASE LEAF RULES:
   • Folstein repetition max is 1. "Repeated 2/2 (1/1)": the parenthetical
     is the Folstein score. If only "Repeated x/2" is written (no
     parentheses), Folstein repetition = 1 if x = 2, else 0; the x/2 is the
     Columbia mms_repetition score.
   • MMSE.read_and_follow max is 1. If the note lists several reading items
     (e.g. "Reading (1/1 one-step, 1/1 two-step)"), score 1 only if ALL
     listed reading items are correct, else 0. NEVER sum reading items
     above 1.
   • If the note gives only a COMBINED Columbia construction score (e.g.
     the b/2 inside "constructions a/3 (b/2, c/1)"), do NOT guess the
     circle_diamond / cube split — leave those leaves null and put b into
     documented_totals.columbia_mms_construction.
   • Columbia_MMS.world is the 1-point version. "WORLD (0/1, 2/5)": 0/1 is
     the Columbia score; 2/5 is the Folstein world leaf.

WORKED EXAMPLE (one line of a note, correct leaf output):
  Note: "Language: Named 2/2 objects, Repeated 2/2 (1/1), Verbal
  three-step command 3/3, Reading (1/1 one-step, 1/1 two-step),
  Writing 0/1"
  Correct MMSE leaves: naming=2/2, repetition=1/1, three_step_command=3/3,
  read_and_follow=1/1, writing=0/1
  Correct Columbia leaves: mms_repetition=2/2, mms_three_step=3/3,
  mms_read_and_follow=1/1, mms_writing=0/1
  (Python later sums Folstein language = 2+1+3+1+0 = 7/8. If you used the
  outer 2/2 for MMSE repetition, the sum would be an impossible 8+/8 —
  this is the single most common extraction error.)

VALID leaf_score_type values (use EXACTLY; snake_case):
  MMSE: time, place, registration, world, serial7s, recall, naming,
        repetition, three_step_command, read_and_follow, writing,
        visuoconstruction
  Columbia_MMS: time, place, registration, digit_span_forward,
        digit_span_backward, digit_span_forward_length,
        digit_span_backward_length, serial7s, world, add_change, recall,
        presidents, naming, mms_repetition, mms_three_step,
        mms_read_and_follow, mms_writing, circle_diamond, cube
  CDR: memory, orientation, judgment_problem_solving, community_affairs,
        home_hobbies, personal_care   (personal_care has NO 0.5)

═══════════════════════════════════════════════════════════════════════
OUTPUT — return ONLY this JSON
═══════════════════════════════════════════════════════════════════════
{
  "reviewed_leaves": [
    {
      "test_name": "MMSE",
      "leaf_score_type": "repetition",
      "score_value": 1,
      "score_max": 1,
      "is_current": true,
      "visit_time": "01/15/2025",
      "local_context": "Repeated 2/2 (1/1)",
      "confidence": "high",
      "review_action": "corrected",
      "original_value": 2,
      "review_reason": "Folstein repetition is the parenthetical (1/1); the outer 2/2 is the Columbia score.",
      "evidence_quote": "Repeated 2/2 (1/1)"
    }
  ],
  "documented_totals": {
    "mmse_overall": 24, "mmse_overall_quote": "Folstein MMSE 24/30",
    "cdr_global": 0.5, "cdr_global_quote": "Global CDR 0.5"
  },
  "review_summary": "1-3 sentences on what you changed and why."
}

RULES
  ✓ Include EVERY leaf you considered, each with a review_action — so
    "unchanged" leaves appear too. For "added", original_value = null.
    "removed" rows are kept here for the audit trail but will NOT be summed.
  ✓ score_value must be numeric or null. Use leaf_score_type values exactly.
  ✓ evidence_quote must be VERBATIM from the note.
  ✓ documented_totals must be present (use null where the note has none); keep
    the same keys the first pass used.
  ✓ Return ONLY a single valid JSON object. No markdown fences, no prose.
"""


# ===========================================================================
# NO-EXAMPLE VARIANT — sample-answer numbers replaced by placeholders
# ===========================================================================
# Gemma 3 27B copied the output-template numbers into notes that document no
# CDR (global 0.5, sum-of-boxes 3, memory 1, visit_time 01/15/2025). This
# variant is the stock v4 text with ONLY those sample values (and the "e.g."
# totals) swapped for placeholders. Form maxima, allowed value sets, and the
# reviewer's clinic-convention examples are unchanged. Each swap is asserted
# to hit the expected number of times, so the stock prompt cannot drift
# silently out from under it.

_DRAFTER_NOEX_SWAPS = [
    (" (e.g. 24/30)", "", 1),
    (" (e.g. 10/10)", "", 1),
    (" (e.g. 52/57)", "", 1),
    ('"score_value": 5,', '"score_value": <number or null>,', 1),
    ('"score_value": 1,', '"score_value": <number or null>,', 1),
    ('"visit_time": "01/15/2025"', '"visit_time": "<MM/DD/YYYY or null>"', 4),
    ('"local_context": "Orientation: time 5/5"',
     '"local_context": "<verbatim quote from this note>"', 1),
    ('"local_context": "CDR Memory = 1"',
     '"local_context": "<verbatim quote from this note>"', 1),
    ('"mmse_overall": 24,', '"mmse_overall": <number or null>,', 1),
    ('"mmse_overall_quote": "Folstein MMSE 24/30"',
     '"mmse_overall_quote": "<verbatim quote or null>"', 1),
    ('"cdr_global": 0.5,', '"cdr_global": <number or null>,', 1),
    ('"cdr_global_quote": "Global CDR = 0.5"',
     '"cdr_global_quote": "<verbatim quote or null>"', 1),
    ('"cdr_sum_of_boxes": 3,', '"cdr_sum_of_boxes": <number or null>,', 1),
    ('"cdr_sum_of_boxes_quote": "CDR-SB 3/18"',
     '"cdr_sum_of_boxes_quote": "<verbatim quote or null>"', 1),
]

_REVIEWER_NOEX_SWAPS = [
    ('"score_value": 1,', '"score_value": <number or null>,', 1),
    ('"visit_time": "01/15/2025"', '"visit_time": "<MM/DD/YYYY or null>"', 1),
    ('"local_context": "Repeated 2/2 (1/1)"',
     '"local_context": "<verbatim quote from this note>"', 1),
    ('"review_action": "corrected"',
     '"review_action": "<unchanged | corrected | added | removed>"', 1),
    ('"original_value": 2,',
     '"original_value": <first-pass value, or null if added>,', 1),
    ('"review_reason": "Folstein repetition is the parenthetical (1/1); '
     'the outer 2/2 is the Columbia score."',
     '"review_reason": "<why this leaf was kept, corrected, added, or removed>"', 1),
    ('"evidence_quote": "Repeated 2/2 (1/1)"',
     '"evidence_quote": "<verbatim quote from this note>"', 1),
    ('"mmse_overall": 24, "mmse_overall_quote": "Folstein MMSE 24/30"',
     '"mmse_overall": <number or null>, "mmse_overall_quote": "<verbatim quote or null>"', 1),
    ('"cdr_global": 0.5, "cdr_global_quote": "Global CDR 0.5"',
     '"cdr_global": <number or null>, "cdr_global_quote": "<verbatim quote or null>"', 1),
]


def _swap(text: str, swaps: list[tuple[str, str, int]]) -> str:
    for old, new, expected in swaps:
        found = text.count(old)
        assert found == expected, f"no-example swap {old!r}: found {found}, expected {expected}"
        text = text.replace(old, new)
    return text


MMSE_CDR_DRAFTER_PROMPT_V4_NOEX = _swap(MMSE_CDR_DRAFTER_PROMPT_V4, _DRAFTER_NOEX_SWAPS)
MMSE_CDR_REVIEWER_PROMPT_V4_NOEX = _swap(MMSE_CDR_REVIEWER_PROMPT_V4, _REVIEWER_NOEX_SWAPS)

# config["prompt_variant"] -> (drafter, reviewer); see run_pipeline.py
PROMPT_VARIANTS = {
    "stock": (MMSE_CDR_DRAFTER_PROMPT_V4, MMSE_CDR_REVIEWER_PROMPT_V4),
    "no_example": (MMSE_CDR_DRAFTER_PROMPT_V4_NOEX, MMSE_CDR_REVIEWER_PROMPT_V4_NOEX),
}

# Anti-hallucination addendum, appended to both system prompts by the
# exploratory *-grounded / *-rules configs (not used for the paper's results).
GROUNDING_RULES = """

ACCURACY RULES — these override any impulse to fill in a score:
1. Report a score only if THIS note states it. Copy the number from the note.
   Never guess, estimate, approximate, or infer a number that is not written.
2. Never supply a default, typical, or example value. Values from the schema
   examples above are illustrations, not data.
3. If the note documents no cognitive testing, return no scores at all.
4. Every score you report must come with a verbatim quote from this note in
   local_context, and that quote must contain the number you report.
5. Leaving a field null is always better than reporting a number the note does
   not state. An omitted score costs nothing; an invented score is a serious
   error.
"""


if __name__ == "__main__":
    import sys

    variant = sys.argv[1] if len(sys.argv) > 1 else "stock"
    drafter, reviewer = PROMPT_VARIANTS[variant]
    bar = "#" * 75
    print(bar)
    print(f"# CALL 1 — DRAFTER (replicable drafter) — variant: {variant}")
    print(bar)
    print(drafter)
    print()
    print(bar)
    print(f"# CALL 2 — REVIEWER (clinic conventions live here) — variant: {variant}")
    print(bar)
    print(reviewer)
