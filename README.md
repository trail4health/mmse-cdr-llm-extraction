# MMSE / Columbia mMMS / CDR extraction from clinical notes

Code for the paper *An Auditable, Rubric-Grounded Three-Stage LLM Framework for
Multilevel Reconstruction of Cognitive Assessments from Clinical Notes*.

The pipeline extracts the **Folstein MMSE (/30)**, **Columbia modified MMS
(mMMS, /57)** and **Clinical Dementia Rating (CDR)** from free-text
dementia-clinic notes. LLMs read the note. A deterministic Python calculator
does all of the arithmetic.

This repository holds:

- the three-stage pipeline and its prompts (`pipeline/`)
- the deterministic score calculator (`pipeline/compute_totals.py`)
- the single-prompt comparison arm (`pipeline/run_single_prompt.py`)
- the statistical analysis behind the paper's accuracy/cost table and figure
  (`analysis/evaluate.py`)

The clinical notes and reference labels are protected health information and
are **not** included. `examples/synthetic_notes.json` holds two synthetic notes
that show the input format.

## How it works

```
note text
   │
   ▼
Stage 1  LLM extractor   leaf sub-items only (orientation-time, naming, each CDR
                         box, ...) plus any totals the note documents; no arithmetic
   │
   ▼
Stage 2  LLM reviewer    applies the clinic's documentation conventions
                         (dual-scale notation, narrative full credit, ...) and
                         corrects, adds or removes Stage 1 leaves
   │
   ▼
Stage 3  Calculator      compute_totals.py, no LLM: sums leaves into domain and
                         total scores, applies the Folstein attention rule and the
                         CDR global algorithm (Morris 1993), reconciles against
                         documented totals, withholds out-of-range values
   │
   ▼
25 fields per note: MMSE total + 6 domains, mMMS total + 9 domains,
CDR global, CDR sum of boxes, 6 CDR boxes
```

Each output record stores both the extractor + calculator rows
(`initial_cognitive_scores`) and the extractor + reviewer + calculator rows
(`cognitive_scores`), plus the raw output of each stage for auditing.

## Repository layout

| Path | Purpose |
|------|---------|
| `pipeline/run_pipeline.py` | Runs the three stages over a batch of notes |
| `pipeline/prompts.py` | Extractor and reviewer prompts (`python pipeline/prompts.py stock` prints them) |
| `pipeline/compute_totals.py` | Deterministic calculator (`python pipeline/compute_totals.py` runs its self-tests) |
| `pipeline/llm_clients.py` | Model configs and provider calls (OpenAI, Amazon Bedrock) |
| `pipeline/run_single_prompt.py` | Single-prompt comparison arm |
| `analysis/evaluate.py` | Field-level accuracy, note-level bootstrap 95% CIs, error types, cost; writes the table (CSV/XLSX/LaTeX) and figure |
| `examples/synthetic_notes.json` | Synthetic input example |

## Setup

Python 3.10+ (the paper used 3.13).

```bash
pip install -r requirements.txt
cp .env.example .env      # add your OpenAI key and/or AWS settings
```

## Running

```bash
# Three-stage pipeline (defaults to the synthetic notes; writes to results/)
python pipeline/run_pipeline.py --config gpt-5-mini-tuned

# Your own notes
python pipeline/run_pipeline.py --config gpt-5-mini-tuned \
    --input my_notes.json --output results/my_run.json --workers 4

# Bedrock models
python pipeline/run_pipeline.py --config claude-sonnet-bedrock --aws-profile <profile>
python pipeline/run_pipeline.py --config gemma-3-27b-bedrock-noexample --aws-profile <profile>

# Single-prompt arm
python pipeline/run_single_prompt.py                      # GPT-5 mini
python pipeline/run_single_prompt.py --config claude-sonnet-bedrock
```

Input is `{"results": [{"note_id": ..., "note_text": ...}, ...]}`; other
identifier fields are passed through.

### Model configurations used in the paper

| Model | Config | Settings |
|-------|--------|----------|
| GPT-5 mini | `gpt-5-mini-tuned` | OpenAI Responses API, reasoning effort medium, verbosity low, fixed seed key |
| Claude Sonnet 4.6 | `claude-sonnet-bedrock` | Amazon Bedrock, effort medium |
| Gemma 3 27B IT | `gemma-3-27b-bedrock-noexample` | Amazon Bedrock, temperature 0; prompts with the sample-answer numbers replaced by placeholders |

Other configs in `llm_clients.py` are exploratory and were not used for the
paper's results.

## Reproducing the paper's table and figure

`analysis/evaluate.py` needs the reference-label workbook and the run files,
which cannot be shared:

```bash
python analysis/evaluate.py \
    --gold data/reference_labels.xlsx \
    --graded-run data/first_pass_extraction.json \
    --runs-dir results --out figures
```

The `ARMS` table at the top of the script lists the run file for each model ×
pipeline arm. Point it at your own runs to evaluate on your own labeled notes.
Accuracy is the share of labeled fields where the model value matches the
reference (a "no score" label matched by a blank counts as correct). 95% CIs
come from a note-level bootstrap (2,000 resamples, seed 20261120). Cost is the
recorded tokens × on-demand list prices (checked 2026-11-20).

## Adapting to another site

The extractor prompt holds only generic instructions, an audit rubric and the
structure of the scoring forms. All site-specific documentation conventions
live in the **CLINIC CONVENTIONS** section of the reviewer prompt in
`pipeline/prompts.py`. Replace that section with your own site's conventions.
The calculator does not need to change.

## License

Released under the MIT License. See [LICENSE](LICENSE).
