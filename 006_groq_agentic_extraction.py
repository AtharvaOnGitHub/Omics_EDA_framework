"""
006_groq_agentic_extraction.py
================================

Agentic metadata extraction over the hypertension dataset using Groq's
free-tier chat completions API (OpenAI-compatible endpoint).

The free tier's binding constraint is tokens-per-minute (8,000 TPM), not
requests-per-minute, so this script throttles off the x-ratelimit-* response
headers rather than a fixed sleep. Results are checkpointed per row, so an
interrupted run (or one that exhausts the 1,000 requests/day cap) resumes
instead of starting over.

Usage:
    python 006_groq_agentic_extraction.py                      # full run, resumes
    python 006_groq_agentic_extraction.py --limit 5            # test on 5 rows
    python 006_groq_agentic_extraction.py --limit 5 --output /tmp/t.xlsx --checkpoint /tmp/t.jsonl
    python 006_groq_agentic_extraction.py --fresh              # ignore checkpoint, start over
"""

import argparse
import json
import os
import re
import sys
import time

import pandas as pd
import requests
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH   = os.path.join(BASE_DIR, "hypertension_datasets.xlsx")
OUTPUT_PATH  = os.path.join(BASE_DIR, "hypertension_datasets_agented.xlsx")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "hypertension_agented_checkpoint.jsonl")
SHEET        = 0

TITLE_COL    = "title"
DESC_COL     = "description"
KEY_COL      = "accession"   # stable per-row id used for checkpoint/resume

#   export GROQ_API_KEY=... before running; never hardcode it here. An earlier
#   hardcoded key reached this repo's git history and had to be rotated.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL   = "openai/gpt-oss-20b"   # alternatives: "openai/gpt-oss-120b", "qwen/qwen3.8-27b"

#   Groq charges (prompt_tokens + max_tokens) against the rate limit — the
#   reservation, not actual usage. Measured: retry-after was 484s at
#   max_tokens=2000 vs 147s at 700, for identical prompts. So max_tokens must
#   be just above real need (~330 completion tokens at reasoning_effort=low),
#   not generously padded.
MAX_TOKENS       = 500      # measured completions: 234-459. Truncation is retried, so
                            # padding this only burns daily budget.
REASONING_EFFORT = "low"    # gpt-oss burns ~750 reasoning tokens/row on default, ~200 on low
MIN_TOKEN_BUDGET = 1500     # pause when remaining-tokens drops below this
BASE_DELAY       = 1.0      # floor between calls; real pacing comes from the headers
MAX_BACKOFF      = 90.0     # ceiling on any single sleep, so a bad header can't stall the run

# ══════════════════════════════════════════════════════════════════════════════


EXTRACTION_PROMPT = """You are a biomedical data curator. Given a dataset title and description, extract structured metadata and respond ONLY with a valid JSON object — no markdown, no explanation.

Dataset Title: {title}
Dataset Description: {description}

Extract and return this exact JSON schema:
{{
  "contains_scrna_seq": "<Yes | No | Uncertain>",
  "scrna_seq_notes": "<brief note or empty string>",

  "contains_dna_seq": "<Yes | No | Uncertain>",
  "dna_seq_notes": "<brief note or empty string>",

  "contains_other_nonbulk_data": "<Yes | No | Uncertain>",
  "other_nonbulk_data_types": "<comma-separated list of data types, e.g. ATAC-seq, spatial transcriptomics, or empty string>",
  "other_nonbulk_notes": "<brief note or empty string>",

  "organism": "<e.g. Homo sapiens, Mus musculus, or empty string if unknown>",
  "tissue_type": "<e.g. endometrium, peritoneum, ovary, or empty string>",
  "tissue_location": "<e.g. ectopic, eutopic, uterine wall, or empty string>",
  "cell_types": "<comma-separated list of cell types if mentioned, or empty string>",
  "tissue_notes": "<any other relevant tissue/sample context, or empty string>",

  "multimorbidities": "<are any multimorbidities present. e.g. Diabetes, PCOS, Obsesity or No>",
  "age": "<age range of patients. e.g. 18 to 24, 60+>",
  "includes_infants": "<Yes | No | Uncertain>"
}}

Rules:
- Use "Uncertain" only when the text is ambiguous not when information is simply absent (use No / Not specified / empty string).
- For contains_scrna_seq: common indicators are single-cell RNA-seq, scRNA-seq, 10x Genomics (unless explicitly ATAC), Drop-seq, inDrop.
- For contains_dna_seq: common indicators are WGS, WES, exome sequencing, genome sequencing, SNP array, GWAS.
- For other_nonbulk_data: include spatial transcriptomics, ATAC-seq, CUT&RUN, CITE-seq, multiome, single-cell proteomics, imaging-based methods. Bulk RNA-seq alone does NOT qualify.
- List all multimorbidities claimed in the text
"""

EXPECTED_KEYS = [
    "contains_scrna_seq", "scrna_seq_notes",
    "contains_dna_seq", "dna_seq_notes",
    "contains_other_nonbulk_data", "other_nonbulk_data_types", "other_nonbulk_notes",
    "organism", "tissue_type", "tissue_location", "cell_types", "tissue_notes",
    "multimorbidities", "age", "includes_infants",
]

OUTPUT_COLUMN_NAMES = {
    "contains_scrna_seq":          "scRNA-seq Present",
    "scrna_seq_notes":             "scRNA-seq Notes",
    "contains_dna_seq":            "DNA-seq Present",
    "dna_seq_notes":               "DNA-seq Notes",
    "contains_other_nonbulk_data": "Other Non-Bulk Data",
    "other_nonbulk_data_types":    "Other Non-Bulk Types",
    "other_nonbulk_notes":         "Other Non-Bulk Notes",
    "organism":                    "Organism",
    "tissue_type":                 "Tissue Type",
    "tissue_location":             "Tissue Location",
    "cell_types":                  "Cell Types",
    "tissue_notes":                "Tissue Notes",
    "multimorbidities":            "Multimorbidities",
    "age":                         "Age",
    "includes_infants":            "Includes Infants",
}


class RateLimited(Exception):
    def __init__(self, retry_after):
        super().__init__(f"rate limited, retry after {retry_after}s")
        self.retry_after = retry_after


class Offline(Exception):
    """Network is unreachable — abort the run rather than failing rows one by one."""


_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def _parse_duration(val):
    """
    Groq sends durations as plain seconds ('60'), compound ('1h24m57.6s'), or
    milliseconds ('596ms'). 'ms' must be matched before 'm' or a sub-second
    reset is read as minutes.
    """
    if val is None:
        return None
    val = val.strip()
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        pass
    total, found = 0.0, False
    for num, unit in re.findall(r"([0-9]*\.?[0-9]+)\s*(ms|h|m|s)", val):
        total += float(num) * _UNIT_SECONDS[unit]
        found = True
    return total if found else None


class GroqBackend:
    """OpenAI-compatible endpoint. Tracks the rate-limit headers it gets back."""

    def __init__(self, api_key, model):
        self.api_key = api_key
        self.model = model
        self.remaining_tokens = None
        self.reset_tokens = None
        self.remaining_requests = None

    def generate(self, prompt):
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": MAX_TOKENS,
                "reasoning_effort": REASONING_EFFORT,
                "response_format": {"type": "json_object"},
            },
            timeout=90,
        )

        h = r.headers
        self.remaining_tokens = _parse_duration(h.get("x-ratelimit-remaining-tokens"))
        self.reset_tokens = _parse_duration(h.get("x-ratelimit-reset-tokens"))
        self.remaining_requests = _parse_duration(h.get("x-ratelimit-remaining-requests"))

        if r.status_code == 429:
            wait = _parse_duration(h.get("retry-after"))
            if wait is None:
                wait = self.reset_tokens if self.reset_tokens is not None else 30.0
            raise RateLimited(min(wait, MAX_BACKOFF))

        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def throttle(self):
        """Wait out the token bucket before it rejects us, rather than after."""
        if self.remaining_tokens is not None and self.remaining_tokens < MIN_TOKEN_BUDGET:
            reset = self.reset_tokens if self.reset_tokens is not None else 60.0
            wait = min(reset + 1.0, MAX_BACKOFF)
            print(f"    ⏸  token budget low ({self.remaining_tokens:.0f} left) — waiting {wait:.1f}s")
            time.sleep(wait)
        else:
            time.sleep(BASE_DELAY)


def _parse_json(raw):
    cleaned = re.sub(r"```(?:json)?", "", raw or "").strip().strip("`").strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in response:\n{(raw or '')[:400]}")
    return json.loads(match.group())


def _extract_row(backend, title, description, retries=5):
    """
    Returns the extracted dict, or None if it could not be obtained.

    None is never checkpointed, so an unextracted row is retried on the next
    run rather than being frozen as a permanent failure.
    """
    prompt = EXTRACTION_PROMPT.format(
        title=str(title) if pd.notna(title) else "",
        description=str(description) if pd.notna(description) else "",
    )
    for attempt in range(1, retries + 1):
        try:
            result = _parse_json(backend.generate(prompt))
            for key in EXPECTED_KEYS:
                result.setdefault(key, "")
            return result
        except requests.exceptions.ConnectionError as e:
            # Network/DNS failure: the row is fine, the machine is offline.
            print(f"    ✗ Connection failure: {str(e)[:100]}")
            raise Offline() from e
        except RateLimited as e:
            if attempt == retries:
                print(f"    ✗ Still rate limited after {retries} attempts")
                return None
            wait = e.retry_after + 1.0
            print(f"    ⏸  429 — waiting {wait:.0f}s (attempt {attempt}/{retries})")
            time.sleep(wait)
        except Exception as e:
            if attempt == retries:
                print(f"    ✗ Failed after {retries} attempts: {str(e)[:160]}")
                return None
            wait = 2.0 * attempt
            print(f"    ⚠  Attempt {attempt} failed ({str(e)[:120]}). Retrying in {wait}s…")
            time.sleep(wait)
    return None


def _load_checkpoint(path):
    done = {}
    if not os.path.exists(path):
        return done
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[rec["_key"]] = rec["result"]
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def _append_checkpoint(path, key, result):
    with open(path, "a") as fh:
        fh.write(json.dumps({"_key": key, "result": result}) + "\n")
        fh.flush()


_THIN   = Side(style="thin", color="AAAAAA")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_LEFT   = Alignment(horizontal="left",   vertical="center", wrap_text=True)

_FILLS = {
    "yes":       PatternFill("solid", start_color="E2EFDA"),
    "no":        PatternFill("solid", start_color="FCE4D6"),
    "uncertain": PatternFill("solid", start_color="FFF2CC"),
    "error":     PatternFill("solid", start_color="FF9999"),
    "header":    PatternFill("solid", start_color="1F4E79"),
    "subheader": PatternFill("solid", start_color="2E75B6"),
}

_LEFT_ALIGN_COLS = {
    "scRNA-seq Notes", "DNA-seq Notes", "Other Non-Bulk Types", "Other Non-Bulk Notes",
    "Organism", "Cell Types", "Tissue Notes", "Tissue Type", "Tissue Location",
}


def _write_excel(input_df, results, title_col, desc_col, output_path):
    out_df = input_df.copy()
    for key, label in OUTPUT_COLUMN_NAMES.items():
        out_df[label] = [r.get(key, "") for r in results]

    out_df.to_excel(output_path, index=False, engine="openpyxl")

    wb = load_workbook(output_path)
    ws = wb.active

    orig_cols = list(input_df.columns)
    all_cols  = orig_cols + list(OUTPUT_COLUMN_NAMES.values())

    for col_idx, col_name in enumerate(all_cols, 1):
        cell = ws.cell(row=1, column=col_idx)
        is_new = col_name not in orig_cols
        cell.fill      = _FILLS["subheader"] if is_new else _FILLS["header"]
        cell.font      = Font(bold=True, color="FFFFFF", name="Arial", size=10)
        cell.alignment = _CENTER
        cell.border    = _BORDER

    for row_idx in range(2, ws.max_row + 1):
        for col_idx, col_name in enumerate(all_cols, 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font   = Font(name="Arial", size=10)
            cell.border = _BORDER
            if col_name not in orig_cols:
                v = str(cell.value or "").strip().lower()
                if v in _FILLS:
                    cell.fill = _FILLS[v]
                cell.alignment = _LEFT if col_name in _LEFT_ALIGN_COLS else _CENTER
            else:
                cell.alignment = _LEFT

    for col_idx, col_name in enumerate(all_cols, 1):
        col_letter = get_column_letter(col_idx)
        if col_name in (title_col, desc_col):
            ws.column_dimensions[col_letter].width = 40
        elif col_name in _LEFT_ALIGN_COLS:
            ws.column_dimensions[col_letter].width = 28
        elif col_name not in orig_cols:
            ws.column_dimensions[col_letter].width = 18
        else:
            ws.column_dimensions[col_letter].width = 20

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 36
    for i in range(2, ws.max_row + 1):
        ws.row_dimensions[i].height = 55

    wb.save(output_path)


def run_extraction(limit=None, output_path=OUTPUT_PATH, checkpoint_path=CHECKPOINT_PATH,
                   model=GROQ_MODEL, fresh=False):
    df = pd.read_excel(INPUT_PATH, sheet_name=SHEET, dtype=str).fillna("")
    print(f"📄  Loaded {len(df)} rows × {len(df.columns)} cols from '{INPUT_PATH}'")

    if TITLE_COL not in df.columns:
        raise ValueError(f"Title column '{TITLE_COL}' not found. Available: {list(df.columns)}")
    if DESC_COL not in df.columns:
        raise ValueError(f"Description column '{DESC_COL}' not found. Available: {list(df.columns)}")
    title_col, desc_col = TITLE_COL, DESC_COL
    print(f"🔍  Title col: '{title_col}'  |  Description col: '{desc_col}'")

    if limit:
        df = df.head(limit)
        print(f"⚡  limit={limit}: processing first {limit} rows only")

    if fresh and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"🗑   Removed checkpoint {checkpoint_path}")

    done = _load_checkpoint(checkpoint_path)
    if done:
        print(f"♻️   Checkpoint: {len(done)} row(s) already extracted — resuming")

    if not GROQ_API_KEY:
        raise ValueError("Set GROQ_API_KEY as an env var.")
    backend = GroqBackend(GROQ_API_KEY, model)
    print(f"🟠  Backend: Groq ({model})  reasoning_effort={REASONING_EFFORT}  max_tokens={MAX_TOKENS}")
    print(f"    Free tier: 1,000 req/day & 8,000 tokens/min — pacing off response headers")

    total = len(df)
    todo = sum(1 for _, row in df.iterrows()
               if (row[KEY_COL] if KEY_COL in df.columns else str(_)) not in done)
    print(f"⏱   {todo} row(s) to call (~960 tokens each ≈ {todo * 960 / 8000:.0f} min at 8k TPM)\n")

    results = []
    for i, (idx, row) in enumerate(df.iterrows(), 1):
        key = row[KEY_COL] if KEY_COL in df.columns else str(idx)

        if key in done:
            results.append(done[key])
            continue

        print(f"  [{i}/{total}] {key}  {str(row[title_col])[:70]!r}")
        try:
            result = _extract_row(backend, row[title_col], row[desc_col])
        except Offline:
            print(f"\n🛑  Network unreachable. Stopping with {len(results)} row(s) done; "
                  f"rerun once you're back online to resume.")
            break

        if result is None:
            # Not checkpointed, so the next run retries this row.
            print(f"    ↷  skipped for now — will retry on next run")
            break

        results.append(result)
        _append_checkpoint(checkpoint_path, key, result)

        if backend.remaining_requests is not None and backend.remaining_requests < 5:
            print(f"\n🛑  Daily request quota nearly exhausted "
                  f"({backend.remaining_requests:.0f} left). Stopping — rerun tomorrow to resume.")
            break

        if i < total:
            backend.throttle()

    # Only write Excel for a complete pass; a partial run keeps its checkpoint.
    if len(results) == total:
        _write_excel(df, results, title_col, desc_col, output_path)
        print(f"\n✅  Saved → {output_path}")
    else:
        print(f"\n⚠️   Partial run ({len(results)}/{total}). Checkpoint kept at {checkpoint_path}; "
              f"rerun to resume. Excel not written.")

    results_df = pd.DataFrame(results)[EXPECTED_KEYS].rename(columns=OUTPUT_COLUMN_NAMES)
    return df.head(len(results)), results_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="process only the first N rows")
    ap.add_argument("--output", default=OUTPUT_PATH, help="output .xlsx path")
    ap.add_argument("--checkpoint", default=CHECKPOINT_PATH, help="checkpoint .jsonl path")
    ap.add_argument("--model", default=GROQ_MODEL)
    ap.add_argument("--fresh", action="store_true", help="delete checkpoint and start over")
    args = ap.parse_args()

    input_df, results_df = run_extraction(
        limit=args.limit, output_path=args.output,
        checkpoint_path=args.checkpoint, model=args.model, fresh=args.fresh,
    )

    print("\n📊  Extraction summary\n" + "─" * 50)
    for col in ["scRNA-seq Present", "DNA-seq Present", "Other Non-Bulk Data",
                "Multimorbidities", "Includes Infants"]:
        print(f"\n  {col}:")
        for val, cnt in results_df[col].value_counts().items():
            print(f"    {str(val)[:40]:<42} {cnt}")
