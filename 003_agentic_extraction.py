"""
GEO Metadata Extractor  —  3-Level Pipeline
============================================
Extracts metadata from GEO Series IDs using three escalating strategies:

  Level 1 — Structured GEO metadata fields (always available, no LLM)
  Level 2 — LLM extraction from GEO free-text fields (summary / overall_design)
  Level 3 — PubMed abstract fetching + LLM extraction (most detail, needs PMID)

Each extracted field has a companion `<field>_source` column that records
which level found the value (L1/L2/L3), so you can audit confidence downstream.

Usage:
    import pandas as pd
    from geo_extractor import extract_geo_metadata

    df = pd.read_csv("your_file.csv")   # must have an "ID" column

    # Full pipeline (all three levels):
    results = extract_geo_metadata(df)

    # Level 1 + 2 only (no PubMed fetch, faster):
    results = extract_geo_metadata(df, enable_l3=False)

    # Level 1 only (no LLM, fully offline after GEO download):
    results = extract_geo_metadata(df, enable_l2=False, enable_l3=False)

    results.to_csv("geo_metadata.csv", index=False)

Requirements:
    pip install GEOparse pandas requests anthropic

Environment:
    ANTHROPIC_API_KEY must be set for Level 2 and Level 3 extraction.
"""

import re
import json
import time
import logging
import requests
import pandas as pd
import GEOparse
import anthropic

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Anthropic client — lazily initialised
# ---------------------------------------------------------------------------
_anthropic_client = None

def _get_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env
    return _anthropic_client


# ===========================================================================
# LEVEL 1 — Structured / deterministic extraction helpers
# ===========================================================================

def _safe_get(metadata: dict, key: str) -> str:
    """Return first value of a metadata list-key, or empty string."""
    val = metadata.get(key, [])
    return val[0].strip() if val else ""


def _join(metadata: dict, key: str) -> str:
    """Return all values of a metadata list-key joined by ' | '."""
    return " | ".join(v.strip() for v in metadata.get(key, []))


def _detect_dataset_type(series_type: str, platform_title: str, title: str, summary: str) -> str:
    """
    Infer dataset type from series_type and free-text keyword scanning.
    GEO's series_type distinguishes array vs sequencing but NOT bulk vs single-cell;
    we resolve that by checking platform/title/summary keywords.
    """
    combined = " ".join([series_type, platform_title, title, summary]).lower()

    if any(kw in combined for kw in [
        "single cell", "single-cell", "scrna", "sc-rna",
        "10x genomics", "drop-seq", "smart-seq", "snrna", "sn-rna"
    ]):
        return "Single-cell ATAC-seq" if "atac" in combined else "Single-cell RNA-seq"

    if "array" in series_type.lower() or "microarray" in combined:
        return "Bulk Microarray"

    if any(kw in combined for kw in [
        "rna-seq", "rnaseq", "high throughput sequencing", "mrna sequencing"
    ]):
        return "Bulk RNA-seq"

    if "methylat" in combined or "bisulfite" in combined:
        return "DNA Methylation"
    if "chip-seq" in combined or "chip seq" in combined:
        return "ChIP-seq"
    if "atac-seq" in combined or "atac seq" in combined:
        return "ATAC-seq"

    return series_type if series_type else "Unknown"


def _parse_characteristics(gsms: dict) -> dict:
    """
    Aggregate all characteristics_ch1 key:value pairs across every sample.
    Returns {lowercase_key: [values_across_all_samples]}.
    """
    agg = {}
    for gsm in gsms.values():
        for item in gsm.metadata.get("characteristics_ch1", []):
            if ":" in item:
                key, _, value = item.partition(":")
                agg.setdefault(key.strip().lower(), []).append(value.strip())
    return agg


def _extract_ages_l1(chars: dict) -> str:
    """Scan age-related characteristic keys; return min–max range string."""
    age_keys = [k for k in chars if any(w in k for w in ["age", "years", "yr"])]
    ages = []
    for k in age_keys:
        for v in chars[k]:
            ages.extend(float(n) for n in re.findall(r"\d+\.?\d*", v))
    if not ages:
        return ""
    ages = sorted(ages)
    return str(int(ages[0])) if len(ages) == 1 else f"{int(ages[0])}–{int(ages[-1])}"


def _extract_disease_groups_l1(chars: dict) -> tuple[str, str]:
    """
    Count control vs disease samples from group/status/condition characteristics.
    Returns (n_control, n_disease) as strings; empty strings if undetermined.
    """
    group_keys = [k for k in chars if any(w in k for w in [
        "disease", "condition", "group", "status", "diagnosis", "subject", "tissue type"
    ])]
    control_terms = {"normal", "control", "healthy", "non-disease", "nd", "ctrl"}
    disease_terms = {"endometriosis", "case", "disease", "affected", "patient", "endo"}

    n_ctrl, n_dis = 0, 0
    for k in group_keys:
        for v in chars[k]:
            vl = v.lower()
            if any(t in vl for t in control_terms):
                n_ctrl += 1
            elif any(t in vl for t in disease_terms):
                n_dis += 1

    return ("", "") if n_ctrl + n_dis == 0 else (str(n_ctrl), str(n_dis))


def _extract_collection_l1(chars: dict, source_names: list) -> str:
    """Extract tissue source and collection method from sample characteristics."""
    tissue_keys = [k for k in chars if any(w in k for w in [
        "tissue", "source", "organ", "cell type", "cell line", "sample type", "material"
    ])]
    collection_keys = [k for k in chars if any(w in k for w in [
        "collection", "method", "biopsy", "surgery", "laparoscop"
    ])]
    parts = []
    for k in tissue_keys + collection_keys:
        unique_vals = list(dict.fromkeys(chars[k]))
        parts.append(f"{k}: {', '.join(unique_vals[:5])}")
    unique_sources = list(dict.fromkeys(source_names))[:5]
    if unique_sources:
        parts.append(f"source_name: {', '.join(unique_sources)}")
    return " | ".join(parts) if parts else ""


def _extract_outcome_l1(chars: dict, summary: str, overall_design: str) -> str:
    """
    Extract outcome variable from outcome-related characteristics keys
    and from regex scanning of GEO summary / overall_design text.
    """
    outcome_keys = [k for k in chars if any(w in k for w in [
        "outcome", "stage", "grade", "score", "severity", "response",
        "treatment", "time", "survival", "recurrence"
    ])]
    found = []
    for k in outcome_keys:
        unique_vals = list(dict.fromkeys(chars[k]))
        found.append(f"{k}: {', '.join(unique_vals[:5])}")

    # Regex scan for endometriosis stage mentions
    stage_pattern = re.compile(
        r"(stage[s]?\s*(i{1,3}v?|1|2|3|4)|revised american fertility society|r-afs|rasrm|asrm)",
        re.IGNORECASE
    )
    for text in [overall_design, summary]:
        for match in stage_pattern.findall(text):
            found.append(f"stage (regex): {match[0]}")

    return " | ".join(dict.fromkeys(found)) if found else ""   # deduplicate


def _fetch_platform_title(platform_id: str) -> str:
    """Fetch the platform title from NCBI E-Utils."""
    if not platform_id:
        return ""
    try:
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=gds&term={platform_id}[ACCN]&retmode=json"
        )
        data = requests.get(url, timeout=15).json()
        uids = data.get("result", {}).get("uids", [])
        if uids:
            return data["result"][uids[0]].get("title", "")
    except Exception:
        pass
    return ""


# ===========================================================================
# LEVEL 2 — LLM extraction from GEO free-text (summary + overall_design)
# ===========================================================================

_L2_SYSTEM = """You are a biomedical data extraction assistant specialising in GEO datasets.
You will receive the title, summary, and overall_design text of a GEO record.
Extract the fields below. Return null for anything you cannot find with confidence.
Respond ONLY with a valid JSON object — no preamble, no markdown code fences.

Required JSON schema:
{
  "endo_stage":        "Stage of endometriosis mentioned (I/II/III/IV, mixed, rASRM, etc.) — null if absent",
  "age_range":         "Age range of patients, e.g. '22-45' or '34.2 ± 6.1' — null if absent",
  "n_control":         "Number of control/healthy samples or subjects — null if absent",
  "n_disease":         "Number of disease/endometriosis samples or subjects — null if absent",
  "collection_method": "How/where samples were collected (tissue type, surgical method, etc.) — null if absent",
  "outcome_variable":  "Primary outcome or variable measured — null if absent",
  "dataset_type":      "Transcriptomics technology (Bulk Microarray / Bulk RNA-seq / Single-cell RNA-seq / etc.) — null if unclear",
  "notes":             "Any other clinically relevant detail not captured above — null if none"
}"""


def _llm_extract_geo_freetext(title: str, summary: str, overall_design: str) -> dict:
    """
    Level 2: Use Claude to extract structured fields from GEO free-text.
    Returns a dict; missing values will be None or the string "null".
    """
    user_msg = f"Title: {title}\n\nSummary:\n{summary}\n\nOverall Design:\n{overall_design}"
    try:
        msg = _get_client().messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=_L2_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw = msg.content[0].text.strip()
        raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"  [L2] LLM call failed: {e}")
        return {}


# ===========================================================================
# LEVEL 3 — PubMed abstract fetch + LLM extraction
# ===========================================================================

def _fetch_pubmed_abstract(pmid: str) -> str:
    """Fetch plain-text abstract from NCBI PubMed via E-Utils efetch."""
    if not pmid:
        return ""
    try:
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=pubmed&id={pmid}&rettype=abstract&retmode=text"
        )
        r = requests.get(url, timeout=20)
        return r.text.strip() if r.status_code == 200 else ""
    except Exception as e:
        logger.warning(f"  [L3] PubMed fetch failed for PMID {pmid}: {e}")
        return ""


_L3_SYSTEM = """You are a biomedical data extraction assistant.
You will receive the full text of a PubMed abstract for a study linked to a GEO dataset.
Extract the fields below. Return null for anything not explicitly stated.
Respond ONLY with a valid JSON object — no preamble, no markdown code fences.

Required JSON schema:
{
  "endo_stage":        "Stage of endometriosis in the study (I/II/III/IV, mixed, rASRM, etc.) — null if absent",
  "age_range":         "Age range of patients, e.g. '22-45' or 'mean 34.2 ± 6.1 years' — null if absent",
  "n_control":         "Number of control/healthy subjects — null if absent",
  "n_disease":         "Number of endometriosis/disease subjects — null if absent",
  "collection_method": "Sample collection details (tissue type, anatomical site, surgical approach) — null if absent",
  "outcome_variable":  "Primary outcome or biological question investigated — null if absent",
  "dataset_type":      "Transcriptomics technology used (Bulk Microarray / Bulk RNA-seq / Single-cell RNA-seq / etc.) — null if unclear",
  "key_findings":      "One-sentence summary of the key finding — null if unclear",
  "notes":             "Any other clinically relevant detail not captured above — null if none"
}"""


def _llm_extract_pubmed(abstract: str) -> dict:
    """
    Level 3: Use Claude to extract structured fields from a PubMed abstract.
    Returns a dict; missing values will be None or the string "null".
    """
    if not abstract:
        return {}
    try:
        msg = _get_client().messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=_L3_SYSTEM,
            messages=[{"role": "user", "content": f"Abstract:\n{abstract}"}],
        )
        raw = msg.content[0].text.strip()
        raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"  [L3] LLM call failed: {e}")
        return {}


# ===========================================================================
# Field merging with provenance
# ===========================================================================

def _is_empty(v) -> bool:
    return v is None or str(v).strip().lower() in ("", "null", "none")


def _merge(l1, l2, l3) -> tuple[str, str]:
    """
    Return (best_value, source_label).
    Priority: L3 (PubMed LLM) > L2 (GEO text LLM) > L1 (structured).
    """
    if not _is_empty(l3):
        return str(l3).strip(), "L3 (PubMed)"
    if not _is_empty(l2):
        return str(l2).strip(), "L2 (GEO text)"
    if not _is_empty(l1):
        return str(l1).strip(), "L1 (structured)"
    return "", "not found"


# ===========================================================================
# Core: extract one GEO ID
# ===========================================================================

def extract_single_geo(
    geo_id: str,
    destdir: str = "/tmp/geo_cache",
    enable_l2: bool = True,
    enable_l3: bool = True,
) -> dict:
    """
    Run the full 3-level extraction pipeline for one GEO Series ID.
    Returns a flat dict. Best-effort fields include a `<field>_source` companion.
    """
    result = {
        "ID": geo_id,
        # Always-available fields
        "title": "",
        "summary": "",
        "overall_design": "",
        "pubmed_id": "",
        "submission_date": "",
        "last_update_date": "",
        "organism": "",
        "contact_name": "",
        "contact_institute": "",
        # Best-effort fields + source
        "dataset_type": "",         "dataset_type_source": "",
        "platform_id": "",
        "platform_title": "",
        "sample_size": "",
        "endo_stage": "",           "endo_stage_source": "",
        "age_range": "",            "age_range_source": "",
        "n_control": "",            "n_control_source": "",
        "n_disease": "",            "n_disease_source": "",
        "collection_method": "",    "collection_method_source": "",
        "outcome_variable": "",     "outcome_variable_source": "",
        "key_findings": "",         "key_findings_source": "",
        "llm_notes": "",
        "pubmed_abstract_used": "no",
        "error": "",
    }

    try:
        # ----------------------------------------------------------------
        # L1 — Pull structured GEO metadata
        # ----------------------------------------------------------------
        logger.info(f"  [L1] Downloading GEO record {geo_id}...")
        gse = GEOparse.get_GEO(geo=geo_id, destdir=destdir, silent=True)
        meta = gse.metadata

        result["title"]             = _safe_get(meta, "title")
        result["summary"]           = _safe_get(meta, "summary")
        result["overall_design"]    = _safe_get(meta, "overall_design")
        result["submission_date"]   = _safe_get(meta, "submission_date")
        result["last_update_date"]  = _safe_get(meta, "last_update_date")
        result["organism"]          = _join(meta, "sample_organism")
        result["pubmed_id"]         = _join(meta, "pubmed_id")
        result["contact_name"]      = _safe_get(meta, "contact_name")
        result["contact_institute"] = _safe_get(meta, "contact_institute")

        platform_ids = meta.get("platform_id", [])
        result["platform_id"] = ", ".join(platform_ids)
        if platform_ids:
            result["platform_title"] = _fetch_platform_title(platform_ids[0])
            time.sleep(0.4)   # NCBI rate limit

        series_type = _safe_get(meta, "type")
        l1_dataset_type = _detect_dataset_type(
            series_type, result["platform_title"], result["title"], result["summary"]
        )
        result["sample_size"] = str(len(gse.gsms))

        chars = _parse_characteristics(gse.gsms)
        source_names = [
            gsm.metadata.get("source_name_ch1", [""])[0]
            for gsm in gse.gsms.values()
        ]

        l1_age_range            = _extract_ages_l1(chars)
        l1_n_ctrl, l1_n_dis     = _extract_disease_groups_l1(chars)
        l1_collection           = _extract_collection_l1(chars, source_names)
        l1_outcome              = _extract_outcome_l1(chars, result["summary"], result["overall_design"])

        # ----------------------------------------------------------------
        # L2 — LLM over GEO free-text fields
        # ----------------------------------------------------------------
        l2 = {}
        if enable_l2:
            logger.info(f"  [L2] LLM extraction from GEO free-text for {geo_id}...")
            l2 = _llm_extract_geo_freetext(
                result["title"], result["summary"], result["overall_design"]
            )

        # ----------------------------------------------------------------
        # L3 — Fetch PubMed abstract + LLM extraction
        # ----------------------------------------------------------------
        l3 = {}
        if enable_l3 and result["pubmed_id"]:
            first_pmid = result["pubmed_id"].split(" | ")[0].strip()
            logger.info(f"  [L3] Fetching PubMed abstract for PMID {first_pmid}...")
            abstract = _fetch_pubmed_abstract(first_pmid)
            time.sleep(0.4)
            if abstract:
                logger.info(f"  [L3] LLM extraction from abstract for {geo_id}...")
                l3 = _llm_extract_pubmed(abstract)
                result["pubmed_abstract_used"] = "yes"
            else:
                logger.info(f"  [L3] No abstract found for PMID {first_pmid}.")

        # ----------------------------------------------------------------
        # Merge all three levels — best value wins, source recorded
        # ----------------------------------------------------------------
        result["dataset_type"],      result["dataset_type_source"]      = _merge(l1_dataset_type, l2.get("dataset_type"),      l3.get("dataset_type"))
        result["endo_stage"],        result["endo_stage_source"]        = _merge("",              l2.get("endo_stage"),        l3.get("endo_stage"))
        result["age_range"],         result["age_range_source"]         = _merge(l1_age_range,    l2.get("age_range"),         l3.get("age_range"))
        result["n_control"],         result["n_control_source"]         = _merge(l1_n_ctrl,       l2.get("n_control"),         l3.get("n_control"))
        result["n_disease"],         result["n_disease_source"]         = _merge(l1_n_dis,        l2.get("n_disease"),         l3.get("n_disease"))
        result["collection_method"], result["collection_method_source"] = _merge(l1_collection,   l2.get("collection_method"), l3.get("collection_method"))
        result["outcome_variable"],  result["outcome_variable_source"]  = _merge(l1_outcome,      l2.get("outcome_variable"),  l3.get("outcome_variable"))
        result["key_findings"],      result["key_findings_source"]      = _merge("",              "",                          l3.get("key_findings"))

        # Pool notes from L2 and L3
        notes = [str(v) for v in [l2.get("notes"), l3.get("notes")] if not _is_empty(v)]
        result["llm_notes"] = " | ".join(notes)

    except Exception as e:
        logger.warning(f"Failed to process {geo_id}: {e}")
        result["error"] = str(e)

    return result


# ===========================================================================
# Public API: process a full dataframe
# ===========================================================================

def extract_geo_metadata(
    df: pd.DataFrame,
    id_col: str = "ID",
    destdir: str = "/tmp/geo_cache",
    delay: float = 1.5,
    enable_l2: bool = True,
    enable_l3: bool = True,
) -> pd.DataFrame:
    """
    Extract GEO metadata for every row in df using the 3-level pipeline.

    Parameters
    ----------
    df         : DataFrame with a column of GEO Series IDs.
    id_col     : Name of the GEO ID column (default: "ID").
    destdir    : Directory to cache downloaded SOFT files locally.
    delay      : Seconds between IDs to respect NCBI rate limits.
    enable_l2  : Run Level 2 LLM extraction on GEO free-text (needs API key).
    enable_l3  : Run Level 3 PubMed fetch + LLM extraction (needs API key).

    Returns
    -------
    DataFrame — one row per GEO ID, all extracted metadata columns included.
    Best-effort fields each have a companion `<field>_source` column
    indicating which level (L1/L2/L3) found the value.
    """
    if enable_l2 or enable_l3:
        logger.info("LLM extraction is ON — ensure ANTHROPIC_API_KEY is set.")

    ids = df[id_col].dropna().unique().tolist()
    logger.info(f"Processing {len(ids)} IDs | L2={'on' if enable_l2 else 'off'} | L3={'on' if enable_l3 else 'off'}")

    records = []
    for i, geo_id in enumerate(ids):
        geo_id = str(geo_id).strip()
        logger.info(f"[{i+1}/{len(ids)}] {geo_id}")
        records.append(extract_single_geo(geo_id, destdir=destdir,
                                          enable_l2=enable_l2, enable_l3=enable_l3))
        time.sleep(delay)

    results_df = pd.DataFrame(records)

    ordered_cols = [
        "ID", "title",
        "dataset_type",      "dataset_type_source",
        "platform_id",       "platform_title",
        "sample_size",
        "endo_stage",        "endo_stage_source",
        "n_control",         "n_control_source",
        "n_disease",         "n_disease_source",
        "organism",
        "age_range",         "age_range_source",
        "collection_method", "collection_method_source",
        "outcome_variable",  "outcome_variable_source",
        "key_findings",      "key_findings_source",
        "llm_notes",
        "summary",           "overall_design",
        "pubmed_id",         "pubmed_abstract_used",
        "submission_date",   "last_update_date",
        "contact_name",      "contact_institute",
        "error",
    ]
    results_df = results_df[[c for c in ordered_cols if c in results_df.columns]]
    logger.info(f"Done — {len(results_df)} records.")
    return results_df


# ===========================================================================
# Demo — run directly: python geo_extractor.py
# ===========================================================================

if __name__ == "__main__":
    sample_ids = ["GSE51981", "GSE7305", "GSE25628"]
    demo_df = pd.DataFrame({"ID": sample_ids})

    results = extract_geo_metadata(demo_df, delay=1.5, enable_l2=True, enable_l3=True)
    results.to_csv("geo_metadata_results.csv", index=False)
    print("\nSaved → geo_metadata_results.csv")

    preview = ["ID", "dataset_type", "sample_size",
               "endo_stage", "endo_stage_source",
               "age_range",  "age_range_source",
               "n_control",  "n_disease"]
    print(results[preview].to_string(index=False))