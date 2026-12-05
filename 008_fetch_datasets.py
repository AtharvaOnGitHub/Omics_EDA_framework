"""
008_fetch_datasets.py
=====================

Find public omics datasets for a disease across five repositories and write a
tidy table. This is the search stage; 007_hpc_vllm_extraction.py annotates its
output with an LLM afterwards.

RUN THIS ON A LOGIN NODE OR A LAPTOP, NOT AS AN SBATCH JOB. Every source here
is an HTTP API (NCBI E-utilities, EBI, CZI, HCA) and BlueBEAR compute nodes
have no outbound network -- the same reason the model weights have to be
pre-staged. There is nothing to put on a GPU at this stage.

Sources
-------
1. NCBI GEO (Entrez E-utilities)
2. OmicsDI (https://www.omicsdi.org/ws/)
3. ArrayExpress / BioStudies (https://www.ebi.ac.uk/biostudies/api/v1)
4. CELLxGENE Discover (https://api.cellxgene.cziscience.com/curation/v1)
5. Human Cell Atlas (https://service.azul.data.humancellatlas.org)

Usage
-----
    # Primary sclerosing cholangitis, last 20 years, all sources
    python 008_fetch_datasets.py \
        --disease "primary sclerosing cholangitis" --years 20 --slug psc

    # Widen GEO recall with synonyms (GEO only; other sources use --disease)
    python 008_fetch_datasets.py \
        --disease "primary sclerosing cholangitis" --years 20 --slug psc \
        --geo-term '("primary sclerosing cholangitis"[All Fields] OR "sclerosing cholangitis"[All Fields])'

    # GEO alone, to check the query before paying for the slow sources
    python 008_fetch_datasets.py --disease "primary sclerosing cholangitis" \
        --years 20 --slug psc --sources geo

Writes <slug>_datasets.{csv,xlsx} and <slug>_datasets_deleted.{csv,xlsx}, the
latter recording what was dropped and why, for a PRISMA flow diagram.

The fetchers, schema and dedup logic are lifted verbatim from
004_extended_extraction_script.ipynb; the only change is that disease and year
range are parameters rather than module constants.
"""

from __future__ import annotations
import argparse
import datetime as dt
import logging
import pathlib
import re
import sys
import time
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, Iterable, List, Optional, Tuple
import pandas as pd
import requests

# Config. DISEASE_QUERY / MIN_YEAR / THIS_YEAR / GEO_TERM are read inside the
# fetchers at call time, and main() assigns them from the CLI before run() is
# called. Do not rely on the fetchers' default arguments: those bind at import.
DISEASE_QUERY = ""
THIS_YEAR = dt.date.today().year
MIN_YEAR = THIS_YEAR - 20
GEO_TERM = ""
SYNONYMS: List[str] = []   # extra disease terms for the client-side matcher
HTTP_TIMEOUT = 240
REQUEST_SLEEP = 0.5
USER_AGENT = "omics-dataset-aggregator/1.0 (research use)"

SC_PATTERN = re.compile(
    r"\b("
    r"single[\s\-]?cell|scRNA(?:[\s\-]?seq)?|sc-?seq|"
    r"single[\s\-]?nucle(?:us|i)|snRNA(?:[\s\-]?seq)?|sn-?seq|"
    r"10x\s*genomics|chromium|drop[\s\-]?seq|smart[\s\-]?seq|"
    r"cite[\s\-]?seq|cel[\s\-]?seq|slide[\s\-]?seq|"
    r"spatial\s+transcriptomics|visium|merfish|seqfish|xenium"
    r")\b",
    re.IGNORECASE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("omics")

# Schemas
@dataclass
class DatasetRecord:
    source_db:        str = ""
    repository:       str = ""
    accession:        str = ""
    title:            str = ""
    description:      str = ""
    omics_type:       str = ""
    assay_type:       str = ""
    is_single_cell:   Optional[bool] = None
    n_samples:        Optional[int] = None
    n_cells:          Optional[int] = None
    organism:         str = ""
    tissue:           str = ""
    disease:          str = ""
    publication_date: str = ""
    pubmed_id:        str = ""
    data_url:         str = ""
    raw_keywords:     str = ""

@dataclass
class DeletionRecord:
    source_db:        str = ""
    repository:       str = ""
    accession:        str = ""
    title:            str = ""
    description:      str = ""
    omics_type:       str = ""
    assay_type:       str = ""
    is_single_cell:   Optional[bool] = None
    n_samples:        Optional[int] = None
    n_cells:          Optional[int] = None
    organism:         str = ""
    tissue:           str = ""
    disease:          str = ""
    publication_date: str = ""
    pubmed_id:        str = ""
    data_url:         str = ""
    raw_keywords:     str = ""
    deletion_reason:  str = ""

def _dataset_to_deletion(record: DatasetRecord, reason: str) -> DeletionRecord:
    dr = DeletionRecord(**asdict(record))
    dr.deletion_reason = reason
    return dr

def _pub_year(date_str: str) -> Optional[int]:
    if not date_str:
        return None
    m = re.search(r"(19|20)\d{2}", str(date_str))
    return int(m.group()) if m else None

def _listify(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, (list, tuple, set)):
        return [str(i) for i in x if i is not None]
    return [str(x)]

def _flag_single_cell(*texts: str) -> bool:
    return any(bool(SC_PATTERN.search(t)) for t in texts if t)

# Words that carry no disease-specific signal. Dropping them is what makes
# "primary sclerosing cholangitis" match a record labelled only "sclerosing
# cholangitis", and what stops "colon cancer" matching breast cancer: with
# "cancer" treated as distinctive, any-token matching fires on every oncology
# dataset in the repository.
_GENERIC_TERMS = {
    "primary", "secondary", "acute", "chronic", "idiopathic", "familial",
    "disease", "disorder", "syndrome", "the", "and", "of",
    # Oncology breadth words: real in a title, useless for discriminating
    # between cancers.
    "cancer", "cancers", "carcinoma", "carcinomas", "tumor", "tumour",
    "tumors", "tumours", "neoplasm", "neoplasms", "neoplasia", "malignant",
    "malignancy", "metastatic", "metastasis",
}


def _disease_tokens(query: str) -> List[str]:
    words = re.findall(r"[a-z0-9]+", (query or "").lower())
    tokens = [w for w in words if len(w) >= 5 and w not in _GENERIC_TERMS]
    if tokens:
        return tokens
    # Every word was generic (a bare "cancer" query). Returning nothing would
    # match nothing, so fall back rather than silently collect zero rows.
    return [w for w in words if len(w) >= 5]


def _disease_match(query: str, *texts: str) -> bool:
    """
    Recall-first disease match against --disease plus any --synonyms: true if
    a full phrase appears, or if ANY distinctive token of one does.

    Deliberately loose. An exact-phrase test against a curated repository
    returns nothing for a rare disease -- CELLxGENE found 0 PSC datasets on
    `query in blob` -- and the LLM annotation stage downstream is what
    separates primary from secondary. Over-collecting here is cheap; a
    dataset never retrieved is invisible.

    Synonyms exist because token matching cannot bridge vocabulary: "colon
    cancer" shares no token with "colorectal carcinoma". Keep each synonym
    specific, since every synonym contributes its tokens under ANY semantics
    -- "colorectal" is a good one, a bare "adenocarcinoma" is not.
    """
    blob = " ".join(t.lower() for t in texts if t)
    if not blob:
        return False
    for term in [query, *SYNONYMS]:
        term = (term or "").lower().strip()
        if not term:
            continue
        if term in blob:
            return True
        if any(tok in blob for tok in _disease_tokens(term)):
            return True
    return False


def _get(url: str, params: Optional[Dict] = None, **kw) -> requests.Response:
    headers = kw.pop("headers", {})
    headers.setdefault("User-Agent", USER_AGENT)
    headers.setdefault("Accept", "application/json")
    return requests.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT, **kw)

_NSAMPLES_PATTERNS = [
    re.compile(r"\bn\s*=\s*(\d{1,5})\b", re.IGNORECASE),
    re.compile(r"\btotal\s+of\s+(\d{1,5})\s+(?:samples?|patients?|donors?|subjects?|specimens?|participants?)\b", re.IGNORECASE),
    re.compile(r"\b(\d{1,5})\s+(?:biological\s+)?(?:samples?|patients?|donors?|subjects?|specimens?|participants?)\b", re.IGNORECASE),
    re.compile(r"\b(\d{1,5})\s+biological\s+replicates?\b", re.IGNORECASE),
]

def _extract_sample_count_from_text(*texts: str) -> Optional[int]:
    candidates: List[int] = []
    for txt in texts:
        if not txt:
            continue
        for pat in _NSAMPLES_PATTERNS:
            for m in pat.finditer(txt):
                try:
                    n = int(m.group(1))
                    if 1 <= n <= 100000:
                        candidates.append(n)
                except (ValueError, IndexError):
                    pass
    return max(candidates) if candidates else None

# 1. OmicsDI
def fetch_omicsdi(query: str = DISEASE_QUERY, page_size: int = 100) -> List[DatasetRecord]:
    base = "https://www.omicsdi.org/ws/dataset/search"
    out: List[DatasetRecord] = []
    page = 0
    total = None

    while True:
        # start is a RECORD OFFSET, not a page index. Passing `page` asked for
        # records 1..100 on the second pass instead of 100..200, so the pages
        # overlapped by 99 and the dedup below collapsed them: a PSC search
        # reporting 181 hits returned exactly 100 records.
        params = {"query": query, "size": page_size, "start": page * page_size, "sortfield": "publication_date", "order": "descending"}
        try:
            r = _get(base, params=params)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            log.warning("OmicsDI page %s failed: %s", page, e)
            break

        if total is None:
            total = data.get("count", 0)
            log.info("OmicsDI reports %s hits for '%s'", total, query)

        datasets = data.get("datasets", []) or []
        if not datasets:
            break

        for d in datasets:
            title = d.get("title") or ""
            desc = d.get("description") or ""
            keywords = ", ".join(_listify(d.get("keywords") or []))
            omics = ", ".join(_listify(d.get("omics_type") or []))
            orgs_list = d.get("organisms") or []
            orgs = ", ".join(o.get("name", "") for o in orgs_list if isinstance(o, dict))
            acc = d.get("id") or ""
            src = (d.get("source") or "").lower()

            rec = DatasetRecord(
                source_db="OmicsDI", repository=src, accession=acc, title=title, description=desc,
                omics_type=omics, organism=orgs, publication_date=_fmt_omicsdi_date(d.get("publicationDate", "")),
                raw_keywords=keywords, data_url=f"https://www.omicsdi.org/dataset/{src}/{acc}" if src and acc else "",
                is_single_cell=_flag_single_cell(title, desc, keywords),
            )
            rec.n_samples = _extract_sample_count_from_text(title, desc)
            out.append(rec)

        page += 1
        if page * page_size >= total:
            break
        time.sleep(REQUEST_SLEEP)

    seen: Dict[Tuple[str, str], DatasetRecord] = {}
    for rec in out:
        key = (rec.repository.lower().strip(), rec.accession.strip())
        if key not in seen:
            seen[key] = rec
    dedup_out = list(seen.values())
    log.info("OmicsDI dedup: %d -> %d unique records before enrichment", len(out), len(dedup_out))

    log.info("Enriching %d OmicsDI records with detail endpoint...", len(dedup_out))
    for i, rec in enumerate(dedup_out, 1):
        _enrich_omicsdi(rec)
        if i % 25 == 0:
            log.info("  enriched %d/%d", i, len(dedup_out))
        time.sleep(REQUEST_SLEEP)

    return dedup_out

def _fmt_omicsdi_date(s: str) -> str:
    s = (s or "").strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s

def _enrich_omicsdi(rec: DatasetRecord) -> None:
    if not rec.accession or not rec.repository:
        return
    url = f"https://www.omicsdi.org/ws/dataset/{rec.repository}/{rec.accession}"
    try:
        r = _get(url)
        if r.status_code != 200:
            return
        d = r.json()
    except Exception:
        return

    add = d.get("additional", {}) or {}
    def _pick(*keys) -> List[str]:
        vals: List[str] = []
        for k in keys:
            v = add.get(k)
            if v is None:
                continue
            if isinstance(v, list):
                vals.extend(str(x) for x in v if x is not None)
            else:
                vals.append(str(v))
        return [v for v in vals if v]

    tissue = _pick("tissue", "cell_type")
    disease = _pick("disease")
    assay = _pick("technology_type", "instrument_platform", "experiment_type")
    pmid = _pick("pubmed_id")
    sample_protocol = " ".join(_pick("sample_protocol"))
    data_protocol = " ".join(_pick("data_protocol"))

    if tissue:
        rec.tissue = "; ".join(sorted(set(tissue)))
    if disease:
        rec.disease = "; ".join(sorted(set(disease)))
    if assay:
        rec.assay_type = "; ".join(sorted(set(assay)))
    if pmid:
        rec.pubmed_id = pmid[0]

    if rec.n_samples is None and rec.repository in {"pride", "massive"}:
        n_raw = _count_omicsdi_raw_files(d)
        if n_raw:
            rec.n_samples = n_raw

    if rec.n_samples is None:
        rec.n_samples = _extract_sample_count_from_text(sample_protocol, data_protocol, rec.description, rec.title)

    rec.is_single_cell = rec.is_single_cell or _flag_single_cell(rec.assay_type, rec.title, rec.description, rec.raw_keywords, sample_protocol)

def _count_omicsdi_raw_files(detail: Dict[str, Any]) -> Optional[int]:
    file_versions = detail.get("file_versions") or []
    if not isinstance(file_versions, list):
        return None
    total_raw = 0
    for fv in file_versions:
        if not isinstance(fv, dict):
            continue
        body = fv.get("body") or {}
        files = body.get("files") or {}
        if not isinstance(files, dict):
            continue
        raw_files = files.get("Raw") or files.get("raw") or []
        if isinstance(raw_files, list):
            total_raw += len(raw_files)
    return total_raw or None

# 2. GEO
def fetch_geo(query: str = DISEASE_QUERY, page_size: int = 500) -> List[DatasetRecord]:
    eutils = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    _q = GEO_TERM or f'{query}[All Fields]'
    term = (f'{_q} AND {MIN_YEAR}:{THIS_YEAR}[Publication Date] AND ("gse"[Entry Type] OR "gds"[Entry Type])')

    try:
        r = _get(f"{eutils}/esearch.fcgi", params={"db": "gds", "term": term, "retmax": 0, "retmode": "json"})
        r.raise_for_status()
        total = int(r.json().get("esearchresult", {}).get("count", 0))
    except Exception as e:
        log.warning("GEO count query failed: %s", e)
        return []

    log.info("GEO reports %d total hit(s) for '%s' (%d-%d)", total, query, MIN_YEAR, THIS_YEAR)
    if total == 0:
        return []

    all_ids: List[str] = []
    for retstart in range(0, total, page_size):
        try:
            r = _get(f"{eutils}/esearch.fcgi", params={"db": "gds", "term": term, "retstart": retstart, "retmax": page_size, "retmode": "json"})
            r.raise_for_status()
            ids = r.json().get("esearchresult", {}).get("idlist", []) or []
        except Exception as e:
            log.warning("GEO esearch retstart=%d failed: %s", retstart, e)
            break
        if not ids:
            break
        all_ids.extend(ids)
        time.sleep(REQUEST_SLEEP)

    log.info("GEO collected %d UIDs", len(all_ids))
    if not all_ids:
        return []

    out: List[DatasetRecord] = []
    for chunk_start in range(0, len(all_ids), 200):
        chunk = all_ids[chunk_start:chunk_start + 200]
        try:
            r = _get(f"{eutils}/esummary.fcgi", params={"db": "gds", "id": ",".join(chunk), "retmode": "json"})
            r.raise_for_status()
            payload = r.json().get("result", {})
        except Exception as e:
            log.warning("GEO esummary batch failed: %s", e)
            continue

        for uid in payload.get("uids", []):
            d = payload.get(uid, {}) or {}
            acc = d.get("accession", "")
            title = d.get("title", "") or ""
            summary = d.get("summary", "") or ""
            gdstype = d.get("gdsType", "") or ""
            n_samples = d.get("n_samples")
            taxon = d.get("taxon", "") or ""
            pub_date = d.get("pdat", "") or ""
            pmids = d.get("pubmedids", []) or []
            ftplink = d.get("FTPLink", "") or ""

            rec = DatasetRecord(
                source_db="GEO", repository="geo", accession=acc, title=title, description=summary,
                omics_type=_geo_omics(gdstype), assay_type=gdstype, n_samples=int(n_samples) if str(n_samples).isdigit() else None,
                organism=taxon, disease=DISEASE_QUERY, publication_date=pub_date,
                pubmed_id=";".join(str(p) for p in pmids),
                data_url=f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}" if acc else ftplink,
                is_single_cell=_flag_single_cell(title, summary, gdstype),
            )
            out.append(rec)
        time.sleep(REQUEST_SLEEP)

    return out

def _geo_omics(gdstype: str) -> str:
    t = (gdstype or "").lower()
    if "methylation" in t:               return "Epigenomics"
    if "genome variation" in t or "snp" in t or "variation" in t: return "Genomics"
    if "protein profiling" in t:         return "Proteomics"
    if "non-coding" in t or "expression" in t or "rna" in t:      return "Transcriptomics"
    if "chip" in t:                      return "Epigenomics"
    return "Transcriptomics"

# 3. BioStudies
def fetch_biostudies(query: str = DISEASE_QUERY, page_size: int = 100, enrich: bool = True,
                     max_records: int = 2000) -> List[DatasetRecord]:
    base = "https://www.ebi.ac.uk/biostudies/api/v1/arrayexpress/search"
    out: List[DatasetRecord] = []
    page = 1
    total_hits: Optional[int] = None
    skipped = 0

    while True:
        # No date parameters. filter_by_year applies the publication-date cut
        # client-side, so dropping them loses nothing and removes a server-side
        # filter whose parameter names could drift.
        params = {"query": query, "pageSize": page_size, "page": page}
        try:
            r = _get(base, params=params)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            log.warning("BioStudies page %s failed: %s", page, e)
            break

        hits = data.get("hits") or []
        # Log the count BEFORE breaking on empty hits: the old order meant an
        # empty first page produced neither a count nor an error, which is how
        # a DNS failure got mistaken for "this source has no data".
        if page == 1:
            total_hits = data.get("totalHits")
            log.info("BioStudies reports %s hit(s) for '%s'", total_hits, query)
        if not hits:
            break

        for h in hits:
            acc = h.get("accession") or ""
            title = h.get("title") or ""
            author = h.get("author") or ""
            release = h.get("release_date") or ""
            content = h.get("content") or ""

            rec = DatasetRecord(
                source_db="BioStudies", repository="arrayexpress" if acc.startswith("E-") else "biostudies",
                accession=acc, title=title, description=content, publication_date=release,
                data_url=f"https://www.ebi.ac.uk/biostudies/arrayexpress/studies/{acc}",
                raw_keywords=author, is_single_cell=_flag_single_cell(title, content), omics_type=_guess_omics(title, content),
            )
            # Disease filter only. BioStudies expands the query through EFO --
            # a PSC search reports ~4,500 hits and pulls in acute cholangitis,
            # cholecystitis and unrelated liver studies -- so match on the
            # disease tokens. Recall-first: any distinctive token is enough.
            if _disease_match(query, title, content):
                out.append(rec)
            else:
                skipped += 1

        page += 1
        if total_hits is not None and (page - 1) * page_size >= total_hits:
            break
        if len(out) >= max_records:
            log.warning("BioStudies: stopping at %d records (--max-records). "
                        "The unscoped endpoint expands queries via EFO and can "
                        "report six-figure hit counts.", len(out))
            break
        time.sleep(REQUEST_SLEEP)

    log.info("BioStudies: kept %d, dropped %d on disease match", len(out), skipped)

    if enrich and out:
        log.info("Enriching %d BioStudies records with study detail...", len(out))
        for i, rec in enumerate(out, 1):
            _enrich_biostudies(rec)
            if i % 25 == 0:
                log.info("  enriched %d/%d", i, len(out))
            time.sleep(REQUEST_SLEEP)

    return out

def _enrich_biostudies(rec: DatasetRecord) -> None:
    if not rec.accession:
        return
    url = f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{rec.accession}"
    try:
        r = _get(url)
        if r.status_code != 200:
            return
        study = r.json()
    except Exception:
        return

    sample_count = 0
    biosample_links = 0
    attrs: Dict[str, List[str]] = {}

    def _walk(node: Any) -> None:
        nonlocal sample_count, biosample_links
        if not isinstance(node, dict):
            return

        for a in (node.get("attributes") or []):
            if not isinstance(a, dict):
                continue
            name = (a.get("name") or "").strip()
            value = a.get("value")
            if name and value is not None:
                attrs.setdefault(name, []).append(str(value))

        stype = (node.get("type") or "").strip().lower()
        if stype in {"sample", "samples", "source name", "source", "donor"}:
            sample_count += 1

        for lnk in (node.get("links") or []):
            if not isinstance(lnk, dict):
                continue
            url_attr = str(lnk.get("url") or "")
            if re.match(r"^SAM[ENDA]\w*", url_attr, re.IGNORECASE):
                biosample_links += 1
            for a in (lnk.get("attributes") or []):
                if not isinstance(a, dict):
                    continue
                if (a.get("name") or "").lower() == "type" and (a.get("value") or "").lower() in {"biosample", "biosamples"}:
                    biosample_links += 1

        subs = node.get("subsections") or []
        for s in subs:
            if isinstance(s, list):
                for ss in s:
                    _walk(ss)
            else:
                _walk(s)

    section = study.get("section")
    if section:
        _walk(section)

    if sample_count > 0:
        rec.n_samples = sample_count
    elif biosample_links > 0:
        rec.n_samples = biosample_links
    else:
        parsed = _extract_sample_count_from_text(rec.description, rec.title)
        if parsed:
            rec.n_samples = parsed

    def _attr(*names: str) -> Optional[str]:
        lowered = {k.lower(): v for k, v in attrs.items()}
        for n in names:
            v = lowered.get(n.lower())
            if v:
                return "; ".join(sorted(set(v)))
        return None

    org = _attr("Organism", "organism")
    if org and not rec.organism:
        rec.organism = org
    tissue = _attr("Organism part", "tissue", "Tissue")
    if tissue and not rec.tissue:
        rec.tissue = tissue
    disease = _attr("Disease", "disease state")
    if disease and not rec.disease:
        rec.disease = disease
    assay = _attr("Assay type", "Study type", "Technology type", "Library construction", "Experiment type")
    if assay and not rec.assay_type:
        rec.assay_type = assay
    pmid = _attr("PubMed ID", "pmid")
    if pmid and not rec.pubmed_id:
        rec.pubmed_id = pmid

    rec.is_single_cell = rec.is_single_cell or _flag_single_cell(rec.assay_type, rec.title, rec.description)

def _guess_omics(*texts: str) -> str:
    blob = " ".join(t for t in texts if t).lower()
    if re.search(r"\b(rna[-\s]?seq|transcriptom|expression|microarray)\b", blob):
        return "Transcriptomics"
    if re.search(r"\b(proteom|mass\s+spectrom|lc-?ms)\b", blob):
        return "Proteomics"
    if re.search(r"\b(metabolom)\b", blob):
        return "Metabolomics"
    if re.search(r"\b(wgs|whole\s+genome|wes|exome|variant|genotyp)\b", blob):
        return "Genomics"
    if re.search(r"\b(methylation|chip[-\s]?seq|atac[-\s]?seq|epigenom)\b", blob):
        return "Epigenomics"
    return ""

# 4. CELLxGENE
def fetch_cellxgene(query: str = DISEASE_QUERY) -> List[DatasetRecord]:
    base = "https://api.cellxgene.cziscience.com/curation/v1"
    out: List[DatasetRecord] = []
    try:
        r = _get(f"{base}/collections")
        r.raise_for_status()
        collections = r.json()
    except Exception as e:
        log.warning("CELLxGENE collection list failed: %s", e)
        return out

    q = query.lower()
    matched = 0
    excluded = 0

    for coll in collections:
        coll_id = coll.get("collection_id") or coll.get("id", "")
        coll_name = coll.get("name", "") or ""
        coll_desc = coll.get("description", "") or ""
        coll_blob = f"{coll_name} {coll_desc}".lower()
        try:
            r = _get(f"{base}/collections/{coll_id}")
            r.raise_for_status()
            coll_full = r.json()
        except Exception:
            continue

        for ds in coll_full.get("datasets", []) or []:
            title = ds.get("title", "") or ""
            diseases = ", ".join(d.get("label", "") for d in (ds.get("disease") or []) if isinstance(d, dict))
            tissues = ", ".join(t.get("label", "") for t in (ds.get("tissue") or []) if isinstance(t, dict))
            assays = ", ".join(a.get("label", "") for a in (ds.get("assay") or []) if isinstance(a, dict))
            organisms = ", ".join(o.get("label", "") for o in (ds.get("organism") or []) if isinstance(o, dict))
            cell_count = ds.get("cell_count")

            n_samples: Optional[int] = None
            donor_ids = ds.get("donor_id")
            if isinstance(donor_ids, list) and donor_ids:
                n_samples = len(set(str(x) for x in donor_ids if x is not None))

            pub_date = ds.get("published_at") or coll.get("published_at") or ""
            doi = coll.get("doi") or ""

            rec = DatasetRecord(
                source_db="CELLxGENE", repository="cellxgene", accession=ds.get("dataset_id", "") or ds.get("id", ""),
                title=title or coll_name, description=coll_desc, omics_type="Transcriptomics", assay_type=assays,
                is_single_cell=True, n_samples=n_samples, n_cells=int(cell_count) if isinstance(cell_count, (int, float)) else None,
                organism=organisms, tissue=tissues, disease=diseases, publication_date=str(pub_date)[:10], pubmed_id="",
                data_url=f"https://cellxgene.cziscience.com/collections/{coll_id}", raw_keywords=doi,
            )
            
            # Disease only. Tissue is recorded on the record but never gates
            # inclusion: filtering is disease, publication date and assay type.
            if _disease_match(query, coll_blob, title, diseases):
                out.append(rec)
                matched += 1
            else:
                excluded += 1
        time.sleep(REQUEST_SLEEP)

    log.info("CELLxGENE: %d matched, %d excluded", matched, excluded)
    return out

# 5. HCA
def _hca_default_catalog() -> str:
    try:
        r = _get("https://service.azul.data.humancellatlas.org/index/catalogs")
        r.raise_for_status()
        data = r.json()
        default = data.get("default_catalog")
        if default:
            return default
        catalogs = data.get("catalogs") or {}
        for name, info in catalogs.items():
            if isinstance(info, dict) and not info.get("internal", False):
                return name
        if catalogs:
            return next(iter(catalogs))
    except Exception as e:
        log.warning("HCA /index/catalogs failed, falling back to 'dcp2': %s", e)
    return "dcp2"

def fetch_hca(query: str = DISEASE_QUERY) -> List[DatasetRecord]:
    catalog = _hca_default_catalog()
    log.info("HCA using catalog=%s with server-side filters for '%s'", catalog, query)
    base = "https://service.azul.data.humancellatlas.org/index/projects"
    out: List[DatasetRecord] = []
    size = 75
    search_after = None

    while True:
        params: Dict[str, Any] = {
            "size": size,
            "catalog": catalog,
            "filters": f'{{"donorDisease": {{"is": ["{query}"]}}}}'
        }
        if search_after:
            params["search_after"] = search_after[0]
            params["search_after_uid"] = search_after[1]
        try:
            r = _get(base, params=params)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            log.warning("HCA page failed: %s", e)
            break

        hits = data.get("hits") or []
        if not hits:
            break

        for h in hits:
            proj_list = h.get("projects") or []
            if not proj_list:
                continue
            proj = proj_list[0]
            title = proj.get("projectTitle") or ""
            desc = proj.get("projectDescription") or ""

            diseases = set()
            for s in (h.get("specimens") or []):
                for d in (s.get("disease") or []):
                    if d:
                        diseases.add(d)
            for d in (h.get("donorOrganisms") or []):
                for dis in (d.get("disease") or []):
                    if dis:
                        diseases.add(dis)

            tissues = set()
            for s in (h.get("samples") or []):
                for org in _listify(s.get("organ")):
                    tissues.add(org)

            organisms = set()
            for d in (h.get("donorOrganisms") or []):
                for g in _listify(d.get("genusSpecies")):
                    organisms.add(g)

            assays = set()
            for p in (h.get("protocols") or []):
                for lab in _listify(p.get("libraryConstructionApproach")):
                    assays.add(lab)

            cell_counts = []
            for cs in (h.get("cellSuspensions") or []):
                tc = cs.get("totalCells")
                if isinstance(tc, (int, float)):
                    cell_counts.append(int(tc))
            total_cells = sum(cell_counts) if cell_counts else None

            n_donors = 0
            for d in (h.get("donorOrganisms") or []):
                dc = d.get("donorCount")
                if isinstance(dc, (int, float)):
                    n_donors += int(dc)
            n_samples = n_donors or (len(h.get("specimens") or []) or None)

            proj_id = proj.get("projectId", "")
            rec = DatasetRecord(
                source_db="HCA", repository="hca_data_portal", accession=proj.get("projectShortname") or proj_id,
                title=title, description=desc, omics_type="Transcriptomics", assay_type="; ".join(sorted(assays)),
                is_single_cell=True, n_samples=n_samples, n_cells=total_cells,
                organism="; ".join(sorted(organisms)), tissue="; ".join(sorted(tissues)),
                disease="; ".join(sorted(diseases)), publication_date="", pubmed_id="",
                data_url=f"https://data.humancellatlas.org/explore/projects/{proj_id}", raw_keywords="",
            )
            out.append(rec)

        pagination = data.get("pagination") or {}
        search_after_val = pagination.get("search_after")
        search_after_uid = pagination.get("search_after_uid")
        if not search_after_val:
            break
        search_after = (search_after_val, search_after_uid)
        time.sleep(REQUEST_SLEEP)

    log.info("HCA matched %d project(s) for '%s'", len(out), query)
    return out

# Filtering & dedup
def filter_by_year(records: Iterable[DatasetRecord], min_year: int = MIN_YEAR) -> Tuple[List[DatasetRecord], List[DeletionRecord]]:
    keep: List[DatasetRecord] = []
    deleted: List[DeletionRecord] = []
    for r in records:
        y = _pub_year(r.publication_date)
        if y is None or y >= min_year:
            keep.append(r)
        else:
            reason = f"{r.source_db}:{r.repository}:{r.accession} publication_year={y} < min_year={min_year}"
            deleted.append(_dataset_to_deletion(r, reason))
    log.info("Year filter (>= %d): kept %d, dropped %d", min_year, len(keep), len(deleted))
    if deleted:
        year_del_by_source = {}
        for d in deleted:
            src = d.source_db
            year_del_by_source[src] = year_del_by_source.get(src, 0) + 1
        for src in sorted(year_del_by_source.keys()):
            log.info("  %s: %d records", src, year_del_by_source[src])
    return keep, deleted

def dedup(records: List[DatasetRecord]) -> Tuple[List[DatasetRecord], List[DeletionRecord]]:
    best: Dict[tuple, DatasetRecord] = {}
    deleted: List[DeletionRecord] = []
    duplicates: Dict[tuple, List[Tuple[DatasetRecord, int]]] = {}

    for r in records:
        key = (r.repository.lower().strip(), r.accession.strip())
        if key == ("", ""):
            key = ("__nokey__", f"{r.source_db}:{r.title}")

        incumbent = best.get(key)
        if incumbent is None:
            best[key] = r
        else:
            if key not in duplicates:
                duplicates[key] = [(incumbent, _richness(incumbent))]

            r_richness = _richness(r)
            duplicates[key].append((r, r_richness))

            if r_richness > _richness(incumbent):
                best[key] = r

    for key, candidates in duplicates.items():
        candidates.sort(key=lambda x: x[1], reverse=True)
        winner = candidates[0][0]
        for loser, loser_richness in candidates[1:]:
            reason = f"deduplicated: ({loser.repository}, {loser.accession}) kept {winner.source_db} (richness {loser_richness} vs {_richness(winner)})"
            deleted.append(_dataset_to_deletion(loser, reason))

    log.info("Dedup: %d -> %d unique, %d duplicates removed", len(records), len(best), len(deleted))
    return list(best.values()), deleted

def _richness(r: DatasetRecord) -> int:
    return sum(1 for v in asdict(r).values() if v not in (None, "", [], {}))

# ───────────────────────────── Orchestration ─────────────────────────────────

ALL_SOURCES = ["geo", "omicsdi", "biostudies", "cellxgene", "hca"]

COL_ORDER = [
    "source_db", "repository", "accession",
    "omics_type", "assay_type", "is_single_cell",
    "title", "description",
    "n_samples", "n_cells", "organism", "tissue", "disease",
    "publication_date", "pubmed_id",
    "data_url", "raw_keywords",
]


def run(query: str, sources: List[str], min_year: int,
        max_records: int = 2000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fetchers = {
        "geo":        lambda: fetch_geo(query),
        "omicsdi":    lambda: fetch_omicsdi(query),
        "biostudies": lambda: fetch_biostudies(query, max_records=max_records),
        "cellxgene":  lambda: fetch_cellxgene(query),
        "hca":        lambda: fetch_hca(query),
    }

    all_records: List[DatasetRecord] = []
    all_deletions: List[DeletionRecord] = []

    for name in sources:
        log.info("=== %s ===", name)
        try:
            recs = fetchers[name]()
            log.info("%s returned %d record(s)", name, len(recs))
            all_records.extend(recs)
        except Exception as e:
            # One dead API must not lose the other four.
            log.exception("%s crashed: %s", name, e)

    if not all_records:
        log.warning("No records from any source. Check the query before assuming "
                    "the disease has no public datasets.")

    # min_year passed explicitly: filter_by_year's default binds at import.
    all_records, year_dels = filter_by_year(all_records, min_year=min_year)
    all_deletions.extend(year_dels)

    all_records, dedup_dels = dedup(all_records)
    all_deletions.extend(dedup_dels)

    df = pd.DataFrame([asdict(r) for r in all_records])
    df = df.reindex(columns=[c for c in COL_ORDER if c in df.columns])

    if not df.empty:
        df["_sc_sort"] = df["is_single_cell"].fillna(False).astype(bool).map({True: 0, False: 1})
        df["_date_sort"] = pd.to_datetime(df["publication_date"], errors="coerce")
        df = df.sort_values(["_sc_sort", "_date_sort"], ascending=[True, False]) \
               .drop(columns=["_sc_sort", "_date_sort"])

    df_deleted = pd.DataFrame([asdict(d) for d in all_deletions])
    if not df_deleted.empty:
        df_deleted = df_deleted.reindex(
            columns=[c for c in COL_ORDER + ["deletion_reason"] if c in df_deleted.columns])

    return df, df_deleted


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run on a login node or laptop: compute nodes have no network.")
    ap.add_argument("--disease", required=True,
                    help='search term, e.g. "primary sclerosing cholangitis"')
    ap.add_argument("--years", type=int, default=20,
                    help="how many years back to keep (default 20)")
    ap.add_argument("--sources", default="all",
                    help=f"comma-separated subset of {','.join(ALL_SOURCES)}, or 'all'")
    ap.add_argument("--geo-term", default="",
                    help="raw Entrez expression for GEO, replacing "
                         "'<disease>[All Fields]'. Use it to OR synonyms. The "
                         "year and entry-type clauses are still appended.")
    ap.add_argument("--synonyms", default="",
                    help="comma-separated extra disease terms for the "
                         "non-GEO sources, e.g. 'colorectal'. Token "
                         "matching cannot bridge vocabulary: 'colon "
                         "cancer' shares no word with 'colorectal "
                         "carcinoma'. Keep them specific.")
    ap.add_argument("--slug", default=None,
                    help="output filename prefix (default: slugified --disease)")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--max-records", type=int, default=2000,
                    help="per-source cap for BioStudies, whose unscoped "
                         "endpoint expands queries via EFO and can report "
                         "six-figure hit counts")
    args = ap.parse_args()

    if args.sources.strip().lower() == "all":
        sources = list(ALL_SOURCES)
    else:
        sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
        unknown = [s for s in sources if s not in ALL_SOURCES]
        if unknown:
            sys.exit(f"Unknown source(s): {unknown}. Choose from {ALL_SOURCES}.")

    # The fetchers read these as globals at call time.
    global DISEASE_QUERY, MIN_YEAR, GEO_TERM, SYNONYMS
    DISEASE_QUERY = args.disease
    MIN_YEAR = THIS_YEAR - args.years
    GEO_TERM = args.geo_term
    SYNONYMS = [s.strip() for s in args.synonyms.split(",") if s.strip()]

    slug = args.slug or _slugify(args.disease)
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    log.info("disease=%r  years=%d (%d-%d)  sources=%s  slug=%s",
             DISEASE_QUERY, args.years, MIN_YEAR, THIS_YEAR, ",".join(sources), slug)
    if SYNONYMS:
        log.info("synonyms (non-GEO sources): %s", SYNONYMS)
    if GEO_TERM:
        log.info("GEO term override: %s", GEO_TERM)

    df, df_deleted = run(DISEASE_QUERY, sources, MIN_YEAR, args.max_records)

    base = outdir / f"{slug}_datasets"
    df.to_csv(f"{base}.csv", index=False)
    df.to_excel(f"{base}.xlsx", index=False)
    df_deleted.to_csv(f"{base}_deleted.csv", index=False)
    df_deleted.to_excel(f"{base}_deleted.xlsx", index=False)

    log.info("Saved %d rows -> %s.csv / .xlsx", len(df), base)
    log.info("Saved %d deleted rows -> %s_deleted.csv / .xlsx", len(df_deleted), base)

    if df.empty:
        log.warning("Empty result set; nothing to annotate.")
        return

    print("\n--- By source (KEPT) ---")
    print(df["source_db"].value_counts().to_string())
    if "is_single_cell" in df.columns:
        n_sc = int(df["is_single_cell"].fillna(False).astype(bool).sum())
        print(f"\nflagged single-cell / spatial: {n_sc} of {len(df)}")
    print("\n--- Top 10 rows ---")
    print(df.head(10).to_string(index=False, max_colwidth=60))
    print(f"\nNext: annotate with\n"
          f"  MODEL=<weights> INPUT={base}.xlsx sbatch 007_hpc_extraction.sh --redo-all")


if __name__ == "__main__":
    main()
