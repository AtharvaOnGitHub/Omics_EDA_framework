"""
007_hpc_vllm_extraction.py
===========================

Batched agentic metadata extraction on a single GPU via vLLM. Intended for an
HPC node (developed against BlueBEAR, 1x A100 80GB).

Same prompt, schema, and output columns as 006_groq_agentic_extraction.py, so
results are comparable and the checkpoint format is interchangeable. The
difference is that every row is submitted as one batch rather than one HTTP
request at a time, which removes the rate-limit problem entirely.

Usage (on a GPU node):
    python 007_hpc_vllm_extraction.py psc_datasets.xlsx
    python 007_hpc_vllm_extraction.py psc_datasets.xlsx --limit 20   # smoke test
    python 007_hpc_vllm_extraction.py psc_datasets.xlsx --model /path/to/weights

The input table is a required positional argument. Output and checkpoint
default to <input stem>_agented.xlsx and <input stem>_agented_checkpoint.jsonl,
so two diseases cannot overwrite each other.

Notes:
  * --model may be a HuggingFace id (needs network) or a local directory.
    Many HPC compute nodes have no outbound network: pre-download on a login
    node, then pass the local path. See the companion 007_hpc_extraction.sh script.
  * Guided JSON decoding is used when available, which makes malformed output
    structurally impossible and removes the need for a retry loop.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TITLE_COL, DESC_COL, KEY_COL = "title", "description", "accession"

# Kept byte-identical to 006 so the two scripts produce comparable judgements.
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

TRISTATE = {"type": "string", "enum": ["Yes", "No", "Uncertain"]}

# maxLength is a BACKSTOP, not a cure. An unbounded {"type": "string"} lets
# grammar-constrained decoding hold a string open indefinitely, so when the
# model degenerated into emitting '…' (job 57492079, 295 rows) nothing forced
# the string shut and the object never closed. The grammar permits the loop;
# it does not cause it -- a healthy model emits the closing quote on its own.
# So bounding these fields converts "unparseable" into "parses, with up to
# maxLength of junk in that field", which is why degenerate_fields() below
# exists. The underlying degeneration is likely upstream: output like
# '"dna_seq_notes":"We t are t? ..."' is token-level gibberish rather than
# clean repetition, which points at the MXFP4 weights running through the
# Marlin path on sm80 rather than at sampling. Test with a bf16 model to
# confirm or rule that out.
_SHORT, _LONG = 120, 400
STRING_LIMITS = {
    "scrna_seq_notes":          _LONG,
    "dna_seq_notes":            _LONG,
    "other_nonbulk_data_types": _LONG,
    "other_nonbulk_notes":      _LONG,
    "organism":                 _SHORT,
    "tissue_type":              _SHORT,
    "tissue_location":          _SHORT,
    "cell_types":               _LONG,
    "tissue_notes":             _LONG,
    "multimorbidities":         _LONG,
    "age":                      _SHORT,
}
_ENUM_KEYS = {"contains_scrna_seq", "contains_dna_seq",
              "contains_other_nonbulk_data", "includes_infants"}

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        k: (TRISTATE if k in _ENUM_KEYS
            else {"type": "string", "maxLength": STRING_LIMITS.get(k, _LONG)})
        for k in EXPECTED_KEYS
    },
    "required": EXPECTED_KEYS,
    "additionalProperties": False,
}


class _GpuSampler:
    """
    Poll nvidia-smi on a background thread during generation.

    The job's nvidia-smi runs before the model loads, so it always reports 0%
    and tells you nothing about whether the GPU was actually saturated.
    """

    def __init__(self, interval=2.0):
        self.interval = interval
        self._stop = threading.Event()
        self._samples = []
        self._thread = None

    def _poll(self):
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
               "--format=csv,noheader,nounits"]
        while not self._stop.wait(self.interval):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True,
                                     timeout=10).stdout.strip().splitlines()[0]
                util, mem = (int(x.strip()) for x in out.split(","))
                self._samples.append((util, mem))
            except Exception:
                continue  # a failed poll must never disturb the run

    def start(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if not self._samples:
            return "gpu: no samples collected"
        utils = [u for u, _ in self._samples]
        mems = [m for _, m in self._samples]
        return (f"gpu: util min/mean/max = "
                f"{min(utils)}/{sum(utils) // len(utils)}/{max(utils)}%  "
                f"mem peak = {max(mems)} MiB  (n={len(utils)} samples)")


def reasoning_template_kwargs(model, effort):
    """
    Translate --reasoning-effort into whatever this model's chat template wants.

    'reasoning_effort' is gpt-oss-specific. Qwen3 exposes a binary thinking
    toggle instead, so passing reasoning_effort to it silently does nothing --
    which would look like the effort flag being ignored rather than unsupported.
    """
    if effort == "none":
        return {}
    name = os.path.basename(str(model).rstrip("/")).lower()
    if "gpt-oss" in name or "gptoss" in name:
        return {"reasoning_effort": effort}
    if "qwen" in name:
        return {"enable_thinking": True}
    print(f"note: no known reasoning control for '{name}'; "
          f"--reasoning-effort not applied. Use --chat-template-kwargs to set "
          f"one explicitly.", flush=True)
    return {}


def degenerate_fields(result):
    """
    Names fields that look like repetition-loop output rather than an answer.

    A row can parse cleanly and still carry garbage: job 57492079 produced
    '"dna_seq_notes":"We t are t? ..."' followed by a run of '…', so the
    failure is not confined to the rows that failed to parse.
    """
    import re
    run_of_same = re.compile(r"(.)\1{9,}")        # 10+ identical chars
    filler = re.compile(r"[….]{6,}")              # ellipsis / dot runs
    bad = []
    for key, value in result.items():
        if not isinstance(value, str) or not value:
            continue
        if run_of_same.search(value) or filler.search(value):
            bad.append(key)
    return bad


def load_rows(input_path, limit, checkpoint_path, redo_all):
    df = pd.read_excel(input_path, dtype=str).fillna("")
    for col in (TITLE_COL, DESC_COL, KEY_COL):
        if col not in df.columns:
            sys.exit(f"Column '{col}' missing. Found: {list(df.columns)}")
    if limit:
        df = df.head(limit)

    done = {}
    if os.path.exists(checkpoint_path) and not redo_all:
        with open(checkpoint_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "ERROR" not in rec["result"].values():
                        done[rec["_key"]] = rec["result"]
                except (json.JSONDecodeError, KeyError):
                    continue
    return df, done


def parse_result(text):
    """
    Return the last complete JSON object in `text`, or None.

    gpt-oss reasons before answering and vLLM's structured-output config
    reports enable_in_reasoning=False, so the reasoning prose is NOT
    schema-constrained and arrives ahead of the JSON. A greedy '\\{.*\\}'
    spans from a brace in the reasoning to the last brace in the answer and
    parses as nothing, so scan for genuine objects and prefer the final one.
    """
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    best = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and any(k in obj for k in EXPECTED_KEYS):
            best = obj
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-20b",
                    help="HF id or local weights directory")
    ap.add_argument("--limit", type=int, default=None)
    # Positional and required. It was an option with a hypertension default,
    # and two PSC jobs silently annotated hypertension instead because the
    # default was reachable. There is no correct guess for which disease to
    # annotate, so there is no default.
    ap.add_argument("input", help="dataset table from 008_fetch_datasets.py")
    ap.add_argument("--output", default=None,
                    help="default: <input stem>_agented.xlsx")
    ap.add_argument("--checkpoint", default=None,
                    help="default: <input stem>_agented_checkpoint.jsonl")
    ap.add_argument("--redo-all", action="store_true",
                    help="ignore checkpoint and re-extract every row")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    # 700 truncated 335/914 rows mid-JSON: gpt-oss reasons first and that
    # reasoning is not schema-constrained, so it consumed the budget before
    # the answer. GPU tokens are free; there is no reason to be stingy.
    # Resolved from --reasoning-effort below when not given explicitly:
    # reasoning is unconstrained and spends this budget before the answer
    # starts, so 'high' needs more room than 'low'.
    ap.add_argument("--max-tokens", type=int, default=None)
    # Not 'low'. Capping reasoning made sense against Groq's 200k tokens/day,
    # but here generation was 69s of a 6m07s job (job 57380100) -- the rest is
    # weight load and graph capture. Reasoning is the model's accuracy
    # mechanism on ambiguous text, so spend it; 'high' costs minutes, not days.
    ap.add_argument("--reasoning-effort", default="medium",
                    choices=["low", "medium", "high", "none"],
                    help="'none' omits the chat-template kwarg entirely")
    # KV cache measured 55.36 GiB / 1.2M tokens / 294x concurrency, so these
    # were never the binding constraint; exposed for experimentation.
    ap.add_argument("--max-num-batched-tokens", type=int, default=None,
                    help="per-step token budget (vLLM default 8192)")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="max concurrent sequences (vLLM default 256)")
    ap.add_argument("--eager", action="store_true",
                    help="skip CUDA graph capture (~90s of startup) at some decode cost")
    ap.add_argument("--gpu-sample", action="store_true",
                    help="sample nvidia-smi during generation and report utilisation")
    # 0.0 = greedy = reproducible. Sampling was never the point: the loops are
    # handled by repetition_penalty, which is a deterministic transform of the
    # logits, so determinism and loop-resistance are not in tension here.
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.05,
                    help="1.0 disables; >1 discourages the '…' loops that truncated 295 rows")
    ap.add_argument("--seed", type=int, default=0,
                    help="only affects sampling when --temperature > 0")
    ap.add_argument("--chat-template-kwargs", default=None,
                    help='JSON dict merged into the chat template kwargs, e.g. '
                         '\'{"enable_thinking": true}\' for a model this script '
                         'does not recognise')
    args = ap.parse_args()

    # Derive the output and checkpoint from the input so a second disease
    # cannot silently overwrite the first one's results.
    stem = args.input[:-5] if args.input.endswith(".xlsx") else args.input
    if args.output is None:
        args.output = f"{stem}_agented.xlsx"
    if args.checkpoint is None:
        args.checkpoint = f"{stem}_agented_checkpoint.jsonl"
    if not os.path.exists(args.input):
        sys.exit(f"Input not found: {args.input}\n"
                 f"Run 008_fetch_datasets.py first, or pass --input.")
    print(f"input={args.input}\noutput={args.output}\ncheckpoint={args.checkpoint}",
          flush=True)

    if args.max_tokens is None:
        args.max_tokens = {"low": 2048, "none": 2048,
                           "medium": 2048, "high": 4096}[args.reasoning_effort]
    if args.reasoning_effort == "high" and args.max_tokens < 4096:
        print(f"warning: reasoning_effort=high with max_tokens={args.max_tokens}. "
              f"Reasoning is not schema-constrained and will spend this budget "
              f"before the JSON starts; 4096+ is safer.", flush=True)
    if args.max_tokens >= args.max_model_len:
        sys.exit(f"max_tokens ({args.max_tokens}) must leave room for the prompt "
                 f"inside max_model_len ({args.max_model_len}); prompts here run "
                 f"to ~1100 tokens.")
    print(f"max_tokens={args.max_tokens} temperature={args.temperature} "
          f"repetition_penalty={args.repetition_penalty}", flush=True)

    from vllm import LLM, SamplingParams

    df, done = load_rows(args.input, args.limit, args.checkpoint, args.redo_all)
    todo = df[~df[KEY_COL].isin(done)] if done else df
    print(f"rows total={len(df)}  already done={len(done)}  to extract={len(todo)}", flush=True)
    if todo.empty:
        print("Nothing to do.", flush=True)
        return

    prompts = [
        EXTRACTION_PROMPT.format(title=r[TITLE_COL], description=r[DESC_COL])
        for _, r in todo.iterrows()
    ]

    llm_kwargs = dict(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
    )
    if args.max_num_batched_tokens:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.max_num_seqs:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs
    if args.eager:
        llm_kwargs["enforce_eager"] = True
    llm = LLM(**llm_kwargs)

    # repetition_penalty as a second line of defence behind the schema's
    # maxLength: temperature 0.1 under a permissive grammar is exactly the
    # regime where a model loops on one token, which is what cost 295 rows.
    sp_kwargs = dict(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    try:  # guided JSON: newer vLLM exposes this as structured_outputs
        from vllm.sampling_params import StructuredOutputsParams
        sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=JSON_SCHEMA)
        print("using guided JSON decoding (StructuredOutputsParams)", flush=True)
    except ImportError:
        try:
            from vllm.sampling_params import GuidedDecodingParams
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=JSON_SCHEMA)
            print("using guided JSON decoding (GuidedDecodingParams)", flush=True)
        except ImportError:
            print("guided decoding unavailable — relying on prompt + tolerant parsing",
                  flush=True)

    # Chat template matters for instruct/reasoning models; fall back to raw prompts.
    sampling = SamplingParams(**sp_kwargs)
    conversations = [[{"role": "user", "content": p}] for p in prompts]
    chat_kwargs = {}
    tmpl = reasoning_template_kwargs(args.model, args.reasoning_effort)
    if args.chat_template_kwargs:
        tmpl.update(json.loads(args.chat_template_kwargs))
    if tmpl:
        chat_kwargs["chat_template_kwargs"] = tmpl
        print(f"chat_template_kwargs={tmpl}", flush=True)
    sampler = _GpuSampler() if args.gpu_sample else None
    if sampler:
        sampler.start()
    started = time.time()
    try:
        outputs = llm.chat(conversations, sampling, **chat_kwargs)
    except TypeError:
        print("chat_template_kwargs unsupported — retrying without it", flush=True)
        outputs = llm.chat(conversations, sampling)
    except (AttributeError, NotImplementedError):
        outputs = llm.generate(prompts, sampling)
    elapsed = time.time() - started
    if sampler:
        print(sampler.stop(), flush=True)
    print(f"generation: {elapsed:.0f}s for {len(prompts)} prompts "
          f"({len(prompts) / elapsed:.1f} prompts/s)", flush=True)

    results, failed, truncated = dict(done), [], 0
    suspect = []
    with open(args.checkpoint, "a") as ck:
        for (_, row), out in zip(todo.iterrows(), outputs):
            key = row[KEY_COL]
            completion = out.outputs[0]
            parsed = parse_result(completion.text)
            if parsed is None:
                failed.append((key, completion.finish_reason, completion.text))
                if completion.finish_reason == "length":
                    truncated += 1
                continue
            for k in EXPECTED_KEYS:
                parsed.setdefault(k, "")
            bad = degenerate_fields(parsed)
            if bad:
                suspect.append((key, bad))
            results[key] = parsed
            ck.write(json.dumps({"_key": key, "result": parsed,
                                 "_effort": args.reasoning_effort}) + "\n")
        ck.flush()

    print(f"extracted={len(results)}  unparseable={len(failed)}  "
          f"degenerate_text={len(suspect)}", flush=True)
    if suspect:
        print("  rows that parsed but contain repetition-loop text "
              "(check these before trusting the notes columns):", flush=True)
        for key, fields in suspect[:10]:
            print(f"    {key}: {fields}", flush=True)
    if failed:
        print(f"  hit max_tokens: {truncated}/{len(failed)} of the failures", flush=True)
        print(f"  unparseable keys: {[k for k, _, _ in failed[:20]]}", flush=True)
        # Without a sample, a rerun is guesswork. Show the tail, where a
        # truncated object ends.
        for key, reason, text in failed[:3]:
            tail = (text or "")[-300:].replace("\n", " ")
            print(f"  --- {key} finish_reason={reason} len={len(text or '')}\n"
                  f"      tail: {tail}", flush=True)

    ordered = [results[k] for k in df[KEY_COL] if k in results]
    if len(ordered) != len(df):
        print(f"Partial ({len(ordered)}/{len(df)}). Checkpoint written; "
              f"rerun to fill gaps. Excel not written.", flush=True)
        return

    out_df = df.copy()
    for key, label in OUTPUT_COLUMN_NAMES.items():
        out_df[label] = [r.get(key, "") for r in ordered]
    out_df.to_excel(args.output, index=False, engine="openpyxl")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
